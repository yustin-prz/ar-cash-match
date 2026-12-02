"""Claude-backed matcher.

The system prompt holds the posting policy and the full AR ledger. The ledger
sits behind a cache breakpoint, so every payment after the first reads it from
the prompt cache instead of paying for it again. Each request then only adds
the payment, and on retries the previous proposals with the exact posting-rule
violations they caused.

Claude answers with schema-constrained JSON (structured outputs). It never
posts anything: the posting rules in rules.py decide.
"""
from __future__ import annotations

import json
from typing import Any, Optional

import anthropic
from pydantic import ValidationError

from ..loop import MatchContext, MatcherError, Proposal, Usage
from ..models import Decision, payment_prompt
from ..rules import BANK_FEE_MAX

DEFAULT_MODEL = "claude-opus-5-5"

POLICY = f"""You are a cash-application analyst in an Accounts Receivable shared-services team. For one incoming bank payment, decide how to apply it against the AR ledger below, or route it to a human.

The posting identity must balance to the cent:
  sum(allocations) - sum(credit_notes) - sum(adjustments) + unapplied = payment amount

- allocations: the amount of each invoice this payment settles. For a full settlement use the invoice's whole open balance; for a partial payment, allocate what was paid.
- credit_notes: open credit notes the customer is netting against the invoices.
- adjustments, each tied to an allocated invoice:
  - early_payment_discount: only for customers with discount terms, only when the payment value date is within the discount window counted from the invoice issue date, and at most the terms percentage of the invoice amount.
  - bank_fee: a small shortfall from intermediary bank charges, at most USD {BANK_FEE_MAX / 100:.2f} per payment in total, and only when nothing else explains it.
  - short_payment_deduction: a shortfall the customer explicitly explains (damaged goods, a claim, a return). `evidence` must quote the explaining sentence from the remittance verbatim.
- unapplied: money left on the customer's account when they pay more than they owe and say why (e.g. an advance).

Route to review (decision "review", with a review_reason) when:
- more than one application fits and nothing in the payment distinguishes between them;
- the customer took a discount they did not earn (outside the window or terms); this is a collections dispute, not a deduction;
- the payment references only invoices that are already paid (a possible duplicate);
- a shortfall or overpayment has no explanation that fits the rules above;
- you cannot identify the customer with confidence.

How to read payments:
- Bank statements truncate and abbreviate names; customers sometimes mistype invoice numbers (e.g. swapped digits). Use amounts, customers, dates and PO numbers to confirm what a reference means; an exact amount match on the customer's open items is strong evidence.
- A parent company may pay invoices of its subsidiaries (see the customer groups). Items from different groups cannot be mixed in one application.
- Remittances can be in Spanish or English.

Amounts in your answer are USD with two decimals. For a review decision, leave allocations, credit_notes and adjustments empty and unapplied 0. Explain the decision briefly in `rationale`."""

_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["apply", "review"]},
        "customer_id": {"type": "string"},
        "allocations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"invoice_id": {"type": "string"}, "amount": {"type": "number"}},
                "required": ["invoice_id", "amount"],
                "additionalProperties": False,
            },
        },
        "credit_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"credit_note_id": {"type": "string"}, "amount": {"type": "number"}},
                "required": ["credit_note_id", "amount"],
                "additionalProperties": False,
            },
        },
        "adjustments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["early_payment_discount", "bank_fee", "short_payment_deduction"]},
                    "invoice_id": {"type": "string"},
                    "amount": {"type": "number"},
                    "evidence": {"type": "string"},
                },
                "required": ["type", "invoice_id", "amount", "evidence"],
                "additionalProperties": False,
            },
        },
        "unapplied": {"type": "number"},
        "review_reason": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["decision", "customer_id", "allocations", "credit_notes", "adjustments",
                 "unapplied", "review_reason", "rationale"],
    "additionalProperties": False,
}


class ClaudeMatcher:
    name = "claude"

    def __init__(self, client: Optional[anthropic.Anthropic] = None, model: str = DEFAULT_MODEL,
                 effort: str = "medium") -> None:
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.effort = effort

    # ------------------------------------------------------------ prompt
    def build_system(self, ctx: MatchContext) -> list[dict[str, Any]]:
        return [
            {"type": "text", "text": POLICY},
            {"type": "text", "text": f"<ar_ledger>\n{ctx.ledger.to_prompt()}\n</ar_ledger>",
             "cache_control": {"type": "ephemeral"}},
        ]

    def build_messages(self, ctx: MatchContext) -> list[dict[str, Any]]:
        parts = [f"<payment>\n{payment_prompt(ctx.payment)}\n</payment>"]
        for n, att in enumerate(ctx.previous, 1):
            proposal = att.decision.model_dump_json() if att.decision else "(no usable proposal)"
            parts.append(f"<rejected_attempt number=\"{n}\">\n{proposal}\nPosting-rule violations:\n"
                         + "\n".join(f"- {e}" for e in att.errors) + "\n</rejected_attempt>")
        parts.append("Decide how to apply this payment." if not ctx.previous
                     else "Fix the violations, or route the payment to review if no valid application fits.")
        return [{"role": "user", "content": "\n\n".join(parts)}]

    # ------------------------------------------------------------ call
    def propose(self, ctx: MatchContext) -> Proposal:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": _OUTPUT_SCHEMA}},
            system=self.build_system(ctx),
            messages=self.build_messages(ctx),
        )
        if response.stop_reason == "refusal":
            raise MatcherError(f"model declined: {getattr(response, 'stop_details', None)}")
        if response.stop_reason == "max_tokens":
            raise MatcherError("response hit max_tokens before finishing")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise MatcherError("no text block in response")
        try:
            decision = Decision.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise MatcherError(f"unparseable decision: {exc}") from exc
        return Proposal(decision=decision, usage=_usage(response))


def _usage(response: Any) -> Usage:
    u = response.usage
    return Usage(
        input_tokens=u.input_tokens or 0,
        output_tokens=u.output_tokens or 0,
        cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
    )
