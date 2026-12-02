"""Rule-based baseline: the auto-match rules a typical ERP cash-application module ships with.

1. Find references in the bank text and remittance: full invoice ids, bare
   5-digit invoice numbers, PO numbers and credit-note ids.
2. With references: post if the open balances (minus referenced credit notes)
   equal the payment, or differ by an allowed bank fee, or by an earned
   early-payment discount. Anything else goes to review.
3. Without references: identify the customer by its known bank name and post
   only if exactly one open invoice equals the payment amount.

It never guesses, so it should rarely post anything wrong; the question is how
much it leaves for a human.
"""
from __future__ import annotations

import re
from datetime import date

from ..loop import MatchContext, Proposal
from ..models import Adjustment, Allocation, CreditUse, Decision, fmt, review
from ..rules import BANK_FEE_MAX

INV_RE = re.compile(r"INV-\d{4}-\d{5}")
NUM_RE = re.compile(r"(?<![\d-])(\d{5})(?!\d)")
PO_RE = re.compile(r"PO-\d{6}")
CN_RE = re.compile(r"CN-\d{4}-\d{4}")


def _apply(cust_id: str, invoices, credit_notes=(), adjustments=(), why: str = "") -> Decision:
    return Decision(
        decision="apply",
        customer_id=cust_id,
        allocations=[Allocation(invoice_id=i.id, amount=i.open / 100) for i in invoices],
        credit_notes=[CreditUse(credit_note_id=c.id, amount=c.open / 100) for c in credit_notes],
        adjustments=list(adjustments),
        rationale=why,
    )


class BaselineMatcher:
    name = "baseline"

    def propose(self, ctx: MatchContext) -> Proposal:
        return Proposal(decision=self.decide(ctx))

    def decide(self, ctx: MatchContext) -> Decision:
        p, L = ctx.payment, ctx.ledger
        text = f"{p.bank_ref}\n{p.remittance or ''}"

        by_suffix = {i.id[-5:]: i.id for i in L.invoices.values()}
        by_po = {i.po: i.id for i in L.invoices.values()}
        refs: list[str] = []
        for m in INV_RE.findall(text):
            refs.append(m)
        for m in NUM_RE.findall(text):
            if m in by_suffix:
                refs.append(by_suffix[m])
        for m in PO_RE.findall(text):
            if m in by_po:
                refs.append(by_po[m])
        refs = [r for r in dict.fromkeys(refs) if r in L.invoices]
        cns = [L.credit_notes[c] for c in dict.fromkeys(CN_RE.findall(text)) if c in L.credit_notes]

        if refs:
            invs = [L.invoices[r] for r in refs]
            if any(i.open == 0 for i in invs):
                return review("a referenced invoice is already paid (possible duplicate payment)")
            if len({L.group_of(i.customer_id) for i in invs} | {L.group_of(c.customer_id) for c in cns}) > 1:
                return review("references span different customers")
            cust_id = invs[0].customer_id
            expected = sum(i.open for i in invs) - sum(c.open for c in cns)
            diff = expected - p.amount
            if diff == 0:
                return _apply(cust_id, invs, cns, why="references match the payment exactly")
            if 0 < diff <= BANK_FEE_MAX:
                fee = Adjustment(type="bank_fee", invoice_id=invs[0].id, amount=diff / 100)
                return _apply(cust_id, invs, cns, [fee], why=f"short by {fmt(diff)}: bank fee")
            disc = self._discounts(L, invs, p.date)
            if disc and sum(a for _, a in disc) == diff:
                adjs = [Adjustment(type="early_payment_discount", invoice_id=i, amount=a / 100) for i, a in disc]
                return _apply(cust_id, invs, cns, adjs, why="early-payment discount within terms")
            return review(f"payment differs from referenced invoices by {fmt(diff)}")

        cust = L.customer_by_bank_name(p.payer)
        if cust is None:
            return review("payer not recognized and no invoice references")
        cands = [i for i in L.open_invoices({cust.id}) if i.open == p.amount]
        if len(cands) == 1:
            return _apply(cust.id, cands, why="unique open invoice with the exact amount")
        if not cands:
            return review("no open invoice matches the amount")
        return review(f"{len(cands)} open invoices match the amount")

    @staticmethod
    def _discounts(L, invs, pay_date: str):
        out = []
        for i in invs:
            c = L.customers[i.customer_id]
            days = (date.fromisoformat(pay_date) - date.fromisoformat(i.issued)).days
            if not c.discount_pct or days > c.discount_days:
                return None
            out.append((i.id, round(i.amount * c.discount_pct / 100)))
        return out
