"""Posting rules: the deterministic check every proposed cash application must pass.

A matcher (Claude or the rule-based baseline) only *proposes*. Nothing is
posted unless the proposal passes these rules, which encode what an AR
team's controls would check before applying cash:

- the accounting identity balances to the cent
- invoices and credit notes exist, are open, and are not over-applied
- everything belongs to one customer group (a parent may pay its subsidiaries)
- early-payment discounts only within the customer's terms and window
- bank fees only up to the policy limit
- short-payment deductions only with evidence quoted verbatim from the remittance
"""
from __future__ import annotations

import re
from datetime import date

from .models import Decision, Ledger, Payment, cents, fmt

BANK_FEE_MAX = 50_00  # cents per payment


def _norm(s: str) -> str:
    return " ".join(re.sub(r"\s+", " ", s).lower().split())


def validate(d: Decision, p: Payment, ledger: Ledger) -> list[str]:
    if d.decision == "review":
        return [] if d.review_reason.strip() else ["a review decision needs a review_reason"]

    errors: list[str] = []
    if not d.allocations:
        errors.append("an apply decision needs at least one invoice allocation")

    groups: set[str] = set()
    alloc_by_inv: dict[str, int] = {}
    for a in d.allocations:
        inv = ledger.invoices.get(a.invoice_id)
        if inv is None:
            errors.append(f"invoice {a.invoice_id} does not exist")
            continue
        if a.invoice_id in alloc_by_inv:
            errors.append(f"invoice {a.invoice_id} is allocated more than once")
        amt = cents(a.amount)
        alloc_by_inv[a.invoice_id] = amt
        groups.add(ledger.group_of(inv.customer_id))
        if inv.open == 0:
            errors.append(f"invoice {inv.id} is already paid (open balance 0.00)")
        elif amt <= 0:
            errors.append(f"allocation to {inv.id} must be positive")
        elif amt > inv.open:
            errors.append(f"allocation to {inv.id} is {fmt(amt)} but its open balance is {fmt(inv.open)}")

    cn_total = 0
    for c in d.credit_notes:
        cn = ledger.credit_notes.get(c.credit_note_id)
        if cn is None:
            errors.append(f"credit note {c.credit_note_id} does not exist")
            continue
        amt = cents(c.amount)
        cn_total += amt
        groups.add(ledger.group_of(cn.customer_id))
        if amt <= 0 or amt > cn.open:
            errors.append(f"credit note {cn.id} use is {fmt(amt)} but its open amount is {fmt(cn.open)}")

    adj_total = 0
    fee_total = 0
    adj_by_inv: dict[str, int] = {}
    pay_date = date.fromisoformat(p.date)
    for adj in d.adjustments:
        amt = cents(adj.amount)
        adj_total += amt
        if amt <= 0:
            errors.append(f"{adj.type} on {adj.invoice_id} must be positive")
            continue
        if adj.invoice_id not in alloc_by_inv:
            errors.append(f"{adj.type} refers to {adj.invoice_id}, which is not in the allocations")
            continue
        adj_by_inv[adj.invoice_id] = adj_by_inv.get(adj.invoice_id, 0) + amt
        inv = ledger.invoices[adj.invoice_id]
        cust = ledger.customers[inv.customer_id]

        if adj.type == "early_payment_discount":
            if not cust.discount_pct:
                errors.append(f"{cust.id} has no early-payment discount terms (net {cust.net_days})")
            else:
                days = (pay_date - date.fromisoformat(inv.issued)).days
                limit = round(inv.amount * cust.discount_pct / 100)
                if days > cust.discount_days:
                    errors.append(f"discount on {inv.id} not earned: paid {days} days after issue, "
                                  f"window is {cust.discount_days} days")
                elif amt > limit + 1:
                    errors.append(f"discount on {inv.id} is {fmt(amt)}, above the {cust.discount_pct:g}% "
                                  f"allowed ({fmt(limit)})")
        elif adj.type == "bank_fee":
            fee_total += amt
        elif adj.type == "short_payment_deduction":
            if not p.remittance:
                errors.append("a short-payment deduction needs a remittance advice that explains it")
            elif not adj.evidence.strip() or _norm(adj.evidence) not in _norm(p.remittance):
                errors.append(f"deduction on {adj.invoice_id}: evidence must quote the remittance verbatim")

    if fee_total > BANK_FEE_MAX:
        errors.append(f"bank fees total {fmt(fee_total)}, above the {fmt(BANK_FEE_MAX)} policy limit")
    for inv_id, amt in adj_by_inv.items():
        if amt > alloc_by_inv[inv_id]:
            errors.append(f"adjustments on {inv_id} exceed its allocation")

    unapplied = cents(d.unapplied)
    if unapplied < 0:
        errors.append("unapplied cash cannot be negative")
    if len(groups) > 1:
        errors.append(f"items belong to different customer groups: {sorted(groups)}")

    total = sum(alloc_by_inv.values()) - cn_total - adj_total + unapplied
    if abs(total - p.amount) > 1:
        errors.append(
            f"does not balance: allocations {fmt(sum(alloc_by_inv.values()))} - credit notes {fmt(cn_total)} "
            f"- adjustments {fmt(adj_total)} + unapplied {fmt(unapplied)} = {fmt(total)}, "
            f"but the payment is {fmt(p.amount)}"
        )
    return errors
