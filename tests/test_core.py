from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pytest

from bench.generate import generate, load_payments, load_truth
from bench.run import grade
from cashmatch.loop import MatchContext, MatcherError, Proposal, match
from cashmatch.matchers.baseline import BaselineMatcher
from cashmatch.models import Adjustment, Allocation, Decision, Ledger, normalize_name
from cashmatch.rules import validate

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def data():
    ledger, payments, truth = generate()
    return ledger, {p.id: p for p in payments}, {t["payment_id"]: t for t in truth}


def by_scenario(truth, key):
    return [pid for pid, t in truth.items() if t["scenario"] == key]


# ---------------------------------------------------------------- generator
def test_generation_is_deterministic_and_committed(data):
    ledger, payments, truth = data
    assert Ledger.load(ROOT / "data/ledger.json") == ledger
    assert {p.id: p for p in load_payments()} == payments
    assert load_truth() == truth


def test_every_true_application_passes_the_posting_rules(data):
    ledger, payments, truth = data
    for pid, t in truth.items():
        d = Decision.model_validate(t["truth"])
        assert validate(d, payments[pid], ledger) == [], (pid, t["scenario"])


def test_payments_without_references_have_exactly_one_answer(data):
    """No-reference cases must be solvable: exactly one subset (size <= 3) of the group's open items fits."""
    ledger, payments, truth = data
    for key in ["no_ref_unique_amount", "payer_alias", "group_payment"]:
        for pid in by_scenario(truth, key):
            cust = truth[pid]["truth"]["customer_id"]
            members = ledger.group_members(ledger.group_of(cust))
            opens = [i.open for i in ledger.open_invoices(members)]
            fits = sum(1 for k in (1, 2, 3) for combo in combinations(opens, k) if sum(combo) == payments[pid].amount)
            assert fits == 1, (pid, key, fits)


def test_alias_payers_are_not_in_the_known_bank_names(data):
    ledger, payments, truth = data
    for pid in by_scenario(truth, "payer_alias"):
        assert ledger.customer_by_bank_name(payments[pid].payer) is None


def test_review_traps_cannot_be_posted_naively(data):
    """The obvious wrong posting for each trap is blocked by the rules, or (ambiguous) needs a guess."""
    ledger, payments, truth = data
    for pid in by_scenario(truth, "unearned_discount"):
        p = payments[pid]
        inv = next(i for i in ledger.invoices.values() if i.id in p.bank_ref)
        d = Decision(decision="apply", allocations=[Allocation(invoice_id=inv.id, amount=inv.open / 100)],
                     adjustments=[Adjustment(type="early_payment_discount", invoice_id=inv.id,
                                             amount=(inv.open - p.amount) / 100)])
        assert any("not earned" in e for e in validate(d, p, ledger))
    for pid in by_scenario(truth, "already_paid"):
        p = payments[pid]
        inv = next(i for i in ledger.invoices.values() if i.id in p.bank_ref)
        d = Decision(decision="apply", allocations=[Allocation(invoice_id=inv.id, amount=inv.amount / 100)])
        assert any("already paid" in e for e in validate(d, p, ledger))


# ---------------------------------------------------------------- rules
def _case(data, key):
    ledger, payments, truth = data
    pid = by_scenario(truth, key)[0]
    return ledger, payments[pid], Decision.model_validate(truth[pid]["truth"])


def test_rules_reject_unbalanced(data):
    ledger, p, d = _case(data, "exact_ref")
    d.allocations[0].amount += 1
    assert any("does not balance" in e or "open balance" in e for e in validate(d, p, ledger))


def test_rules_reject_over_allocation(data):
    ledger, p, d = _case(data, "overpayment")
    d.allocations[0].amount += d.unapplied
    d.unapplied = 0
    assert any("open balance" in e for e in validate(d, p, ledger))


def test_rules_require_verbatim_evidence_for_deductions(data):
    ledger, p, d = _case(data, "deduction")
    d.adjustments[0].evidence = "customer says some units were damaged"
    assert any("verbatim" in e for e in validate(d, p, ledger))


def test_rules_cap_bank_fees(data):
    ledger, p, d = _case(data, "deduction")
    d.adjustments[0].type = "bank_fee"
    assert any("policy limit" in e for e in validate(d, p, ledger))


def test_rules_reject_discount_for_net_terms(data):
    ledger, p, d = _case(data, "bank_fee")
    d.adjustments[0].type = "early_payment_discount"
    assert any("no early-payment discount" in e for e in validate(d, p, ledger))


def test_rules_reject_mixed_groups(data):
    ledger, p, d = _case(data, "exact_ref")
    other = next(i for i in ledger.invoices.values()
                 if i.open and ledger.group_of(i.customer_id) != ledger.group_of(d.customer_id))
    d.allocations.append(Allocation(invoice_id=other.id, amount=other.open / 100))
    d.unapplied = 0
    assert any("different customer groups" in e for e in validate(d, p, ledger))


def test_rules_reject_unknown_invoice(data):
    ledger, p, d = _case(data, "exact_ref")
    d.allocations[0].invoice_id = "INV-2026-00000"
    assert any("does not exist" in e for e in validate(d, p, ledger))


def test_review_needs_a_reason(data):
    ledger, p, _ = _case(data, "exact_ref")
    assert validate(Decision(decision="review"), p, ledger)
    assert validate(Decision(decision="review", review_reason="unclear"), p, ledger) == []


# ---------------------------------------------------------------- grading and loop
def test_grading(data):
    _, _, truth = data
    apply_truth = Decision.model_validate(next(t for t in truth.values() if t["scenario"] == "exact_ref")["truth"])
    review_truth = Decision(decision="review", review_reason="x")
    assert grade("applied", apply_truth, apply_truth) == "correct"
    assert grade("review", review_truth, apply_truth) == "deferred"
    assert grade("failed", None, apply_truth) == "deferred"
    assert grade("applied", apply_truth, review_truth) == "wrong"
    assert grade("review", review_truth, review_truth) == "correct"
    wrong = apply_truth.model_copy(deep=True)
    wrong.allocations[0].invoice_id = "INV-2026-99999"
    assert grade("applied", wrong, apply_truth) == "wrong"


class Scripted:
    name = "scripted"

    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.seen = []

    def propose(self, ctx: MatchContext) -> Proposal:
        self.seen.append(len(ctx.previous))
        d = self.decisions.pop(0)
        if isinstance(d, Exception):
            raise d
        return Proposal(decision=d)


def test_loop_retries_with_feedback_then_posts(data):
    ledger, p, good = _case(data, "exact_ref")
    bad = good.model_copy(deep=True)
    bad.allocations[0].amount += 5
    m = Scripted([MatcherError("refusal"), bad, good])
    res = match(p, ledger, m)
    assert res.status == "applied" and len(res.attempts) == 3
    assert m.seen == [0, 1, 2]


def test_loop_never_posts_when_nothing_passes(data):
    ledger, p, good = _case(data, "exact_ref")
    bad = good.model_copy(deep=True)
    bad.allocations[0].amount += 5
    res = match(p, ledger, Scripted([bad, bad, bad]))
    assert res.status == "failed" and res.decision is None


# ---------------------------------------------------------------- baseline
@pytest.mark.parametrize("key,expected", [
    ("exact_ref", "correct"), ("multi_ref", "correct"), ("no_ref_unique_amount", "correct"),
    ("bank_fee", "correct"), ("early_discount", "correct"),
    ("typo_ref", "deferred"), ("payer_alias", "deferred"), ("partial_payment", "deferred"),
    ("overpayment", "deferred"), ("credit_note", "deferred"), ("deduction", "deferred"), ("group_payment", "deferred"),
    ("ambiguous_amount", "correct"), ("unearned_discount", "correct"), ("already_paid", "correct"),
])
def test_baseline_by_scenario(data, key, expected):
    ledger, payments, truth = data
    for pid in by_scenario(truth, key):
        res = match(payments[pid], ledger, BaselineMatcher())
        assert grade(res.status, res.decision, Decision.model_validate(truth[pid]["truth"])) == expected, pid


def test_normalize_name():
    assert normalize_name("Ferretería El Roble Ltda.") == "FERRETERIA EL ROBLE"
    assert normalize_name("HOTEL BAHIA SERENA SRL") == normalize_name("Hotel Bahía Serena S.R.L.")
