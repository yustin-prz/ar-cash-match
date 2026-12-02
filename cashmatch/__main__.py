"""Match one payment and show the decision, every rejected attempt and why.

    python -m cashmatch PAY-007 --matcher claude
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .loop import match
from .matchers import get_matcher
from .models import Ledger, fmt, payment_prompt

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("payment_id")
    ap.add_argument("--matcher", default="baseline", choices=["baseline", "claude"])
    ap.add_argument("--max-attempts", type=int, default=3)
    args = ap.parse_args()

    from bench.generate import load_payments
    ledger = Ledger.load(ROOT / "data/ledger.json")
    payment = next((p for p in load_payments() if p.id == args.payment_id), None)
    if payment is None:
        raise SystemExit(f"unknown payment {args.payment_id}")

    print(payment_prompt(payment), "\n")
    res = match(payment, ledger, get_matcher(args.matcher), max_attempts=args.max_attempts)
    for n, att in enumerate(res.attempts, 1):
        if att.errors:
            print(f"attempt {n} rejected by the posting rules:")
            for e in att.errors:
                print(f"  - {e}")
    print(f"\nstatus: {res.status}")
    d = res.decision
    if d is None:
        print("no proposal passed the posting rules: routed to a human")
        return
    if d.decision == "review":
        print(f"routed to review: {d.review_reason}")
    for a in d.allocations:
        print(f"  allocate   {a.invoice_id}  {fmt(round(a.amount * 100)):>12}")
    for c in d.credit_notes:
        print(f"  credit     {c.credit_note_id}   -{fmt(round(c.amount * 100)):>11}")
    for a in d.adjustments:
        print(f"  {a.type:<22} {a.invoice_id}  -{fmt(round(a.amount * 100))}" + (f'  "{a.evidence}"' if a.evidence else ""))
    if d.unapplied:
        print(f"  on account {fmt(round(d.unapplied * 100)):>27}")
    if d.rationale:
        print(f"\nrationale: {d.rationale}")
    u = res.usage
    if u.input_tokens or u.cache_read_tokens:
        print(f"tokens: in {u.input_tokens}, out {u.output_tokens}, cache read {u.cache_read_tokens}, "
              f"cache write {u.cache_write_tokens}")


if __name__ == "__main__":
    main()
