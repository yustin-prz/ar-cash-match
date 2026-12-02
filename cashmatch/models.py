"""Ledger, payments and the decision a matcher returns.

Money is stored as integer cents everywhere inside the system. The model
answers in dollars (two decimals) and we convert at the boundary.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel


def cents(x: float) -> int:
    return int(round(x * 100))


def fmt(c: int) -> str:
    return f"{c / 100:,.2f}"


def normalize_name(s: str) -> str:
    """Upper-case, strip accents, punctuation and legal suffixes (S.A., SRL, Ltda.)."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9 ]", " ", s.upper())
    s = re.sub(r"\b(S ?A|S ?R ?L|LTDA|INC|CORP)\b", " ", s)
    return " ".join(s.split())


@dataclass
class Customer:
    id: str
    name: str
    bank_names: list[str]
    group: str                 # id of the parent company; equal to `id` for standalone customers
    discount_pct: float        # early-payment discount, 0 if the customer has none
    discount_days: int
    net_days: int


@dataclass
class Invoice:
    id: str
    customer_id: str
    po: str
    issued: str                # ISO date
    due: str
    amount: int                # cents
    open: int                  # cents; 0 means paid


@dataclass
class CreditNote:
    id: str
    customer_id: str
    issued: str
    amount: int
    open: int
    reason: str


@dataclass
class Payment:
    id: str
    date: str
    amount: int
    payer: str                 # name as it appears on the bank statement
    bank_ref: str              # free-text reference from the bank (often truncated)
    remittance: Optional[str]  # remittance advice / email body, if the customer sent one


@dataclass
class Ledger:
    customers: dict[str, Customer] = field(default_factory=dict)
    invoices: dict[str, Invoice] = field(default_factory=dict)
    credit_notes: dict[str, CreditNote] = field(default_factory=dict)

    # ------------------------------------------------------------ io
    @classmethod
    def load(cls, path: Path | str) -> "Ledger":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            customers={c["id"]: Customer(**c) for c in d["customers"]},
            invoices={i["id"]: Invoice(**i) for i in d["invoices"]},
            credit_notes={c["id"]: CreditNote(**c) for c in d["credit_notes"]},
        )

    def save(self, path: Path | str) -> None:
        d = {
            "customers": [asdict(c) for c in self.customers.values()],
            "invoices": [asdict(i) for i in self.invoices.values()],
            "credit_notes": [asdict(c) for c in self.credit_notes.values()],
        }
        Path(path).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------ lookups
    def group_of(self, customer_id: str) -> str:
        return self.customers[customer_id].group

    def customer_by_bank_name(self, payer: str) -> Optional[Customer]:
        key = normalize_name(payer)
        for c in self.customers.values():
            if any(normalize_name(b) == key for b in c.bank_names):
                return c
        return None

    def open_invoices(self, customer_ids: set[str]) -> list[Invoice]:
        return [i for i in self.invoices.values() if i.customer_id in customer_ids and i.open > 0]

    def group_members(self, group: str) -> set[str]:
        return {c.id for c in self.customers.values() if c.group == group}

    # ------------------------------------------------------------ prompt
    def to_prompt(self) -> str:
        lines = ["CUSTOMERS (id | name | group | terms | known bank names)"]
        for c in self.customers.values():
            terms = (f"{c.discount_pct:g}% {c.discount_days} days, net {c.net_days}" if c.discount_pct
                     else f"net {c.net_days}")
            group = "standalone" if c.group == c.id else f"subsidiary of {c.group}"
            if c.group == c.id and any(o.group == c.id and o.id != c.id for o in self.customers.values()):
                group = "parent company"
            lines.append(f"{c.id} | {c.name} | {group} | {terms} | {'; '.join(c.bank_names)}")

        lines += ["", "INVOICES (id | customer | PO | issued | due | amount USD | open balance USD)"]
        for i in sorted(self.invoices.values(), key=lambda x: (x.customer_id, x.issued, x.id)):
            open_ = fmt(i.open) if i.open else "0.00 (paid)"
            lines.append(f"{i.id} | {i.customer_id} | {i.po} | {i.issued} | {i.due} | {fmt(i.amount)} | {open_}")

        lines += ["", "CREDIT NOTES (id | customer | issued | amount USD | open USD | reason)"]
        for c in self.credit_notes.values():
            lines.append(f"{c.id} | {c.customer_id} | {c.issued} | {fmt(c.amount)} | {fmt(c.open)} | {c.reason}")
        return "\n".join(lines)


def payment_prompt(p: Payment) -> str:
    rem = p.remittance if p.remittance else "(none received)"
    return (f"PAYMENT {p.id}\nValue date: {p.date}\nAmount: USD {fmt(p.amount)}\n"
            f"Payer (bank statement): {p.payer}\nBank reference: {p.bank_ref}\n"
            f"Remittance advice:\n{rem}")


# ---------------------------------------------------------------- decision
AdjType = Literal["early_payment_discount", "bank_fee", "short_payment_deduction"]


class Allocation(BaseModel):
    invoice_id: str
    amount: float


class CreditUse(BaseModel):
    credit_note_id: str
    amount: float


class Adjustment(BaseModel):
    type: AdjType
    invoice_id: str
    amount: float
    evidence: str = ""


class Decision(BaseModel):
    decision: Literal["apply", "review"]
    customer_id: str = ""
    allocations: list[Allocation] = []
    credit_notes: list[CreditUse] = []
    adjustments: list[Adjustment] = []
    unapplied: float = 0.0
    review_reason: str = ""
    rationale: str = ""

    def key(self) -> dict:
        """Comparable form used for grading: cents, order-independent, adjustments summed by type."""
        adj: dict[str, int] = {}
        for a in self.adjustments:
            adj[a.type] = adj.get(a.type, 0) + cents(a.amount)
        return {
            "decision": self.decision,
            "allocations": {a.invoice_id: cents(a.amount) for a in self.allocations} if self.decision == "apply" else {},
            "credit_notes": {c.credit_note_id: cents(c.amount) for c in self.credit_notes} if self.decision == "apply" else {},
            "adjustments": adj if self.decision == "apply" else {},
            "unapplied": cents(self.unapplied) if self.decision == "apply" else 0,
        }


def review(reason: str) -> Decision:
    return Decision(decision="review", review_reason=reason, rationale=reason)
