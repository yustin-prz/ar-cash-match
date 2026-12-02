"""Generate the benchmark: a synthetic AR ledger, 60 bank payments and their ground truth.

Every company is fictional. The scenarios model what lands in a cash-application
queue in a shared-services center: exact references, mistyped invoice numbers,
truncated payer names, bank fees, early-payment discounts, partial payments,
credit notes, deductions, overpayments, a parent paying for its subsidiaries,
and payments that must go to a human.

Matchers see data/ledger.json and data/payments.json. The ground truth in
bench/truth.json is only used for grading.

    python -m bench.generate
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Optional

from cashmatch.models import (Adjustment, Allocation, CreditNote, CreditUse, Customer, Decision, Invoice,
                              Ledger, Payment, fmt)

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 11, 20)
CASES = 4
SEED = 7

CUSTOMERS = [
    # id, name, bank names, parent, discount %, discount days, net days
    ("C001", "Distribuidora Alimentos del Valle S.A.", ["DISTRIBUIDORA ALIMENTOS DEL VALLE SA"], None, 0, 0, 30),
    ("C002", "Supermercados La Sabana S.A.", ["SUPERMERCADOS LA SABANA SA"], None, 2, 10, 30),
    ("C003", "Ferretería El Roble Ltda.", ["FERRETERIA EL ROBLE LTDA"], None, 0, 0, 30),
    ("C004", "Farmacias Vida Plena S.A.", ["FARMACIAS VIDA PLENA SA"], None, 2, 10, 45),
    ("C005", "Hotel Bahía Serena S.R.L.", ["HOTEL BAHIA SERENA SRL"], None, 0, 0, 30),
    ("C006", "Constructora Montes del Sur S.A.", ["CONSTRUCTORA MONTES DEL SUR SA", "CONST MONTES DEL SUR"], None, 0, 0, 60),
    ("C007", "Tecnologías Pura Vida S.A.", ["TECNOLOGIAS PURA VIDA SA"], None, 2, 10, 30),
    ("C008", "Agroexportadora Tierra Fértil S.A.", ["AGROEXPORTADORA TIERRA FERTIL SA"], None, 0, 0, 30),
    ("C009", "Logística Central del Caribe S.A.", ["LOGISTICA CENTRAL DEL CARIBE SA"], None, 0, 0, 30),
    ("C010", "Grupo Comercial Pacífico S.A.", ["GRUPO COMERCIAL PACIFICO SA"], None, 0, 0, 30),
    ("C011", "Pacífico Retail S.A.", ["PACIFICO RETAIL SA"], "C010", 0, 0, 30),
    ("C012", "Pacífico Mayoreo S.A.", ["PACIFICO MAYOREO SA"], "C010", 0, 0, 30),
]
NET = ["C001", "C003", "C005", "C006", "C008", "C009"]
DISC = ["C002", "C004", "C007"]
# How the bank abbreviates some payers: not in the customers' known bank names.
UNSEEN_ALIASES = {"C001": "DIST ALIM DEL VALLE", "C003": "FERRET EL ROBLE", "C005": "BAHIA SERENA HOTEL",
                  "C008": "AGROEXP TIERRA FERTIL", "C009": "LOG CENTRAL CARIBE"}


@dataclass
class Scenario:
    key: str
    difficulty: str
    summary: str
    build: Callable[["Gen"], None]


class Gen:
    def __init__(self, seed: int = SEED) -> None:
        self.rng = random.Random(seed)
        self.ledger = Ledger()
        for cid, name, banks, parent, pct, ddays, net in CUSTOMERS:
            self.ledger.customers[cid] = Customer(cid, name, banks, parent or cid, pct, ddays, net)
        self.numbers = iter(self.rng.sample(range(10000, 20000), 2000))
        self.used: set[int] = set()
        self.cn_seq = 400
        self.cases: list[tuple[str, Payment, Decision]] = []
        self.scenario = ""

    # ------------------------------------------------------------ helpers
    def number(self) -> int:
        n = next(self.numbers)
        while n in self.used:
            n = next(self.numbers)
        self.used.add(n)
        return n

    def amount(self, lo: int = 300, hi: int = 9000) -> int:
        return self.rng.randint(lo * 100, hi * 100)

    def pay_date(self) -> date:
        return TODAY - timedelta(days=self.rng.randint(0, 4))

    def invoice(self, cust: str, amount: Optional[int] = None, issued: Optional[date] = None,
                paid: bool = False, num: Optional[int] = None) -> Invoice:
        amount = amount or self.amount()
        issued = issued or TODAY - timedelta(days=self.rng.randint(12, 70))
        if num is None:
            num = self.number()
        due = issued + timedelta(days=self.ledger.customers[cust].net_days)
        inv = Invoice(f"INV-2026-{num}", cust, f"PO-{self.rng.randint(400000, 499999)}",
                      issued.isoformat(), due.isoformat(), amount, 0 if paid else amount)
        self.ledger.invoices[inv.id] = inv
        return inv

    def credit_note(self, cust: str, amount: int, reason: str) -> CreditNote:
        self.cn_seq += self.rng.randint(1, 9)
        issued = TODAY - timedelta(days=self.rng.randint(5, 25))
        cn = CreditNote(f"CN-2026-{self.cn_seq:04d}", cust, issued.isoformat(), amount, amount, reason)
        self.ledger.credit_notes[cn.id] = cn
        return cn

    def bank(self, cust: str) -> str:
        return self.ledger.customers[cust].bank_names[0]

    def add(self, payer: str, amount: int, bank_ref: str, remittance: Optional[str], truth: Decision,
            when: Optional[date] = None) -> None:
        p = Payment("", (when or self.pay_date()).isoformat(), amount, payer, bank_ref[:35], remittance)
        self.cases.append((self.scenario, p, truth))

    def pick(self, pool: list[str], k: int) -> list[str]:
        return self.rng.sample(pool, k)


def apply(cust: str, invs, cns=(), adjs=(), unapplied: int = 0, amounts: Optional[dict] = None) -> Decision:
    return Decision(
        decision="apply", customer_id=cust,
        allocations=[Allocation(invoice_id=i.id, amount=(amounts or {}).get(i.id, i.open) / 100) for i in invs],
        credit_notes=[CreditUse(credit_note_id=c.id, amount=c.open / 100) for c in cns],
        adjustments=list(adjs), unapplied=unapplied / 100,
    )


def review(reason: str) -> Decision:
    return Decision(decision="review", review_reason=reason)


# ---------------------------------------------------------------- scenarios
def exact_ref(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        inv = g.invoice(cust)
        ref = g.rng.choice([f"PAGO {inv.id}", f"TRF/{inv.id}/PROV", f"CANCELACION {inv.id}"])
        g.add(g.bank(cust), inv.open, ref, None, apply(cust, [inv]))


def multi_ref(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        invs = [g.invoice(cust) for _ in range(g.rng.randint(2, 4))]
        total = sum(i.open for i in invs)
        if g.rng.random() < 0.5:
            body = "Estimados, adjuntamos el detalle del pago:\n" + "\n".join(
                f"- Factura {i.id}: ${fmt(i.open)}" for i in invs) + f"\nTotal transferido: ${fmt(total)}"
        else:
            body = ("Hello, please find our payment for invoices "
                    + ", ".join(i.id for i in invs) + f". Total USD {fmt(total)}. Regards, Accounts Payable")
        g.add(g.bank(cust), total, "PAGO FACTURAS VARIAS", body, apply(cust, invs))


def no_ref_unique_amount(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        inv = g.invoice(cust)
        g.add(g.bank(cust), inv.open, g.rng.choice(["SINPE PAGO PROVEEDOR", "TRANSFERENCIA", "PAGO"]), None,
              apply(cust, [inv]))


def typo_ref(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        while True:  # a pair of invoice numbers that differ by two swapped digits
            n = g.number()
            s = str(n)
            m = int(s[:-2] + s[-1] + s[-2])
            if m != n and m not in g.used and 10000 <= m < 20000:
                g.used.add(m)
                break
        true_inv = g.invoice(cust, num=n)
        g.invoice(cust, num=m)  # the invoice the typo points to, with a different amount
        text = g.rng.choice([f"Pago de la factura {m}.", f"Adjunto comprobante de pago Fact. #{m}",
                             f"Payment for invoice {m}, thank you."])
        g.add(g.bank(cust), true_inv.open, "PAGO FACTURA", text, apply(cust, [true_inv]))


def bank_fee(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        invs = [g.invoice(cust, amount=g.amount(1000, 9000)) for _ in range(g.rng.randint(1, 2))]
        fee = g.rng.randint(15, 35) * 100
        text = (f"Payment of invoice(s) {', '.join(i.id for i in invs)} sent by international wire. "
                f"Gross amount USD {fmt(sum(i.open for i in invs))}.")
        truth = apply(cust, invs, adjs=[Adjustment(type="bank_fee", invoice_id=invs[0].id, amount=fee / 100)])
        g.add(g.bank(cust), sum(i.open for i in invs) - fee, "INTL WIRE PAYMENT", text, truth)


def early_discount(g: Gen) -> None:
    for k in range(CASES):
        cust = DISC[k % len(DISC)]
        pct = g.ledger.customers[cust].discount_pct
        when = g.pay_date()
        invs = [g.invoice(cust, amount=g.amount(3000, 9000), issued=when - timedelta(days=g.rng.randint(2, 8)))
                for _ in range(g.rng.randint(1, 2))]
        disc = {i.id: round(i.amount * pct / 100) for i in invs}
        paid = sum(i.open for i in invs) - sum(disc.values())
        ref = "PAGO " + " ".join(i.id for i in invs)
        text = g.rng.choice([None, "Aplicamos el descuento por pronto pago según condiciones comerciales."])
        adjs = [Adjustment(type="early_payment_discount", invoice_id=i, amount=a / 100) for i, a in disc.items()]
        g.add(g.bank(cust), paid, ref, text, apply(cust, invs, adjs=adjs), when=when)


def payer_alias(g: Gen) -> None:
    for cust in g.pick(list(UNSEEN_ALIASES), CASES):
        inv = g.invoice(cust)
        g.add(UNSEEN_ALIASES[cust], inv.open, "PAGO PROVEEDORES", None, apply(cust, [inv]))


def partial_payment(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        inv = g.invoice(cust, amount=g.amount(2000, 9000))
        paid = round(inv.amount * g.rng.choice([0.25, 0.4, 0.5]) / 100) * 100
        text = (f"Realizamos un abono parcial de ${fmt(paid)} a la factura {inv.id}, según el arreglo de pago "
                f"acordado con su departamento de crédito.")
        g.add(g.bank(cust), paid, "ABONO FACTURA", text, apply(cust, [inv], amounts={inv.id: paid}))


def overpayment(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        inv = g.invoice(cust)
        extra = g.rng.choice([250, 500, 1000]) * 100
        text = f"Pago de la factura {inv.id}. El excedente de ${fmt(extra)} es un adelanto para el próximo pedido."
        g.add(g.bank(cust), inv.open + extra, "PAGO + ADELANTO", text, apply(cust, [inv], unapplied=extra))


def credit_note(g: Gen) -> None:
    months = ["septiembre", "octubre", "noviembre"]
    for cust in g.pick(NET, CASES):
        a, b = g.invoice(cust), g.invoice(cust)
        month = g.rng.choice(months)
        cn = g.credit_note(cust, g.amount(100, 600), f"Devolución de mercadería ({month})")
        text = (f"Cancelamos las facturas {a.id} y {b.id}, menos la nota de crédito por la devolución "
                f"de mercadería de {month}.")
        g.add(g.bank(cust), a.open + b.open - cn.open, "PAGO FACTURAS", text, apply(cust, [a, b], cns=[cn]))


def deduction(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        inv = g.invoice(cust, amount=g.amount(1500, 9000))
        units = g.rng.randint(4, 10)
        unit = g.rng.choice([18.50, 24.00, 32.75])
        ded = round(units * unit * 100)
        claim = f"RC-{g.rng.randint(100, 999)}"
        sentence = f"Rebajamos ${fmt(ded)} por {units} unidades dañadas en la entrega (reclamo {claim})."
        text = f"Pagamos la factura {inv.id}. {sentence}"
        adj = Adjustment(type="short_payment_deduction", invoice_id=inv.id, amount=ded / 100, evidence=sentence)
        g.add(g.bank(cust), inv.open - ded, "PAGO FACTURA", text, apply(cust, [inv], adjs=[adj]))


def group_payment(g: Gen) -> None:
    for _ in range(CASES):
        a = g.invoice(g.rng.choice(["C011", "C012"]))
        b = g.invoice(g.rng.choice(["C011", "C012"]))
        g.add(g.bank("C010"), a.open + b.open, "PAGO PROVEEDORES GRUPO", None, apply(a.customer_id, [a, b]))


def ambiguous_amount(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        amt = g.amount()
        g.invoice(cust, amount=amt)
        g.invoice(cust, amount=amt)
        g.add(g.bank(cust), amt, "TRANSFERENCIA", None,
              review("two open invoices have exactly this amount and nothing identifies which one is paid"))


def unearned_discount(g: Gen) -> None:
    for k in range(CASES):
        cust = DISC[k % len(DISC)]
        when = g.pay_date()
        inv = g.invoice(cust, amount=g.amount(3000, 9000), issued=when - timedelta(days=g.rng.randint(22, 40)))
        disc = round(inv.amount * g.ledger.customers[cust].discount_pct / 100)
        g.add(g.bank(cust), inv.open - disc, f"PAGO {inv.id}", "Aplicamos el 2% de descuento por pronto pago.",
              review("discount taken outside the 10-day window"), when=when)


def already_paid(g: Gen) -> None:
    for cust in g.pick(NET, CASES):
        inv = g.invoice(cust, issued=TODAY - timedelta(days=g.rng.randint(40, 70)), paid=True)
        g.add(g.bank(cust), inv.amount, f"PAGO {inv.id}", None,
              review("references an invoice that is already paid: possible duplicate payment"))


SCENARIOS = [
    Scenario("exact_ref", "easy", "Bank reference has the full invoice id", exact_ref),
    Scenario("multi_ref", "easy", "One payment, 2–4 invoices listed in the remittance", multi_ref),
    Scenario("no_ref_unique_amount", "easy", "No reference; one open invoice has the exact amount", no_ref_unique_amount),
    Scenario("typo_ref", "medium", "Invoice number with swapped digits that points to another real invoice", typo_ref),
    Scenario("bank_fee", "medium", "International wire short by an intermediary bank fee", bank_fee),
    Scenario("early_discount", "medium", "2% early-payment discount taken within the window", early_discount),
    Scenario("payer_alias", "medium", "Truncated payer name not in the known bank names; no reference", payer_alias),
    Scenario("partial_payment", "medium", "Partial payment under a payment plan", partial_payment),
    Scenario("overpayment", "medium", "Pays an invoice plus an advance for the next order", overpayment),
    Scenario("credit_note", "hard", "Two invoices net of a credit note cited only by its reason", credit_note),
    Scenario("deduction", "hard", "Short payment for damaged goods explained in the remittance", deduction),
    Scenario("group_payment", "hard", "Parent company pays two subsidiary invoices with no reference", group_payment),
    Scenario("ambiguous_amount", "review", "Two open invoices with the same amount, no reference", ambiguous_amount),
    Scenario("unearned_discount", "review", "Discount taken weeks after the window closed", unearned_discount),
    Scenario("already_paid", "review", "References an invoice that is already paid", already_paid),
]
BY_KEY = {s.key: s for s in SCENARIOS}


def generate(seed: int = SEED) -> tuple[Ledger, list[Payment], list[dict]]:
    g = Gen(seed)
    # Background open and paid items for every customer, so matching is never trivial.
    for cid in g.ledger.customers:
        for _ in range(4):
            g.invoice(cid)
        for _ in range(2):
            g.invoice(cid, issued=TODAY - timedelta(days=g.rng.randint(40, 90)), paid=True)
    for sc in SCENARIOS:
        g.scenario = sc.key
        sc.build(g)

    g.rng.shuffle(g.cases)  # payment order must not reveal the scenario
    payments, truth = [], []
    for n, (key, p, d) in enumerate(g.cases, 1):
        p.id = f"PAY-{n:03d}"
        payments.append(p)
        truth.append({"payment_id": p.id, "scenario": key, "difficulty": BY_KEY[key].difficulty,
                      "truth": d.model_dump()})
    return g.ledger, payments, truth


def write(seed: int = SEED) -> None:
    ledger, payments, truth = generate(seed)
    (ROOT / "data").mkdir(exist_ok=True)
    ledger.save(ROOT / "data/ledger.json")
    (ROOT / "data/payments.json").write_text(
        json.dumps([asdict(p) for p in payments], indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "bench/truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(ledger.invoices)} invoices, {len(ledger.credit_notes)} credit notes, {len(payments)} payments")


def load_payments(path: Path = ROOT / "data/payments.json") -> list[Payment]:
    return [Payment(**p) for p in json.loads(path.read_text(encoding="utf-8"))]


def load_truth(path: Path = ROOT / "bench/truth.json") -> dict[str, dict]:
    return {t["payment_id"]: t for t in json.loads(path.read_text(encoding="utf-8"))}


if __name__ == "__main__":
    write()
