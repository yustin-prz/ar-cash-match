"""propose -> validate -> retry with the exact rule violations -> post or route to a human."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Protocol

from .models import Decision, Ledger, Payment
from .rules import validate


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __iadd__(self, other: "Usage") -> "Usage":
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        return self


@dataclass
class Attempt:
    decision: Optional[Decision]
    errors: list[str]


@dataclass
class MatchContext:
    payment: Payment
    ledger: Ledger
    previous: list[Attempt] = field(default_factory=list)


@dataclass
class Proposal:
    decision: Decision
    usage: Usage = field(default_factory=Usage)


class MatcherError(Exception):
    """The matcher could not produce a usable proposal (refusal, truncation, bad JSON)."""


class Matcher(Protocol):
    name: str

    def propose(self, ctx: MatchContext) -> Proposal: ...


@dataclass
class Result:
    status: Literal["applied", "review", "failed"]
    decision: Optional[Decision]
    attempts: list[Attempt]
    usage: Usage

    @property
    def posted(self) -> bool:
        return self.status == "applied"


def match(payment: Payment, ledger: Ledger, matcher: Matcher, max_attempts: int = 3) -> Result:
    usage = Usage()
    attempts: list[Attempt] = []
    for _ in range(max_attempts):
        try:
            prop = matcher.propose(MatchContext(payment, ledger, list(attempts)))
        except MatcherError as exc:
            attempts.append(Attempt(None, [f"matcher error: {exc}"]))
            continue
        usage += prop.usage
        errors = validate(prop.decision, payment, ledger)
        attempts.append(Attempt(prop.decision, errors))
        if not errors:
            status = "applied" if prop.decision.decision == "apply" else "review"
            return Result(status, prop.decision, attempts, usage)
    # Nothing passed the posting rules: the payment goes to a human, never posted.
    return Result("failed", None, attempts, usage)
