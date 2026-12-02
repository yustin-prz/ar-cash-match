"""Claude matcher tests with a stub client: no network, no API key."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from bench.generate import generate
from cashmatch.loop import Attempt, MatchContext, MatcherError, match
from cashmatch.matchers.claude import _OUTPUT_SCHEMA, ClaudeMatcher
from cashmatch.models import Decision


class StubClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        stop, text = self.replies.pop(0)
        usage = SimpleNamespace(input_tokens=120, output_tokens=300, cache_read_input_tokens=5000,
                                cache_creation_input_tokens=0)
        content = [SimpleNamespace(type="text", text=text)] if text is not None else []
        return SimpleNamespace(stop_reason=stop, content=content, usage=usage, stop_details=None)


@pytest.fixture(scope="module")
def case():
    ledger, payments, truth = generate()
    t = next(t for t in truth if t["scenario"] == "deduction")
    p = next(p for p in payments if p.id == t["payment_id"])
    return ledger, p, Decision.model_validate(t["truth"])


def reply(d: Decision) -> str:
    return json.dumps(d.model_dump())


def test_request_shape(case):
    ledger, p, truth = case
    client = StubClient([("end_turn", reply(truth))])
    ClaudeMatcher(client=client).propose(MatchContext(p, ledger))
    kw = client.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"]["format"]["schema"] is _OUTPUT_SCHEMA
    policy, ledger_block = kw["system"]
    assert "cache_control" not in policy
    assert ledger_block["cache_control"] == {"type": "ephemeral"}
    assert truth.allocations[0].invoice_id in ledger_block["text"]
    assert p.id in kw["messages"][0]["content"]


def test_ledger_block_is_identical_across_payments(case):
    """The cached prefix must not change between payments, or every call is a cache miss."""
    ledger, p, truth = case
    ledger2, payments, _ = generate()
    m = ClaudeMatcher(client=StubClient([]))
    assert m.build_system(MatchContext(p, ledger)) == m.build_system(MatchContext(payments[0], ledger2))


def test_parses_decision_and_usage(case):
    ledger, p, truth = case
    prop = ClaudeMatcher(client=StubClient([("end_turn", reply(truth))])).propose(MatchContext(p, ledger))
    assert prop.decision.key() == truth.key()
    assert prop.usage.cache_read_tokens == 5000


@pytest.mark.parametrize("stop,text", [("refusal", None), ("max_tokens", '{"decision": "ap'), ("end_turn", "not json")])
def test_unusable_responses_raise(case, stop, text):
    ledger, p, _ = case
    with pytest.raises(MatcherError):
        ClaudeMatcher(client=StubClient([(stop, text)])).propose(MatchContext(p, ledger))


def test_retry_prompt_contains_rule_violations(case):
    ledger, p, truth = case
    bad = truth.model_copy(deep=True)
    bad.adjustments[0].evidence = "made up"
    client = StubClient([("end_turn", reply(bad)), ("end_turn", reply(truth))])
    res = match(p, ledger, ClaudeMatcher(client=client))
    assert res.status == "applied" and len(res.attempts) == 2
    retry = client.calls[1]["messages"][0]["content"]
    assert "rejected_attempt" in retry and "verbatim" in retry
    assert client.calls[1]["system"] == client.calls[0]["system"]


def test_schema_requires_every_field():
    assert set(_OUTPUT_SCHEMA["required"]) == set(_OUTPUT_SCHEMA["properties"])
    assert set(Decision.model_fields) == set(_OUTPUT_SCHEMA["properties"])
