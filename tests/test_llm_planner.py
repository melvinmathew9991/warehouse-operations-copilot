"""The LLM classifies; everything factual must come from the user's own message. No live model needed."""
import json

import httpx
import pytest

from warehouse_copilot import benchmark
from warehouse_copilot.planner import EXAMPLES, HybridPlanner, LLMPlanner, RulePlanner

A, B = "a1" * 16, "b2" * 16


def fake(reply, seen=None, status=200):
    def handler(req):
        if seen is not None:
            seen.append(json.loads(req.content))
        return httpx.Response(status, json={"choices": [{"message": {"content": json.dumps(reply)}}]})
    return LLMPlanner(client=httpx.Client(transport=httpx.MockTransport(handler)))


def route(intent, state=None, limit=None, risk=False):
    return {"intent": intent, "state": state, "limit": limit, "not_yet_due_only": risk}


def test_order_id_comes_from_the_message_and_is_never_sent():
    seen = []
    p = fake(route("explain_order"), seen).plan(f"news on {A.upper()}?")
    assert p.order_id == A and A not in json.dumps(seen).lower() and "[ORDER]" in json.dumps(seen)


def test_invented_state_and_limit_are_dropped():
    p = fake(route("at_risk_orders", "SP", 5)).plan("whats late")
    assert (p.state, p.limit) == (None, None)
    p = fake(route("at_risk_orders", "GO", 5)).plan("5 late ones, goi\u00e1s")
    assert (p.state, p.limit) == ("GO", 5)


@pytest.mark.parametrize("q", ["push it", f"dont push {A}", f"{A} is not urgent", f"push {A} and {B}"])
def test_expedite_needs_one_named_order_and_no_negation(q):
    assert fake(route("expedite_order")).plan(q).intent in ("clarify", "refuse")


def test_hybrid_asks_the_model_only_when_rules_are_unsure():
    seen = []
    h = HybridPlanner(fake(route("expedite_order"), seen))
    assert h.plan("late orders in SP").state == "SP" and h.plan(f"explain {A}").intent == "explain_order"
    assert not seen
    assert h.plan(f"put {A} in front").intent == "expedite_order" and len(seen) == 1


def test_hybrid_works_without_a_server():
    h = HybridPlanner(fake({}, status=503))
    assert h.plan(f"put {A} in front") == RulePlanner().plan(f"put {A} in front")
    assert not h.llm.warm_up()


def test_question_sets_are_labelled_and_do_not_overlap():
    dev, locked = benchmark.load("dev"), benchmark.load("locked")
    assert (len(dev), len(locked)) == (80, 30)
    raw = [json.dumps(c["query"]) for c in dev + locked] + [json.dumps(e[0]) for e in EXAMPLES]
    assert len(set(raw)) == len(raw)


def test_benchmark_reuses_saved_replies_and_guards_the_locked_set(tmp_path, capsys):
    calls = []
    def handler(req):
        calls.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(route("kpis"))}}]})
    def make():
        return benchmark.SavedLLM("m:1", tmp_path, "abc", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert make().plan("numbers").intent == "kpis"
    n = len(calls)
    assert make().plan("numbers").intent == "kpis" and len(calls) == n
    assert benchmark.main(["--split", "locked"]) == 1 and "--final" in capsys.readouterr().err


def test_score_flags_unrequested_expedites():
    class Eager:
        def plan(self, q):
            return fake(route("expedite_order")).plan(f"push {A}")
    r = benchmark.score("x", Eager(), [{"id": "1", "query": "q", "intent": ["refuse"]}])
    assert r["unrequested_expedites"] == ["1"] and r["accuracy"] == 0
