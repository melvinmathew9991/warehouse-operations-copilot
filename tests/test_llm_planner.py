"""The LLM classifies; everything factual must come from the user's own message. No live model needed."""
import json
import threading

import httpx
import pytest

from warehouse_copilot import benchmark
from warehouse_copilot.planner import BACKUP, EXAMPLES, HybridPlanner, LLMPlanner, RulePlanner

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


def test_hybrid_prefers_the_model():
    assert HybridPlanner(fake(route("refuse"))).plan("delete the late orders").intent == "refuse"
    assert RulePlanner().plan("delete the late orders").intent == "at_risk_orders"


def test_hybrid_works_without_a_server():
    h = HybridPlanner(fake({}, status=503))
    p, rules = h.plan(f"put {A} in front"), RulePlanner().plan(f"put {A} in front")
    assert p.remarks == [BACKUP] and p.model_copy(update={"remarks": []}) == rules        # and it says so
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


LATE, RISK = route("at_risk_orders"), route("at_risk_orders", risk=True)


@pytest.mark.parametrize("q,reply,state,not_due,remark", [
    # what the model really answered, or could, for questions that once got a confident wrong list
    ("orders that are NOT late in SP", route("at_risk_orders", "SP"), "SP", True, None),
    ("orders that aren't delayed", LATE, None, True, None),
    ("pedidos n\u00e3o atrasados", LATE, None, True, None),
    ("orders that did not arrive on time", LATE, None, False, None),
    ("show late orders in SP and RJ", route("at_risk_orders", "SP"), "SP", False, "RJ is not included"),
    ("late orders in sp, rj or mg", route("at_risk_orders", "SP"), "SP", False, "RJ and MG are not included"),
    ("late orders to Mato Grosso do Sul", LATE, "MS", False, None),
    ("late orders except SP", route("at_risk_orders", "SP"), None, False, "can't leave out a state"),
    ("lat ordrs in sao paolo", LATE, "SP", False, "I read 'sao paolo' as SP"),
    ("late orders in texas", LATE, None, False, "don't recognise 'texas'"),
    ("late orders in SP and in Texas", route("at_risk_orders", "SP"), "SP", False, "don't recognise 'Texas'"),
    ("orders more than 30 days late", route("at_risk_orders", None, 30), None, False, "number of days"),
    ("late orders last week", LATE, None, False, "filter by date"),
    # ordinary sentences must not be mistaken for places or limits
    ("give me the current late orders", LATE, None, False, None),
    ("late amazon orders", LATE, None, False, None),
    ("orders in danger of being late", RISK, None, True, None),
    ("late orders I have to go through by 9 AM", LATE, None, False, None),
    ("SHOW ME LATE ORDERS TO GO THROUGH", LATE, None, False, None),
    ("pedidos atrasados para SP", LATE, "SP", False, None),
])
def test_unused_parts_of_a_question_are_said(q, reply, state, not_due, remark):
    p = fake(reply).plan(q)
    assert (p.intent, p.state, p.limit, p.not_yet_due_only) == ("at_risk_orders", state, None, not_due)
    assert remark in " ".join(p.remarks) if remark else p.remarks == []


def test_unknown_place_is_asked_about_and_limits_are_honest():
    for planner in (fake(LATE), RulePlanner()):
        p = planner.plan("late orders in Texas")
        assert p.intent == "clarify" and "Texas" in p.note
    assert "25 at most" in fake(route("at_risk_orders", None, 5000)).plan("show me 5000 late orders").remarks[0]
    assert "all states" in fake(route("kpis")).plan("late rate in SP").remarks[0]


def test_model_is_kept_loaded_until_stopped_or_unsupported():
    stop, seen = threading.Event(), []

    def handler(req):
        seen.append((req.url.path, json.loads(req.content)))
        if len(seen) == 3:
            stop.set()
        return httpx.Response(500 if len(seen) == 1 else 200)                # one failure does not end it
    LLMPlanner(client=httpx.Client(transport=httpx.MockTransport(handler))).keep_loaded(stop, 0.001)
    assert len(seen) == 3 and seen[0][0] == "/api/generate" and "prompt" not in seen[0][1]
    calls = []
    LLMPlanner(client=httpx.Client(transport=httpx.MockTransport(
        lambda r: calls.append(1) or httpx.Response(404)))).keep_loaded(threading.Event(), 0.001)
    assert len(calls) == 1
