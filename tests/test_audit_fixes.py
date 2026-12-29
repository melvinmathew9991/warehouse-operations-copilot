"""One test per finding of the pre-release audit."""
import json
import re

import duckdb
import httpx
import pandas as pd
import pytest
from langgraph.types import Command

from warehouse_copilot import tools
from warehouse_copilot.agent import build_agent
from warehouse_copilot.cli import main
from warehouse_copilot.planner import LLMPlanner, RulePlanner
from warehouse_copilot.state import AppContext

A, B = "a" * 32, "b" * 32


def llm(body):
    return LLMPlanner(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))))


def says(plan):
    return llm({"choices": [{"message": {"content": json.dumps(plan)}}]})


def test_listed_ids_can_be_pasted_back(agent, cfg):
    text = agent.invoke({"query": "late orders"}, cfg)["response"]
    oid = re.search(r"\b[0-9a-f]{32}\b", text).group()
    out = agent.invoke({"query": f"explain {oid}"}, {"configurable": {"thread_id": "paste"}})
    assert out["plan"]["intent"] == "explain_order" and oid in out["response"]


@pytest.mark.parametrize("q", [f"don't expedite {A}", f"Do not rush {A}", f"please never fast-track {A}",
                               f"dont expedite {A}", f"leave {A} alone, no rush needed", f"don\u2019t ever expedite {A}", f"expedite {A} and {B}"])
def test_negated_or_multiple_expedites_are_never_proposed(q):
    assert RulePlanner().plan(q).intent in ("refuse", "clarify")
    assert says({"intent": "expedite_order", "order_id": A}).plan(q).intent in ("refuse", "clarify")


def test_negation_does_not_block_other_requests():
    assert RulePlanner().plan(f"do not rush {A}, just explain it").intent == "explain_order"
    assert RulePlanner().plan(f"do not wait, expedite {A}").intent == "expedite_order"
    assert RulePlanner().plan(f"explain {A} and {B}").intent == "clarify"


@pytest.mark.parametrize("q,state", [
    ("late orders in sp", "SP"), ("late orders IN RJ", "RJ"), ("late orders in S\u00e3o Paulo", "SP"),
    ("late orders to minas gerais", "MG"), ("overdue in the state of Mato Grosso do Sul", "MS"),
    ("late orders in Paran\u00e1", "PR"), ("orders about to go late", None), ("which are going to be late", None),
    ("late orders for me", None), ("late orders", None)])
def test_state_filter_is_understood(q, state):
    p = RulePlanner().plan(q)
    assert (p.intent, p.state) == ("at_risk_orders", state)


def test_unknown_place_is_questioned_and_filter_is_always_shown(agent, cfg):
    assert RulePlanner().plan("late orders in Lisbon").intent == "clarify"
    assert "all states" in agent.invoke({"query": "late orders"}, cfg)["response"]
    assert says({"intent": "at_risk_orders", "state": "Sao Paulo"}).plan("late in sao paulo").state == "SP"


def test_top_zero_asks_instead_of_crashing():
    assert RulePlanner().plan("top 0 late orders").intent == "clarify"


@pytest.mark.parametrize("body", [None, [1], {"choices": None}, {"choices": [{"message": {"content": None}}]},
                                  {"choices": [{"message": None}]}])
def test_any_malformed_llm_reply_is_a_refusal(body):
    assert llm(body).plan("late orders").intent == "refuse"


def test_arriving_on_the_promised_day_is_on_time(ctx):
    bad = ctx.con.execute("select count(*) from mart_orders where is_late <> (delay_days > 0)").fetchone()[0]
    same_day = ctx.con.execute("select count(*) from mart_orders where delay_days = 0").fetchone()[0]
    assert bad == 0 and same_day > 0


@pytest.fixture(scope="module")
def replay(raw):
    return AppContext.build(raw, as_of="2018-01-15")       # the fixture's peak season has late orders


def test_late_orders_have_no_risk_score_and_come_first(replay):
    r = tools.at_risk_orders(replay, 25)
    late = [o["already_late"] for o in r["orders"]]
    assert any(late) and late == sorted(late, reverse=True)
    assert all((o["risk"] is None) == o["already_late"] == (o["days_overdue"] > 0) for o in r["orders"])
    first = tools.explain_order(replay, r["orders"][0]["order_id"])
    assert first["already_late"] and first["risk"] is None and "past the promised date" in first["reasons"][0]
    due = tools.at_risk_orders(replay, 25, not_yet_due_only=True)["orders"]
    risks = [o["risk"] for o in due]
    assert due and not any(o["already_late"] for o in due) and risks == sorted(risks, reverse=True)
    assert RulePlanner().plan("which orders are at risk").not_yet_due_only
    assert not RulePlanner().plan("which orders are late").not_yet_due_only


def test_delivered_orders_get_an_outcome_not_a_prediction(ctx):
    oid = ctx.con.execute("select order_id from mart_orders where order_status='delivered' limit 1").fetchone()[0]
    r = tools.explain_order(ctx, oid)
    assert r["risk"] is None and "delay_days" in r


def test_approver_is_recorded_and_repeat_is_refused_before_asking(raw):
    ctx = AppContext.build(raw)
    agent, oid = build_agent(ctx), ctx.open_orders()["order_id"].iloc[0]
    one, two = ({"configurable": {"thread_id": t}} for t in ("one", "two"))
    for c in (one, two):                                   # both pending at once
        assert "__interrupt__" in agent.invoke({"query": f"expedite {oid}"}, c)
    agent.invoke(Command(resume={"approved": True, "by": "dana"}), one)
    late = agent.invoke(Command(resume={"approved": True, "by": "lee"}), two)
    again = agent.invoke({"query": f"expedite {oid}"}, {"configurable": {"thread_id": "three"}})
    assert "__interrupt__" not in again
    assert all("already expedited (approved by dana" in x["response"] for x in (late, again))
    assert ctx.con.execute("select approved_by from actions").fetchall() == [("dana",)]


def test_unanswered_chat_approval_is_asked_again_after_restart(raw, tmp_path, monkeypatch, open_oid, capsys):
    db = tmp_path / "ops.duckdb"

    def chat(*answers):
        it = iter(answers)

        def fake(prompt=""):
            a = next(it)
            if a is None:
                raise EOFError                             # window closed at the prompt
            return a
        monkeypatch.setattr("builtins.input", fake)
        assert main(["chat", "--raw", str(raw), "--db", str(db), "--user", "dana", "--planner", "rules"]) == 0
        with duckdb.connect(str(db)) as con:
            n = con.execute("select count(*) from actions").fetchone()[0]
        return n, capsys.readouterr().out

    assert chat(f"expedite {open_oid}", None)[0] == 0
    n, out = chat("y", "")
    assert n == 1 and "Left unanswered last time" in out
    n, out = chat("")
    assert n == 1 and "Left unanswered" not in out


def test_empty_filter_result_is_handled(ctx):
    ctx2 = AppContext(ctx.con, ctx.imputer, ctx.delay_model, {})
    ctx2.open_orders = lambda: ctx.open_orders().iloc[0:0]
    assert tools.at_risk_orders(ctx2, 5)["orders"] == [] and tools.kpis(ctx2)["open_orders"] == 0
    assert isinstance(ctx2.open_orders(), pd.DataFrame)
