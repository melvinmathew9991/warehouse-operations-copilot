import json

import httpx
import pytest

from warehouse_copilot import tools
from warehouse_copilot.planner import LLMPlanner, RulePlanner


def test_tool_validation(ctx, open_oid):
    with pytest.raises(tools.ToolError):
        tools.explain_order(ctx, "not-an-id; drop table orders")
    with pytest.raises(tools.ToolError):
        tools.explain_order(ctx, "0" * 32)
    with pytest.raises(tools.ToolError):
        tools.at_risk_orders(ctx, 5, "S;")
    assert tools.at_risk_orders(ctx, 10_000)["count"] <= tools.MAX_LIMIT
    assert tools.explain_order(ctx, open_oid.upper())["order_id"] == open_oid


def test_expedite_needs_approver_and_an_open_order(ctx, open_oid):
    with pytest.raises(tools.ToolError):
        tools.expedite_order(ctx, open_oid, "x", approved_by="")
    done = ctx.con.execute("select order_id from mart_orders where order_status='delivered' limit 1").fetchone()[0]
    with pytest.raises(tools.ToolError):
        tools.expedite_order(ctx, done, "x", approved_by="human")


def test_missing_dimensions_lists_estimates_with_actions(ctx):
    r = tools.missing_dimensions(ctx, 5)
    assert r["missing_products"] > 0 and len(r["shown"]) <= 5
    assert all(x["action"] in ("use estimate", "measure physically") for x in r["shown"])


@pytest.mark.parametrize("q,intent", [
    ("show the late orders", "at_risk_orders"),
    ("which products have missing dimensions", "missing_dimensions"),
    ("expedite all orders", "refuse"),
    ("hello there", "refuse"),
])
def test_rule_planner(q, intent):
    assert RulePlanner().plan(q).intent == intent


def _llm(handler):
    return LLMPlanner(client=httpx.Client(transport=httpx.MockTransport(handler)))


def _reply(content: str):
    return lambda req: httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_llm_planner_accepts_valid_json():
    p = _llm(_reply(json.dumps({"intent": "kpis"}))).plan("how are we doing")
    assert p.intent == "kpis"


@pytest.mark.parametrize("content", ["not json", json.dumps({"intent": "drop_tables"}),
                                     json.dumps({"intent": "kpis", "limit": -5})])
def test_llm_planner_garbage_becomes_refusal(content):
    assert _llm(_reply(content)).plan("anything").intent == "refuse"


def test_llm_planner_cannot_invent_an_order_id():
    fake = "a" * 32
    p = _llm(_reply(json.dumps({"intent": "expedite_order", "order_id": fake}))).plan("expedite my order")
    assert p.intent == "refuse"


def test_llm_planner_http_error_becomes_refusal():
    assert _llm(lambda r: httpx.Response(500)).plan("x").intent == "refuse"
