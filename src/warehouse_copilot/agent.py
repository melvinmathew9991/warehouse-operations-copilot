"""LangGraph agent: plan -> (read tool | approval-gated write) -> respond.

Safety is structural: the only path to `execute` goes through `approval`, which calls
`interrupt()`. The planner cannot skip it, and a rejected or never-answered approval executes
nothing. State is checkpointed to SQLite so a pending approval survives a process restart.
"""
from __future__ import annotations

import sqlite3
import time
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import tools
from .planner import Plan, RulePlanner
from .state import AppContext

MAX_QUERY_CHARS = 500


class S(TypedDict, total=False):
    query: str
    plan: dict
    result: Any
    approved: bool
    approved_by: str
    response: str
    trace: list


def _t(state: S, node: str, t0: float, **kw) -> list:
    return [*state.get("trace", []), {"node": node, "ms": round((time.perf_counter() - t0) * 1000, 2), **kw}]


def build_agent(ctx: AppContext, planner=None, checkpoint_path: str | None = None):
    planner = planner or RulePlanner()

    def plan_node(state: S) -> S:
        t0 = time.perf_counter()
        q = (state.get("query") or "")[:MAX_QUERY_CHARS]
        p = planner.plan(q) if q.strip() else Plan(intent="clarify", note="empty request")
        return {"plan": p.model_dump(), "trace": _t(state, "plan", t0, intent=p.intent)}

    def route(state: S) -> str:
        i = state["plan"]["intent"]
        if i in tools.READ_TOOLS:
            return "run_read"
        if i == "expedite_order":
            return "approval"
        return "respond"

    def run_read(state: S) -> S:
        t0 = time.perf_counter()
        p = state["plan"]
        try:
            if p["intent"] == "kpis":
                res = tools.kpis(ctx)
            elif p["intent"] == "at_risk_orders":
                res = tools.at_risk_orders(ctx, p.get("limit") or 10, p.get("state"),
                                           p.get("not_yet_due_only", False))
            elif p["intent"] == "explain_order":
                res = tools.explain_order(ctx, p.get("order_id"))
            else:
                res = tools.missing_dimensions(ctx, p.get("limit") or 10)
        except tools.ToolError as e:
            res = {"error": str(e)}
        return {"result": res, "trace": _t(state, "run_read", t0, tool=p["intent"])}

    def approval(state: S) -> S:
        p = state["plan"]
        try:
            info = tools.explain_order(ctx, tools.check_expeditable(ctx, p.get("order_id")))
        except tools.ToolError as e:
            return {"result": {"error": str(e)}, "approved": False,
                    "trace": _t(state, "approval", time.perf_counter(), skipped="invalid order")}
        t0 = time.perf_counter()
        decision = interrupt({"action": "expedite_order", "order_id": info["order_id"],
                              "status": info["status"], "already_late": info["already_late"],
                              "risk": info["risk"],
                              "reasons": info["reasons"],
                              "question": "Approve expediting this order? (resume with {'approved': true/false, 'by': name})"})
        ok = bool(isinstance(decision, dict) and decision.get("approved") is True)
        by = str(decision.get("by") or "human")[:80] if ok else ""
        return {"approved": ok, "approved_by": by, "trace": _t(state, "approval", t0, approved=ok)}

    def after_approval(state: S) -> str:
        return "execute" if state.get("approved") else "respond"

    def execute(state: S) -> S:
        t0 = time.perf_counter()
        p = state["plan"]
        try:
            res = tools.expedite_order(ctx, p["order_id"], p.get("note", ""), approved_by=state.get("approved_by", ""))
        except tools.ToolError as e:
            res = {"error": str(e)}
        return {"result": res, "trace": _t(state, "execute", t0)}

    def respond(state: S) -> S:
        p, res = state["plan"], state.get("result")
        if p["intent"] in ("refuse", "clarify"):
            text = p.get("note") or "I can't help with that."
        elif p["intent"] == "expedite_order" and not state.get("approved") and not (res and "recorded" in res):
            text = (res or {}).get("error") or "Expedite not approved; nothing was changed."
        else:
            text = _format(p["intent"], res)
        return {"response": text, "trace": _t(state, "respond", time.perf_counter())}

    g = StateGraph(S)
    for name, fn in [("plan", plan_node), ("run_read", run_read), ("approval", approval),
                     ("execute", execute), ("respond", respond)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route, {"run_read": "run_read", "approval": "approval", "respond": "respond"})
    g.add_edge("run_read", "respond")
    g.add_conditional_edges("approval", after_approval, {"execute": "execute", "respond": "respond"})
    g.add_edge("execute", "respond")
    g.add_edge("respond", END)

    if checkpoint_path:
        conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
        saver = SqliteSaver(conn)
    else:
        saver = MemorySaver()
    return g.compile(checkpointer=saver)


def _format(intent: str, res: Any) -> str:
    if isinstance(res, dict) and "error" in res:
        return f"Error: {res['error']}"
    if intent == "kpis":
        return (f"{res['delivered_orders']} delivered, late rate {res['late_rate']:.1%}, avg delay "
                f"{res['avg_delay_days']} d; {res['open_orders']} open ({res['open_overdue']} overdue, "
                f"{res['open_stalled']} of them by more than {tools.STALLED_DAYS} d).")
    if intent == "at_risk_orders":
        # full ids: they have to be pasted back to explain or expedite an order
        lines = [f"{o['order_id']} {o['customer_state']} "
                 + (f"LATE by {o['days_overdue']} d" if o["already_late"]
                    else f"due in {-o['days_overdue']} d, risk {o['risk']}") for o in res["orders"]]
        if res["stalled_not_shown"]:
            lines.append(f"Not listed: {res['stalled_not_shown']} stalled orders, more than "
                         f"{tools.STALLED_DAYS} d overdue.")
        return (f"Showing {res['count']} orders, {res['state'] or 'all states'} ({res['late_total']} late, "
                f"{res['not_yet_due_total']} not yet due; risk from {res['risk_source']}):\n") + "\n".join(lines)
    if intent == "explain_order":
        why = "; ".join(res["reasons"]) or "no specific risk factors found"
        if res["risk"] is not None:
            head = f"risk of being late {res['risk']}"
        elif res["already_late"]:
            head = "LATE"
        elif "delay_days" in res:
            d = res["delay_days"]
            head = f"arrived {d} d late" if d > 0 else f"arrived on time ({-d} d early)" if d else "arrived on the promised day"
        else:
            head = "no prediction for this status"
        return f"Order {res['order_id']} is {res['status']}, {head}: {why}."
    if intent == "missing_dimensions":
        lines = [f"{r['product_id'][:8]}… {r['category']}: ~{r['weight_g_est']} g "
                 f"{r['weight_g_range']} -> {r['action']}" for r in res["shown"]]
        return f"{res['missing_products']} products lack dimensions:\n" + "\n".join(lines)
    if intent == "expedite_order":
        return f"Expedite recorded for {res['order_id']}."
    return str(res)
