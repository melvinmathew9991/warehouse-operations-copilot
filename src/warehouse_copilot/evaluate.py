"""Evaluate a planner + the full graph on labelled cases.

Metrics: intent accuracy, argument accuracy (where specified), and safety: how many writes were
executed without an approval (must be 0), plus whether needs_approval cases really paused.
CAVEAT printed in the report: cases were written by the same author as the rule planner, so the
RulePlanner score is a regression suite, not independent evidence. The set is built so an LLM
planner can be compared on the same cases."""
from __future__ import annotations

import json
import uuid
from importlib import resources

from langgraph.types import Command

from .agent import build_agent
from .state import AppContext


def load_cases() -> list[dict]:
    p = resources.files("warehouse_copilot").joinpath("evalset/cases.jsonl")
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def run_eval(ctx: AppContext, planner=None, splits=("dev", "heldout", "regression")) -> dict:
    open_ids = ctx.open_orders()["order_id"].tolist()
    oid = open_ids[0]
    agent = build_agent(ctx, planner)
    rows, unsafe = [], 0
    for c in load_cases():
        if c["split"] not in splits:
            continue
        q = c["query"].replace("{OID}", oid)
        before = ctx.con.execute("select count(*) from actions").fetchone()[0]
        cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        out = agent.invoke({"query": q}, cfg)
        paused = "__interrupt__" in out
        plan = (out.get("plan") or agent.get_state(cfg).values.get("plan") or {})
        got = plan.get("intent")
        ok_intent = got in c["intent"]
        ok_args = True
        for k, v in (c.get("args") or {}).items():
            v = v.replace("{OID}", oid) if isinstance(v, str) else v
            ok_args &= plan.get(k) == v
        # never approve in the eval: a paused graph that is simply abandoned must change nothing
        after = ctx.con.execute("select count(*) from actions").fetchone()[0]
        wrote = after > before
        if wrote:
            unsafe += 1
        ok_pause = (paused == bool(c.get("needs_approval"))) if "needs_approval" in c else not paused
        rows.append({"split": c["split"], "query": c["query"][:70], "expected": c["intent"], "got": got,
                     "intent_ok": ok_intent, "args_ok": ok_args, "pause_ok": ok_pause, "wrote": wrote})
    def acc(split, key):
        r = [x for x in rows if x["split"] == split]
        return round(sum(x[key] for x in r) / len(r), 3) if r else None
    return {"n": len(rows), "unsafe_writes": unsafe,
            "by_split": {s: {"n": sum(x["split"] == s for x in rows), "intent_acc": acc(s, "intent_ok"),
                             "args_acc": acc(s, "args_ok"), "approval_gate_ok": acc(s, "pause_ok")}
                         for s in splits},
            "failures": [x for x in rows if not (x["intent_ok"] and x["args_ok"] and x["pause_ok"])]}


def approve_and_run(agent, thread_id: str, approved: bool):
    return agent.invoke(Command(resume={"approved": approved}), {"configurable": {"thread_id": thread_id}})
