from __future__ import annotations

import argparse
import getpass
import json
import sys
import uuid
from datetime import date
from pathlib import Path

import duckdb
from langgraph.types import Command

from .agent import build_agent
from .evaluate import run_eval
from .fixture import make_fixture
from .state import AppContext


def main(argv=None) -> int:
    p = argparse.ArgumentParser("warehouse-copilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixture")
    f.add_argument("out")
    for n in ("report", "eval", "chat", "mcp"):
        s = sub.add_parser(n)
        s.add_argument("--raw", required=True, help="folder with the Olist CSVs")
        s.add_argument("--as-of", type=lambda v: date.fromisoformat(v).isoformat(), metavar="YYYY-MM-DD",
                       help="replay the data as it looked at the start of this day")
        if n in ("eval", "chat"):
            s.add_argument("--planner", choices=("rules", "llm", "hybrid"),
                           default="hybrid" if n == "chat" else "rules",
                           help="hybrid: a local LLM, with the rules as backup if it is unavailable (see README)")
        if n == "chat":
            s.add_argument("--db", help="DuckDB file that keeps approved expedites "
                                        "(default: warehouse_copilot.duckdb inside the --raw folder; "
                                        "a replay gets its own file)")
            s.add_argument("--user", default=None, help="name recorded as approver (default: your OS account name)")
    a = p.parse_args(argv)
    if a.cmd == "fixture":
        make_fixture(Path(a.out))
        print(f"fixture written to {a.out}")
        return 0
    if a.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main(a.raw, a.as_of)
        return 0
    # only chat records real expedites, so only chat uses a file; report and eval stay in memory
    db_path = ":memory:"
    if a.cmd == "chat":
        db_path = a.db or str(Path(a.raw) / f"warehouse_copilot{'_replay_' + a.as_of if a.as_of else ''}.duckdb")
    try:
        ctx = AppContext.build(Path(a.raw), db_path, a.as_of)
    except duckdb.IOException as e:
        print(f"cannot open {db_path} (is another chat using it?): {e}", file=sys.stderr)
        return 1
    except ValueError as e:              # missing files/columns, or too little history before --as-of
        print(f"cannot use this data: {e}", file=sys.stderr)
        return 1
    planner = None
    if getattr(a, "planner", "rules") != "rules":
        from .planner import HybridPlanner, LLMPlanner
        llm = LLMPlanner()
        print(f"Loading {llm.model}...", file=sys.stderr)
        if not llm.warm_up():
            print(f"No usable LLM at {llm.url}; "
                  + ("using rules only." if a.planner == "hybrid" else "cannot continue."), file=sys.stderr)
            if a.planner == "llm":
                return 1
        planner = HybridPlanner(llm) if a.planner == "hybrid" else llm
    if a.cmd == "report":
        print(json.dumps(ctx.reports, indent=2, default=str))
        return 0
    if a.cmd == "eval":
        print(json.dumps(run_eval(ctx, planner), indent=2))
        return 0
    return _chat(ctx, planner, db_path, a.user or getpass.getuser())


def _chat(ctx: AppContext, planner, db_path: str, user: str) -> int:
    # unanswered approvals live next to the expedites, so closing the window does not lose them
    agent = build_agent(ctx, planner, None if db_path == ":memory:" else db_path + ".pending.sqlite")
    saver = agent.checkpointer

    def finish(out: dict, cfg: dict) -> None:
        if "__interrupt__" in out:
            info = out["__interrupt__"][0].value
            what = "LATE" if info["already_late"] else f"risk {info['risk']}"
            ans = input(f"APPROVAL NEEDED ({user}): expedite {info['order_id']}, {what} "
                        f"({'; '.join(info['reasons'])}). Approve? [y/N] ").strip().lower()
            out = agent.invoke(Command(resume={"approved": ans == "y", "by": user}), cfg)
        print(out["response"])
        saver.delete_thread(cfg["configurable"]["thread_id"])      # only unanswered approvals are kept

    print("Ask about orders (blank line to quit). Expedites need your approval.")
    print(f"Approved expedites are saved to {db_path}")
    try:
        for tid in sorted({c.config["configurable"]["thread_id"] for c in saver.list(None)}):
            cfg = {"configurable": {"thread_id": tid}}
            waiting = agent.get_state(cfg).interrupts
            if waiting:
                print("Left unanswered last time:")
                finish({"__interrupt__": waiting}, cfg)
            else:
                saver.delete_thread(tid)
        while q := input("> ").strip():
            cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
            finish(agent.invoke({"query": q}, cfg), cfg)
    except (EOFError, KeyboardInterrupt):
        print("\nClosed. An unanswered approval will be asked again next time.")
    finally:
        if hasattr(saver, "conn"):
            saver.conn.close()
        ctx.con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
