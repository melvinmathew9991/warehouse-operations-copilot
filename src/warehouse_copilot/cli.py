from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import uuid
from datetime import date
from pathlib import Path

import duckdb

from .fixture import make_fixture
from .state import AppContext

STORE = os.environ.get("WAREHOUSE_STORE", "data/warehouse_web.sqlite")

DEMO_DAY = "2018-01-15"           # when the made-up orders include late ones


def _user(a) -> int:
    from .web.store import Store, StoreError
    store = Store(a.store or STORE)
    if a.action == "list":
        for r in store.users():
            print(f"{r['username']:<20} {r['role']:<8} {'disabled' if r['disabled'] else 'active'}")
        return 0
    if not a.name:
        print("a user name is needed", file=sys.stderr)
        return 1
    try:
        if a.action == "disable":
            store.disable_user(a.name)
        else:
            pw = sys.stdin.readline().rstrip("\r\n") if a.password_stdin else getpass.getpass("Password (12 characters or more): ")
            if not a.password_stdin and pw != getpass.getpass("Repeat password: "):
                raise StoreError("the passwords do not match")
            store.add_user(a.name, pw, a.role) if a.action == "add" else store.set_password(a.name, pw)
    except StoreError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"done: {a.name}")
    return 0


def _monitor(a) -> int:
    import pandas as pd

    from . import monitor as m
    from .mart import build_mart
    try:
        model = AppContext.build(Path(a.raw), as_of=a.trained_on).delay_model
        con = build_mart(Path(a.raw))
    except ValueError as e:
        print(f"cannot use this data: {e}", file=sys.stderr)
        return 1
    mart, end = con.execute("select * from mart_orders order by order_id").df(), con.execute("select as_of from meta").fetchone()[0]
    last = pd.Timestamp(a.as_of or end)
    if not pd.Timestamp(a.trained_on) < last <= pd.Timestamp(end).normalize() + pd.Timedelta(days=1):
        print(f"--as-of must be after --trained-on and no later than the data ({end:%Y-%m-%d})", file=sys.stderr)
        return 1
    days = [last - pd.Timedelta(weeks=w) for w in reversed(range(a.weeks))]
    rows = [m.signals(mart, model, a.trained_on, d) for d in days if d > pd.Timestamp(a.trained_on)]
    for r in rows:
        r |= {"trained_on": a.trained_on, "risk_source": model.source, "alerts": m.alerts(r)}
        if a.hindsight:
            r["later_missed"] = m.later_missed(mart, r["day"], end)
    if a.log:
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
        with open(a.log, "a", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    print(m.report(rows))
    if a.hindsight:
        print("\nWith hindsight:", json.dumps(m.score_alerts(rows), indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser("warehouse-copilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixture")
    f.add_argument("out")
    f.add_argument("--orders", type=int, default=4000)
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
    w = sub.add_parser("web", help="run the web app on this computer")
    w.add_argument("--raw", help="folder with the Olist CSVs (not needed with --demo)")
    w.add_argument("--as-of", type=lambda v: date.fromisoformat(v).isoformat(), metavar="YYYY-MM-DD", default="2018-07-01",
                   help="date to replay (default 2018-07-01, when Olist orders were still in progress)")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--host", default="127.0.0.1", help="address to listen on; 0.0.0.0 inside a container")
    w.add_argument("--allow-host", action="append", default=os.environ.get("WAREHOUSE_ALLOW_HOSTS", "").split(), metavar="NAME",
                   help="public host name, e.g. demo.example.com; repeatable (or WAREHOUSE_ALLOW_HOSTS)")
    w.add_argument("--https", action="store_true", default=os.environ.get("WAREHOUSE_HTTPS") == "1",
                   help="an HTTPS proxy is in front: send the login cookie over HTTPS only (or WAREHOUSE_HTTPS=1)")
    w.add_argument("--demo", action="store_true", help="public demo: made-up data, no passwords, wiped daily, keyword rules")
    w.add_argument("--log", default="data/logs/web.jsonl", help="JSON log file, or - for standard output")
    mo = sub.add_parser("monitor", help="check whether the risk model still fits recent orders")
    mo.add_argument("--raw", required=True, help="folder with the Olist CSVs")
    for flag, need in (("--trained-on", True), ("--as-of", False)):
        mo.add_argument(flag, required=need, type=lambda v: date.fromisoformat(v).isoformat(), metavar="YYYY-MM-DD",
                        help="day the model was trained" if need else "day to check (default: the last day in the data)")
    mo.add_argument("--weeks", type=int, default=1, help="also check this many weeks back, one line per week")
    mo.add_argument("--log", help="append the numbers to this JSON-lines file")
    mo.add_argument("--hindsight", action="store_true", help="score the alerts against what happened later")
    w.add_argument("--planner", choices=("rules", "hybrid"), default="hybrid")
    u = sub.add_parser("user", help="manage web app accounts")
    u.add_argument("action", choices=("add", "password", "disable", "list"))
    u.add_argument("name", nargs="?")
    u.add_argument("--password-stdin", action="store_true", help="read the password from standard input, for scripts")
    u.add_argument("--role", choices=("analyst", "lead"), default="analyst")
    for s in (w, u):
        s.add_argument("--store", help="SQLite file with accounts, requests and the audit log "
                                       "(default: warehouse_web.sqlite inside data/)")
    a = p.parse_args(argv)
    if a.cmd == "user":
        return _user(a)
    if a.cmd == "web":
        from .web.app import serve
        if a.demo:
            a.planner = "rules"
        elif not a.raw:
            p.error("web needs --raw, or --demo")
        return serve(a.raw, DEMO_DAY if a.demo else a.as_of, a.store or STORE, a.port, a.planner, a.host, tuple(a.allow_host),
                     a.https, a.demo, a.log)
    if a.cmd == "monitor":
        return _monitor(a)
    if a.cmd == "fixture":
        make_fixture(Path(a.out), a.orders)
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
        from .evaluate import run_eval
        print(json.dumps(run_eval(ctx, planner), indent=2))
        return 0
    return _chat(ctx, planner, db_path, a.user or getpass.getuser())


def _chat(ctx: AppContext, planner, db_path: str, user: str) -> int:
    from langgraph.types import Command  # slow to load, and only the terminal chat needs it

    from .agent import build_agent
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
        ctx.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
