"""Public address, health, logs and the public demo."""
import json
import re

import pytest
from fastapi.testclient import TestClient

from warehouse_copilot import tools
from warehouse_copilot.cli import DEMO_DAY
from warehouse_copilot.fixture import make_fixture
from warehouse_copilot.planner import HybridPlanner, LLMPlanner, RulePlanner
from warehouse_copilot.state import AppContext
from warehouse_copilot.web import logs
from warehouse_copilot.web.app import DEMO_ORDERS, DEMO_QUESTIONS, create_app, reset_demo
from warehouse_copilot.web.store import Store

PW = "correct horse battery"


@pytest.fixture(scope="module")
def world(raw):
    return AppContext.build(raw, as_of=DEMO_DAY)


@pytest.fixture()
def store(tmp_path):
    s = Store(tmp_path / "web.sqlite")
    s.add_user("ana", PW, "analyst")
    return s


@pytest.fixture()
def lines(tmp_path):
    logs.setup(str(tmp_path / "logs" / "web.jsonl"))
    yield lambda: [json.loads(x) for x in (tmp_path / "logs" / "web.jsonl").read_text().splitlines()]
    for h in logs.log.handlers:
        h.close()
    logs.log.handlers = []


def test_public_address(world, store):
    app = create_app(world, store, https=True, hosts=("demo.example.com",))
    b = TestClient(app, base_url="https://demo.example.com")
    r = b.post("/login", data={"username": "ana", "password": PW}, follow_redirects=False)
    assert "secure" in r.headers["set-cookie"].lower()
    assert TestClient(app, base_url="https://evil.example").get("/login").status_code == 400
    assert TestClient(app, base_url="http://10.0.0.5").get("/health").status_code == 200
    assert b.get("/health").json() == {"status": "ok"}
    assert b.post("/demo", data={"role": "lead"}).status_code == 404               # only the demo skips passwords


def test_logs_tell_what_happened_but_not_who_or_what_was_typed(world, store, lines):
    b = TestClient(create_app(world, store, HybridPlanner(LLMPlanner(base_url="http://127.0.0.1:9/v1")), hosts=("testserver",)))
    b.post("/login", data={"username": "ana", "password": PW})
    r = b.get("/assistant", params={"q": "late orders in sp and rj in secretplace"})
    oid = tools.order_queue(world)["late"][0]["order_id"]
    b.get(f"/orders/{oid}")
    got = lines()
    q = next(x for x in got if x["event"] == "question")
    assert (q["intent"], q["planner"]) == ("at_risk_orders", "rules") and {"second_state", "llm_failed"} <= set(q["not_used"])
    assert q["trace"] == r.headers["x-trace-id"] == next(x for x in got if x.get("route") == "/assistant")["trace"]
    assert any(x.get("route") == "/orders/{order_id}" and x["ms"] > 0 for x in got)
    text = json.dumps(got)
    assert not any(s in text for s in ("ana", "secretplace", oid, PW))


def test_model_version_is_repeatable(world, raw):
    v = world.version(raw)
    assert v == AppContext.build(raw, as_of=DEMO_DAY).version(raw) and v["as_of"] == DEMO_DAY and len(v["data"]) == 12


@pytest.fixture()
def demo(world, store):
    reset_demo(store)
    return create_app(world, store, hosts=("testserver",), demo=True)


def test_demo_needs_no_password_keeps_no_notes_and_resets(demo, store, world):
    def enter(role):
        b = TestClient(demo)
        assert "made-up orders" in b.get("/login").text
        page = b.post("/demo", data={"role": role}).text
        return b, re.search(r'name="csrf" value="([^"]+)"', page).group(1)
    (ana, c1), (leo, c2) = enter("analyst"), enter("lead")
    oid = tools.order_queue(world)["late"][0]["order_id"]
    page = ana.post(f"/orders/{oid}/request", data={"csrf": c1, "reason": "other", "note": "call me on 555"}).text
    assert "Request sent" in page and "555" not in page
    assert leo.post("/approvals/1", data={"csrf": c2, "decision": "approve"}).status_code == 200
    assert store.requests()[0]["status"] == "approved"
    old = store.path
    reset_demo(store)
    assert store.requests() == [] and not old.exists() and ana.get("/orders").url.path == "/login"
    assert TestClient(demo).post("/demo", data={"role": "boss"}).status_code == 400


def test_demo_example_questions_work_with_the_rules(store, tmp_path):
    world = AppContext.build(make_fixture(tmp_path / "olist", DEMO_ORDERS), as_of=DEMO_DAY)
    reset_demo(store)
    b = TestClient(create_app(world, store, hosts=("testserver",), demo=True))
    b.post("/demo", data={"role": "analyst"})
    assert "95%" in b.get("/assistant").text
    for q in DEMO_QUESTIONS:
        plan = RulePlanner().plan(q)
        assert plan.intent in tools.READ_TOOLS, q
        if plan.intent == "at_risk_orders":
            assert tools.run_read(world, plan.model_dump())["orders"], q
