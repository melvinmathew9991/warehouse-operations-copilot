import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from warehouse_copilot import tools
from warehouse_copilot.state import AppContext
from warehouse_copilot.web import store as store_module
from warehouse_copilot.web.app import create_app
from warehouse_copilot.web.store import Store, StoreError

PW = "correct horse battery"


@pytest.fixture(scope="module")
def world(raw):
    return AppContext.build(raw, as_of="2018-01-15")


@pytest.fixture()
def store(tmp_path):
    s = Store(tmp_path / "web.sqlite")
    for name, role in [("ana", "analyst"), ("leo", "lead"), ("lia", "lead")]:
        s.add_user(name, PW, role)
    return s


@pytest.fixture()
def app(world, store):
    return create_app(world, store, hosts=("testserver",))


class Browser(TestClient):
    def post_form(self, url, **data):
        page = self.get("/orders").text
        data.setdefault("csrf", re.search(r'name="csrf" value="([^"]+)"', page).group(1))
        return self.post(url, data=data)


@pytest.fixture()
def login(app):
    def go(name):
        b = Browser(app)
        assert b.post("/login", data={"username": name, "password": PW}).url.path == "/orders"
        return b
    return go


@pytest.fixture(scope="module")
def late(world):
    return [o["order_id"] for o in tools.order_queue(world)["late"]]


def test_full_journey(login, late, store):
    ana, leo = login("ana"), login("leo")
    assert late[0] in ana.get("/orders?tab=late").text
    r = ana.post_form(f"/orders/{late[0]}/request", reason="complaint", note="called twice")
    assert "Request sent" in r.text
    page = leo.get("/approvals").text
    assert late[0] in page and "called twice" in page and "Customer complaint" in page
    rid = store.requests(pending=True)[0]["id"]
    assert leo.post_form(f"/approvals/{rid}", decision="approve").status_code == 200
    done = store.requests(order_id=late[0])[0]
    assert (done["status"], done["requested_by"], done["decided_by"]) == ("approved", "ana", "leo")
    assert "Approved by leo" in ana.get(f"/orders/{late[0]}").text


@pytest.mark.parametrize("url", ["/orders", "/overview", "/approvals", "/assistant", "/orders/" + "0" * 32])
def test_every_page_needs_a_login(app, url):
    assert TestClient(app).get(url).url.path == "/login"


def test_forbidden_actions(login, late, store, app):
    ana, leo = login("ana"), login("leo")
    rid = store.request_expedite(late[1], "leo", "complaint")
    assert ana.post_form(f"/approvals/{rid}", decision="approve").status_code == 403         # not a lead
    assert "another shift lead" in leo.post_form(f"/approvals/{rid}", decision="approve").text   # own request
    assert leo.post_form(f"/approvals/{rid}", decision="approve", csrf="forged").status_code == 403
    assert ana.post_form(f"/orders/{late[2]}/request", reason="complaint", csrf="").status_code == 403
    assert TestClient(app).post(f"/approvals/{rid}", data={"decision": "approve"}).url.path == "/login"
    evil = login("lia")
    evil.headers["origin"] = "https://evil.example"
    assert evil.post(f"/approvals/{rid}", data={"decision": "approve"}).status_code == 403
    assert store.get_request(rid)["status"] == "pending"


def test_database_itself_blocks_self_approval_duplicates_and_audit_edits(store, late):
    rid = store.request_expedite(late[0], "leo", "complaint")
    db = sqlite3.connect(store.path)
    for sql in (f"update requests set status='approved', decided_by='LEO', decided_at='x' where id={rid}",
                f"insert into requests (order_id, requested_by, reason, note, requested_at) values ('{late[0]}','ana','other','','x')",
                "delete from audit", "update audit set username='x'"):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(sql)
        db.rollback()
    db.close()


def test_request_rules(login, late, store, world):
    ana, leo = login("ana"), login("leo")
    assert ana.post_form(f"/orders/{late[0]}/request", reason="").status_code == 409
    assert ana.post_form(f"/orders/{late[0]}/request", reason="other", note=" ").status_code == 409
    gone = world.con.execute("select order_id from mart_orders where order_status='delivered' limit 1").fetchone()[0]
    assert "only open orders" in ana.post_form(f"/orders/{gone}/request", reason="complaint").text
    ana.post_form(f"/orders/{late[0]}/request", reason="complaint")
    assert "already has a request" in ana.post_form(f"/orders/{late[0]}/request", reason="complaint").text
    rid = store.requests(pending=True)[0]["id"]
    assert leo.post_form(f"/approvals/{rid}", decision="reject").status_code == 409              # needs a note
    leo.post_form(f"/approvals/{rid}", decision="reject", note="truck already left")
    assert "already rejected" in leo.post_form(f"/approvals/{rid}", decision="approve").text
    assert "Request sent" in ana.post_form(f"/orders/{late[0]}/request", reason="complaint").text   # may ask again


def test_order_delivered_before_approval_is_refused(login, raw, store):
    ctx = AppContext.build(raw, as_of="2018-01-15")
    oid = tools.order_queue(ctx)["late"][0]["order_id"]
    rid = store.request_expedite(oid, "ana", "complaint")
    ctx.con.execute("update mart_orders set order_status='delivered' where order_id=?", [oid])
    b = Browser(create_app(ctx, store, hosts=("testserver",)))
    b.post("/login", data={"username": "leo", "password": PW})
    assert "only open orders" in b.post_form(f"/approvals/{rid}", decision="approve").text
    assert store.get_request(rid)["status"] == "pending"


def test_login_limits_and_sessions(app, store, login, monkeypatch):
    b = TestClient(app)
    wrong = b.post("/login", data={"username": "ana", "password": "nope"})
    unknown = b.post("/login", data={"username": "nobody", "password": "nope"})
    assert wrong.status_code == unknown.status_code == 401
    assert "Wrong user name or password" in wrong.text and "Wrong user name or password" in unknown.text
    for _ in range(4):
        b.post("/login", data={"username": "ana", "password": "nope"})
    assert "Too many" in b.post("/login", data={"username": "ana", "password": PW}).text
    leo = login("leo")
    cookie = b.post("/login", data={"username": "lia", "password": PW}, follow_redirects=False).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    store.set_password("leo", PW + "!")                                  # logs out everywhere
    assert leo.get("/orders").url.path == "/login"
    monkeypatch.setattr(store_module, "IDLE", timedelta(seconds=-1))
    assert b.get("/orders").url.path == "/login"
    with pytest.raises(StoreError):
        store.add_user("new", "short", "analyst")
    raw_db = store.path.read_bytes() + b"".join(p.read_bytes() for p in store.path.parent.glob("*-wal"))
    assert PW.encode() not in raw_db and b"$argon2id$" in raw_db


def test_logout_ends_the_session_on_the_server(login):
    b = login("ana")
    token = b.cookies["session"]
    b.post_form("/logout")
    b.cookies.set("session", token)
    assert b.get("/orders").url.path == "/login"


def test_assistant_answers_and_never_writes(login, late, store):
    b = login("ana")
    r = b.get("/assistant", params={"q": "top 3 late orders"}).text
    assert "I understood" in r and all(x in r for x in late[:3]) and late[3] not in r
    r = b.get("/assistant", params={"q": f"expedite {late[0]}"}).text
    assert f"/orders/{late[0]}#request" in r and store.requests() == []
    assert "&lt;script&gt;" in b.get("/assistant", params={"q": "<script>alert(1)</script>"}).text
    assert "Thank you" in b.post_form("/assistant/feedback", message="odd", understood="x").text


def test_pages_agree_with_the_tools(login, world):
    b, q, k = login("ana"), tools.order_queue(world), tools.kpis(world)
    text = b.get("/orders").text
    assert all(f'<span class="count">{len(q[g])}</span>' in text for g in q)
    assert sum(map(len, q.values())) == k["open_orders"] and len(q["stalled"]) == k["open_stalled"]
    assert f'{k["late_rate"] * 100:.1f}%' in b.get("/overview").text
    assert b.get("/orders?state=XX").status_code == b.get("/orders/bad").status_code == b.get("/nothing").status_code == 404


def test_parallel_users_get_the_right_order(login, world):
    b = login("ana")
    ids = [r[0] for r in world.con.execute("select order_id from mart_orders order by 1 limit 120").fetchall()]

    def get(oid):
        r = b.get(f"/orders/{oid}")
        return r.status_code == 200 and f'id="oid">{oid}<' in r.text and tools.explain_order(world, oid)["order_id"] == oid
    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(get, ids))


def test_only_one_of_many_simultaneous_requests_wins(store, late):
    def ask(name):
        try:
            return store.request_expedite(late[0], name, "complaint")
        except StoreError:
            return None
    with ThreadPoolExecutor(8) as pool:
        assert sum(x is not None for x in pool.map(ask, ["ana", "leo", "lia"] * 5)) == 1


def test_assistant_answers_are_readable(login):
    b = login("ana")

    def ask(q):
        return b.get("/assistant", params={"q": q}).text
    assert "covers all dates" in ask("late orders this week") and "covers all dates" not in ask("late orders")
    many = ask("top 500 late orders")
    assert "up to 25 orders" in many and "25 at most" in many
    assert "RJ is not included" in ask("late orders in SP and RJ") and "not due yet" in ask("orders not late")
    dims = ask("products missing weight")
    assert " kg)" in dims and "nan" not in dims.lower().split("<main")[1] and "[" not in dims.split("<main")[1]
    assert "delivered orders arrived late" in ask("overview")


def test_bad_addresses_get_a_page_not_raw_json(login):
    r = login("ana").get("/orders?p=abc")
    assert r.status_code == 400 and "not valid" in r.text and "text/html" in r.headers["content-type"]


def test_starting_twice_explains_itself(raw, store, capsys):
    import socket

    from warehouse_copilot.web.app import serve
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert serve(str(raw), "2018-01-15", str(store.path), s.getsockname()[1], "rules") == 1
    assert "already in use" in capsys.readouterr().err


def test_late_orders_are_only_late_orders(login, world):
    b, queues = login("ana"), {s: tools.order_queue(world, s) for s in tools.STATES_ORDER}
    for s, q in queues.items():
        r = tools.at_risk_orders(world, 25, s)
        assert [o["order_id"] for o in r["orders"]] == [o["order_id"] for o in q["late"]][:25]
    some = next(s for s, q in queues.items() if q["late"] and q["risk"])
    n = len(queues[some]["late"])
    assert f"Showing {min(n, 10)} of {n}." in b.get("/assistant", params={"q": f"late orders in {some}"}).text
    none = next(s for s, q in queues.items() if not q["late"] and q["risk"])
    text = b.get("/assistant", params={"q": f"late orders in {none}"}).text
    assert "No orders are late in" in text and f"See the {len(queues[none]['risk'])} not due yet" in text
