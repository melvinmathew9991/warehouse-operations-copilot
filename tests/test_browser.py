"""The whole journey in a real browser: pip install -e ".[browser]"; uses installed Edge or Chrome, else skips."""
import re
import socket
import threading
import time

import pytest

from warehouse_copilot.state import AppContext
from warehouse_copilot.web.app import create_app
from warehouse_copilot.web.store import Store

sync = pytest.importorskip("playwright.sync_api")
PW = "correct horse battery"


@pytest.fixture(scope="module")
def site(raw, tmp_path_factory):
    import uvicorn
    store = Store(tmp_path_factory.mktemp("web") / "web.sqlite")
    store.add_user("ana", PW, "analyst")
    store.add_user("leo", PW, "lead")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(AppContext.build(raw, as_of="2018-01-15"), store),
                                           host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://localhost:{port}"
    server.should_exit = True
    t.join(5)


@pytest.fixture(scope="module")
def browser():
    with sync.sync_playwright() as p:
        for channel in ("msedge", "chrome"):
            try:
                b = p.chromium.launch(channel=channel)
                break
            except sync.Error:
                continue
        else:
            pytest.skip("no Edge or Chrome installed")
        yield b
        b.close()


def login(browser, site, name, **kw):
    page = browser.new_context(**kw).new_page()
    page.set_default_timeout(8000)
    page.goto(site)
    page.get_by_label("User name").fill(name)
    page.get_by_label("Password").fill(PW)
    page.get_by_role("button", name="Log in").click()
    return page


def test_find_request_and_approve(browser, site):
    ana = login(browser, site, "ana")
    errors = []
    ana.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    ana.get_by_role("link", name="Not due yet").click()
    ana.get_by_label("Going to").select_option("SP")                         # filters by itself
    ana.wait_for_url("**state=SP*")
    ana.locator("tbody a.id").first.click()
    oid = ana.locator("#oid").inner_text()
    ana.get_by_label("Reason").select_option("complaint")
    ana.get_by_role("button", name="Request expedite").click()
    assert ana.get_by_text("Request sent").is_visible() and not errors
    leo = login(browser, site, "leo")
    leo.get_by_role("link", name=re.compile("Approvals")).click()
    assert oid in leo.locator("article").inner_text()
    leo.get_by_label("Note").fill("ok")
    leo.get_by_label("Note").press("Enter")                                  # must not count as a decision
    leo.wait_for_timeout(300)
    assert leo.get_by_role("button", name="Approve").is_visible()
    leo.get_by_role("button", name="Approve").click()
    leo.get_by_text("Nothing is waiting").wait_for()
    ana.reload()
    assert "Approved by leo" in ana.locator(".history").inner_text()


def test_phone_width_and_keyboard(browser, site):
    page = login(browser, site, "ana", viewport={"width": 375, "height": 740})
    for path in ("/orders", "/overview", "/approvals", "/assistant"):
        page.goto(site + path)
        assert page.evaluate("document.documentElement.scrollWidth") <= 375, path
    page.keyboard.type("late orders")                                        # the question box has focus
    page.keyboard.press("Enter")
    page.get_by_text("I understood").wait_for()


def test_back_works_after_asking(browser, site):
    page = login(browser, site, "ana")
    page.goto(site + "/assistant")
    page.get_by_label("Your question").fill("orders at risk")
    page.keyboard.press("Enter")
    page.locator("tbody a.id").first.click()
    page.locator("#oid").wait_for()
    page.go_back()
    page.get_by_text("I understood").wait_for()
    assert page.get_by_role("button", name="Ask").is_enabled()
