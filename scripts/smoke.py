"""Does a running copy work? Standard library only: python scripts/smoke.py URL [USER], password in SMOKE_PASSWORD.
Without a user it enters the public demo. Reads pages only; changes nothing."""
import http.cookiejar
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

url, user = sys.argv[1].rstrip("/"), sys.argv[2] if len(sys.argv) > 2 else None
web = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def get(path: str, **form) -> str:
    data = urllib.parse.urlencode(form).encode() if form else None
    return web.open(url + path, data, timeout=30).read().decode()


for _ in range(120):
    try:
        assert '"ok"' in get("/health")
        break
    except (urllib.error.URLError, OSError):
        time.sleep(1)
else:
    sys.exit("the app did not start within 2 minutes")
page = get("/login", username=user, password=os.environ["SMOKE_PASSWORD"]) if user else get("/demo", role="analyst")
assert "<h1>Orders</h1>" in page, "could not log in"
order = re.search(r'href="/orders/([0-9a-f]{32})"', page)
assert order and order.group(1) in get(f"/orders/{order.group(1)}"), "no late order to open"
assert "orders that are late" in get("/assistant?q=late+orders"), "the assistant did not answer"
assert "delivered" in get("/overview").lower()
print("ok: health, login, orders, one order, assistant, overview")
