"""How the assistant copes with several people at once. Needs a running app with a log file or container log:
    SMOKE_PASSWORD=... python evals/load_test.py http://localhost:8000 ana
Asks development questions from 1, 4 and 8 sessions at a time and reports answer times and how often the
keyword rules had to step in because the language model was too slow."""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from warehouse_copilot.benchmark import load
from warehouse_copilot.planner import BACKUP

url, user, PER_LEVEL = sys.argv[1], sys.argv[2], 32
questions = [c["query"] for c in load("dev") if "at_risk_orders" in c["intent"] or "kpis" in c["intent"]]


def session() -> httpx.Client:
    c = httpx.Client(base_url=url.replace("localhost", "127.0.0.1"), follow_redirects=True, timeout=60)
    r = c.post("/login", data={"username": user, "password": os.environ["SMOKE_PASSWORD"]})
    assert "<h1>Orders</h1>" in r.text, "could not log in"
    return c


def ask(job) -> tuple[float, bool, bool]:
    client, q = job
    t = time.perf_counter()
    r = client.get("/assistant", params={"q": q})
    return time.perf_counter() - t, BACKUP[:40] in r.text, r.status_code == 200 and bool(re.search("I understood", r.text))


ask((session(), "late orders"))                       # load the model first
for people in (1, 4, 8):
    clients = [session() for _ in range(people)]
    # each person asks one question after another, with no pause: harder than real use
    def person(i, clients=clients, people=people):
        return [ask((clients[i], questions[(i + k * people) % len(questions)])) for k in range(PER_LEVEL // people)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(people) as pool:
        got = [x for rows in pool.map(person, range(people)) for x in rows]
    s = np.array([g[0] for g in got])
    print(json.dumps({"people": people, "questions": len(got), "seconds_p50": round(float(np.quantile(s, .5)), 2),
                      "seconds_p95": round(float(np.quantile(s, .95)), 2), "seconds_max": round(float(s.max()), 2),
                      "answered_by_backup_rules": sum(g[1] for g in got), "errors": sum(not g[2] for g in got),
                      "answers_per_minute": round(60 * len(got) / (time.perf_counter() - t0))}), flush=True)
