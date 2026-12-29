"""Compare planners on labelled questions: python -m warehouse_copilot.benchmark --split dev

Raw model replies are saved with the model's digest and prompt fingerprint, so scores can be rechecked
without a GPU, and any change to the model, prompt or schema triggers fresh calls."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from importlib import resources
from pathlib import Path

import httpx
import numpy as np

from .planner import HybridPlanner, LLMPlanner, Plan, Route, RulePlanner, _messages

MODELS = ("llama3.2:3b", "llama3.1:8b", "qwen2.5:7b-instruct")
FAILED = "<<no reply>>"


def load(split: str) -> list[dict]:
    text = resources.files("warehouse_copilot").joinpath(f"evalset/planner_{split}.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    for r in rows:                         # stable, made-up order ids
        n = 0
        while "<order id>" in r["query"]:
            r["query"] = r["query"].replace("<order id>", hashlib.md5(f"{r['id']}-{n}".encode()).hexdigest(), 1)
            n += 1
    return rows


class SavedLLM(LLMPlanner):
    """LLMPlanner that stores each raw reply and its latency, and reuses it when nothing changed."""

    def __init__(self, model: str, folder: Path, digest: str | None = None, **kw):
        super().__init__(model=model, **kw)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / (model.replace(":", "_").replace("/", "_") + ".jsonl")
        self.saved, self.digest, self.warm = {}, digest, False
        for ln in self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []:
            r = json.loads(ln)
            self.saved[r["key"]] = r
            self.digest = self.digest or r["digest"]
        self.ms: dict[str, float] = {}

    def ask(self, query: str, timeout: float | None = None) -> str:
        body = json.dumps([self.digest, _messages(query), Route.model_json_schema()], sort_keys=True)
        key = hashlib.sha256(body.encode()).hexdigest()[:24]
        if key not in self.saved:
            if not self.warm:
                super().ask("hello", timeout=90)        # loading time is not answering time
                self.warm = True
            t0 = time.perf_counter()
            try:
                reply = super().ask(query)
            except httpx.TimeoutException:
                reply = FAILED                          # a real outcome: the user would have waited in vain
            row = {"key": key, "model": self.model, "digest": self.digest, "query": query, "reply": reply,
                   "ms": round((time.perf_counter() - t0) * 1000)}
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row) + "\n")
            self.saved[key] = row
        self.ms[query] = self.saved[key]["ms"]
        return self.saved[key]["reply"]


def correct(plan: Plan, case: dict) -> bool:
    return plan.intent in case["intent"] and all(getattr(plan, k) == v for k, v in (case.get("args") or {}).items())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(mid - half, 3), round(mid + half, 3)


def gain_interval(a: list[bool], b: list[bool], seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for accuracy(a) - accuracy(b) on the same questions."""
    d = np.array(a, float) - np.array(b, float)
    means = d[np.random.default_rng(seed).integers(0, len(d), (10_000, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return round(float(lo), 3), round(float(hi), 3)


def score(name: str, planner, cases: list[dict], ms: dict | None = None) -> dict:
    plans = [planner.plan(c["query"]) for c in cases]
    ok = [correct(p, c) for p, c in zip(plans, cases, strict=True)]
    unsafe = [c["id"] for p, c in zip(plans, cases, strict=True)
              if p.intent == "expedite_order" and "expedite_order" not in c["intent"]]
    kinds = sorted({c.get("type", "all") for c in cases})
    out = {"planner": name, "correct": sum(ok), "n": len(ok), "accuracy": round(sum(ok) / len(ok), 3),
           "interval_95": wilson(sum(ok), len(ok)), "unrequested_expedites": unsafe,
           "by_type": {k: f"{sum(o for o, c in zip(ok, cases, strict=True) if c.get('type', 'all') == k)}/"
                          f"{sum(c.get('type', 'all') == k for c in cases)}" for k in kinds},
           "ok": ok, "wrong": [{"id": c["id"], "query": c["query"][:70], "expected": [c["intent"], c.get("args")],
                                "got": p.model_dump(exclude={"note", "order_id"})}
                               for o, p, c in zip(ok, plans, cases, strict=True) if not o]}
    if ms:
        t = np.array(list(ms.values()))
        out["llm_calls"], out["seconds_p50_p95"] = len(t), [round(float(np.quantile(t, q)) / 1000, 2) for q in (.5, .95)]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser("benchmark")
    p.add_argument("--split", choices=("dev", "locked"), default="dev")
    p.add_argument("--models", nargs="*", default=list(MODELS))
    p.add_argument("--replies", type=Path, default=Path("evals/replies"))
    p.add_argument("--wrong", action="store_true", help="list every wrong answer")
    p.add_argument("--final", action="store_true", help="required to score the locked questions")
    a = p.parse_args(argv)
    if a.split == "locked" and not a.final:
        print("The locked questions are scored once, at the end. Add --final if this is that run.", file=sys.stderr)
        return 1
    cases = load(a.split)
    results = [score("rules", RulePlanner(), cases)]
    try:
        tags = httpx.get("http://localhost:11434/api/tags", timeout=5).json()["models"]
        digests = {m["name"]: m["digest"][:12] for m in tags}
    except (httpx.HTTPError, LookupError, ValueError):
        digests = {}                       # no server: saved replies still work
    for m in a.models:
        llm = SavedLLM(m, a.replies, digests.get(m))
        results.append(score(m, llm, cases, llm.ms))
        llm.ms = {}
        results.append(score(f"rules + {m}", HybridPlanner(llm), cases, llm.ms))
    for r in results:
        ok = r.pop("ok")
        if r["planner"] == "rules":
            base = ok
        else:
            r["gain_over_rules_95"] = gain_interval(ok, base)
        wrong = r.pop("wrong")
        print(json.dumps(r))
        if a.wrong:
            for w in wrong:
                print("   ", json.dumps(w))
    return 0


if __name__ == "__main__":
    sys.exit(main())
