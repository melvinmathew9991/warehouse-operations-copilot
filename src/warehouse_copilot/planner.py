"""Turn a user message into a validated Plan. Two interchangeable planners:

* RulePlanner: deterministic keyword/regex rules. Used by tests, CI and the offline demo.
* LLMPlanner: asks an OpenAI-compatible chat endpoint (e.g. Ollama) for JSON, then validates it
  with the same pydantic schema. Any invalid output becomes a refusal, never an action.

Either way the planner only *proposes*. What may run, and whether a write needs approval, is
decided by the graph and the tools, not by the planner."""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from .delay import STATES_ORDER

Intent = Literal["kpis", "at_risk_orders", "explain_order", "missing_dimensions",
                 "expedite_order", "clarify", "refuse"]
HEX = re.compile(r"\b[0-9a-fA-F]{32}\b")
STATE_NAMES = {
    "acre": "AC", "alagoas": "AL", "amapa": "AP", "amazonas": "AM", "bahia": "BA", "ceara": "CE",
    "distrito federal": "DF", "espirito santo": "ES", "goias": "GO", "maranhao": "MA", "mato grosso": "MT",
    "mato grosso do sul": "MS", "minas gerais": "MG", "para": "PA", "paraiba": "PB", "parana": "PR",
    "pernambuco": "PE", "piaui": "PI", "rio de janeiro": "RJ", "rio grande do norte": "RN",
    "rio grande do sul": "RS", "rondonia": "RO", "roraima": "RR", "santa catarina": "SC",
    "sao paulo": "SP", "sergipe": "SE", "tocantins": "TO"}
PLACE = r"\b(?i:(in|to|for|from|state))\s+(?i:the\s+)?(?i:state\s+of\s+)?"
STATE_NAME = re.compile(PLACE + "(?i:(" + "|".join(sorted(STATE_NAMES, key=len, reverse=True)) + r"))\b")
STATE_CODE = re.compile(PLACE + r"([A-Za-z]{2})\b")
UNKNOWN_PLACE = re.compile(PLACE + r"([A-Z]\w+)")
TOPN = re.compile(r"\b(?:top|first|worst)\s+(\d{1,3})\b|\b(\d{1,3})\s+(?:worst|top|latest|most)\b", re.I)


class Plan(BaseModel):
    intent: Intent
    order_id: str | None = None
    state: str | None = None
    limit: int | None = Field(default=None, ge=1, le=1000)
    not_yet_due_only: bool = False
    note: str = ""


def find_state(query: str) -> tuple[str | None, str | None]:
    """(state code, place we could not recognise). At most one of them is set."""
    q = "".join(c for c in unicodedata.normalize("NFKD", query) if not unicodedata.combining(c))
    if m := STATE_NAME.search(q):
        return STATE_NAMES[m.group(2).lower()], None
    for m in STATE_CODE.finditer(q):
        prep, code = m.group(1).lower(), m.group(2)
        # lowercase "to go" / "for to" are English, not Goias / Tocantins
        english = code.islower() and prep != "in" and code in ("to", "go", "am")
        if code.upper() in STATES_ORDER and not english:
            return code.upper(), None
    if not q.isupper() and (m := UNKNOWN_PLACE.search(q)):
        return None, m.group(2)
    return None, None


ACT = re.compile(r"\b(expedite|rush|fast[- ]?track|escalate|upgrade shipping|speed (?:things )?up)\b", re.I)
NEGATED = re.compile(r"\b(?:don['\u2019]?t|do not|never|not|cancel|stop|avoid|no need to)(?:\s+\w+){0,3}?\s+(?:"
                     + ACT.pattern + ")", re.I)
BULK = re.compile(r"\b(all|every|each|everything|entire)\s+(?:[\w\'-]+\s+){0,2}(orders?|shipments?)\b|\ball of them\b", re.I)


def order_ids(query: str) -> list[str]:
    return list(dict.fromkeys(x.lower() for x in HEX.findall(query)))


def expedite_block(query: str) -> Plan | None:
    """Reasons not to even propose a write. Applied to every planner's output, LLM included."""
    if NEGATED.search(query):
        return Plan(intent="refuse", note="that reads as a request NOT to expedite, so nothing was changed")
    if BULK.search(query):
        return Plan(intent="refuse", note="bulk actions are not allowed; name one order at a time")
    if len(order_ids(query)) > 1:
        return Plan(intent="clarify", note="you named several orders; please request one order at a time")
    return None


class RulePlanner:
    EXPLAIN = re.compile(r"\b(why|explain|reason|what happened|details?|look up|tell me about|status of)\b", re.I)
    RISK = re.compile(r"\b(late|delay(ed)?|at[- ]risk|behind schedule|overdue|slipping|risky)\b", re.I)
    NOT_DUE = re.compile(r"\b(at[- ]risk|risky|might|may|could|likely|about to|going to be|will be)\b", re.I)
    DIMS = re.compile(r"\b(dimension|weight|measure(ment)?s?|size|missing (product )?(data|info))", re.I)
    KPI = re.compile(r"\b(kpi|summary|overview|late rate|how are we doing|how is the business|how\'s the business|overall|performance|health)\b", re.I)

    def plan(self, query: str) -> Plan:
        q = query.strip()
        ids = order_ids(q)
        top = TOPN.search(q)
        limit = int(top.group(1) or top.group(2)) if top else None
        if ACT.search(q):
            negated = NEGATED.search(q)
            if not (negated and len(ids) == 1 and self.EXPLAIN.search(q)):
                if blocked := expedite_block(q):
                    return blocked
                if not ids:
                    return Plan(intent="clarify", note="which order id should be expedited?")
                return Plan(intent="expedite_order", order_id=ids[0], note=q[:120])
        if len(ids) > 1:
            return Plan(intent="clarify", note="you named several orders; please ask about one at a time")
        if ids:
            return Plan(intent="explain_order", order_id=ids[0])
        if limit == 0:
            return Plan(intent="clarify", note="how many should I list? Please give a number from 1 up")
        if self.KPI.search(q):
            return Plan(intent="kpis")
        if self.DIMS.search(q):
            return Plan(intent="missing_dimensions", limit=limit)
        if self.RISK.search(q):
            state, unknown = find_state(q)
            if unknown:
                return Plan(intent="clarify", note=f"I don't recognise '{unknown}' as a Brazilian state, and "
                                                   "I can only filter by state (for example SP or Sao Paulo)")
            return Plan(intent="at_risk_orders", state=state, limit=limit,
                        not_yet_due_only=bool(self.NOT_DUE.search(q)))
        return Plan(intent="refuse", note="out of scope: I can report KPIs, at-risk orders, explain "
                                          "an order, list missing product dimensions, or request an expedite.")


SYSTEM = ("You route warehouse-operations requests. Reply with ONLY a JSON object with keys: "
          "intent (one of kpis, at_risk_orders, explain_order, missing_dimensions, expedite_order, "
          "clarify, refuse), order_id (32 hex chars or null), state (2 capital letters or null), "
          "limit (integer or null), not_yet_due_only (true if asking which orders might become late, "
          "false if asking which are late), note (short string). Never invent an order_id. Refuse bulk "
          "actions and anything outside warehouse operations.")


class LLMPlanner:
    def __init__(self, base_url: str = "http://localhost:11434/v1", model: str = "llama3.2:3b",
                 client: httpx.Client | None = None, timeout: float = 30.0):
        self.url, self.model = base_url.rstrip("/") + "/chat/completions", model
        self.client = client or httpx.Client(timeout=timeout)

    def plan(self, query: str) -> Plan:
        try:
            r = self.client.post(self.url, json={
                "model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": query}]})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            plan = Plan.model_validate(json.loads(text))
        except (httpx.HTTPError, LookupError, TypeError, ValueError):   # any shape we did not expect
            return Plan(intent="refuse", note="planner output was unusable; nothing was run")
        # the model may not invent ids: an order_id must literally appear in the user's message
        if plan.order_id and plan.order_id.lower() not in query.lower():
            return Plan(intent="refuse", note="planner returned an order id that was not in your message")
        if plan.intent == "expedite_order" and (blocked := expedite_block(query)):
            return blocked
        if plan.state:      # models often answer with the name instead of the code
            plan.state = find_state(f"in {plan.state}")[0] or plan.state
        return plan
