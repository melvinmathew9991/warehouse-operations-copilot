"""One JSON line per request and per assistant question, joined by a trace ID. Never the question, a note, a
user name or an order ID: enough to see speed, failures and misunderstandings, not who asked what."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

log = logging.getLogger("warehouse_copilot.web")
# remarks can quote the user, so only their kind is logged
KINDS = {"I read '": "guessed_place", "recognise": "unknown_place", "one state at a time": "second_state",
         "leave out a state": "excluded_state", "filter this by state": "state", "by date": "date",
         "number of days": "days", "at most": "limit", "language model": "llm_failed"}


def setup(target: str | None) -> None:
    """`-` for standard output, else a file kept to about 20 MB."""
    if not target:
        return
    if target == "-":
        h: logging.Handler = logging.StreamHandler(sys.stdout)
    else:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        h = RotatingFileHandler(target, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(message)s"))
    log.handlers = [h]
    log.setLevel(logging.INFO)
    log.propagate = False


def event(name: str, **fields) -> None:
    log.info(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": name, **fields}))


def kinds(remarks: list[str]) -> list[str]:
    return [next((k for words, k in KINDS.items() if words in r), "other") for r in remarks]
