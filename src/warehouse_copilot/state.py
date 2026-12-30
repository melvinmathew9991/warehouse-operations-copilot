"""Shared application context: connection + fitted models, built once per session."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import delay, dims
from .mart import FILES, OPEN_STATUSES, build_mart


@dataclass
class AppContext:
    db: object
    imputer: dims.DimImputer
    delay_model: delay.DelayModel
    reports: dict

    @property
    def con(self):
        """A fresh cursor each time. One DuckDB connection refuses overlapping calls, and the web app and
        the MCP server both answer several requests at once."""
        return self.db.cursor()

    def close(self) -> None:
        self.db.close()

    @classmethod
    def build(cls, raw_dir: Path, db_path: str = ":memory:", as_of: str | None = None) -> AppContext:
        con = build_mart(raw_dir, db_path, as_of)
        prod = dims.product_frame(con)
        imputer = dims.DimImputer.fit(prod)
        # learn only from orders whose promised date has passed: among newer ones, only the fast
        # deliveries have an outcome yet, which would make lateness look rarer than it is
        mart = con.execute("select * from mart_orders where cast(estimated_at as date) < (select cast(as_of as date) from meta) "
                           "order by purchased_at, order_id").df()
        dm, drep = delay.fit_and_evaluate(mart)
        return cls(con, imputer, dm, {"imputation": dims.evaluate(prod), "delay": drep})

    def version(self, raw_dir: Path) -> dict:
        """What is running, for the log: the same data and date always give the same model."""
        h = hashlib.sha256()
        for f in sorted(FILES.values()):
            h.update((Path(raw_dir) / f).read_bytes())
        d = self.reports["delay"]
        return {"data": h.hexdigest()[:12], "as_of": f"{self.con.execute('select as_of from meta').fetchone()[0]:%Y-%m-%d}",
                "trained_on_orders": d["n_train"] + d["n_holdout"], "risk_source": self.delay_model.source,
                "holdout_auc": round(d["auc_model"], 3)}

    def open_orders(self) -> pd.DataFrame:
        df = self.con.execute(
            "select * from mart_orders where list_contains(?, order_status)", [list(OPEN_STATUSES)]).df()
        df["risk"] = self.delay_model.risk(df) if len(df) else pd.Series(dtype=float)
        df["days_overdue"] = self.days_overdue(df)
        return df

    def days_overdue(self, df: pd.DataFrame) -> pd.Series:
        """Calendar days past the promised date (negative: not due yet)."""
        today = pd.Timestamp(self.con.execute("select as_of from meta").fetchone()[0]).normalize()
        return (today - pd.to_datetime(df["estimated_at"]).dt.normalize()).dt.days
