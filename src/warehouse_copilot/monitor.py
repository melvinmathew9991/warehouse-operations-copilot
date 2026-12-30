"""Is the deployed risk model still fit for use? Compares recent orders with the data the model learned from.

Everything a check on date T uses was knowable on T: later orders and deliveries are hidden first. Whether an order
missed its promise is known the day after the promise, delivered or not, so there is no wait for slow deliveries.
An alert asks a person to look. Nothing is retrained or switched automatically."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .delay import FEATS, DelayModel, make_features

DROPPED = ("canceled", "unavailable")
WINDOW, PROMISE_WINDOW = 28, 14        # days: long enough for stable shares, short enough to notice a bad fortnight
MIN_ORDERS, MIN_LATE = 100, 10
# the month always differs from the training mix, so its drift says nothing
WATCHED = [f for f in FEATS if f != "month"]
STATE_FEATS = ("same_state", "seller_code", "customer_code")


def known_on(mart: pd.DataFrame, day) -> pd.DataFrame:
    """The orders as they looked at the start of `day`. `missed`: promised before that day and not there in time."""
    day = pd.Timestamp(day).normalize()
    m = mart[(mart["purchased_at"] < day) & ~mart["order_status"].isin(DROPPED)].copy()
    m["delivered_at"] = m["delivered_at"].where(m["delivered_at"] < day)
    promised = m["estimated_at"].dt.normalize()
    m["due"] = promised < day
    m["missed"] = m["due"] & ~(m["delivered_at"].dt.normalize() <= promised)
    return m


def psi(ref: np.ndarray, new: np.ndarray, discrete: bool = False) -> float:
    """Population stability index: 0 is identical. Missing values form their own group."""
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    if discrete:
        keys = np.unique(ref[~np.isnan(ref)])
        def share(x):
            return np.array([(x == k).mean() for k in keys] + [(~np.isin(x, keys)).mean()])
    else:
        edges = np.unique(np.nanquantile(ref, np.linspace(0.1, 0.9, 9)))
        def share(x):
            ok = x[~np.isnan(x)]
            return np.append(np.bincount(np.searchsorted(edges, ok, side="right"), minlength=len(edges) + 1),
                             np.isnan(x).sum()) / len(x)
    a, b = np.clip(share(ref), 1e-4, None), np.clip(share(new), 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())


def _pace(m: pd.DataFrame, day: pd.Timestamp, span: int) -> float | None:
    """Share delivered within 14 days of purchase, for orders bought in the `span` days ending 14 days before `day`."""
    end = day - pd.Timedelta(days=14)
    m = m[m["purchased_at"].between(end - pd.Timedelta(days=span), end, inclusive="left")]
    return float((m["delivered_at"] - m["purchased_at"] <= pd.Timedelta(days=14)).mean()) if len(m) >= MIN_ORDERS else None


def signals(mart: pd.DataFrame, model: DelayModel, trained_on, day) -> dict:
    """The monitoring numbers for one day, for a model trained on what was known on `trained_on`."""
    day, trained_on = pd.Timestamp(day).normalize(), pd.Timestamp(trained_on).normalize()
    ref, now = known_on(mart, trained_on), known_on(mart, day)
    ref_due = ref[ref["due"]]
    recent = now[now["purchased_at"] >= day - pd.Timedelta(days=WINDOW)]
    out: dict = {"day": f"{day:%Y-%m-%d}", "recent_orders": len(recent)}
    if len(recent) >= MIN_ORDERS:
        a, b = make_features(ref_due), make_features(recent)
        drift = {f: psi(a[f], b[f], f in STATE_FEATS) for f in WATCHED}
        out["most_drifted"] = max(drift, key=drift.get)
        out["input_drift"] = round(drift[out["most_drifted"]], 3)
        out["score_drift"] = round(psi(model.risk(ref_due), model.risk(recent)), 3)
    # early signs: a surge of orders, and deliveries slowing down before promises start to be missed
    base = now[now["purchased_at"].between(day - pd.Timedelta(days=70), day - pd.Timedelta(days=14), inclusive="left")]
    if len(base) >= MIN_ORDERS:
        out["order_surge"] = round(float((now["purchased_at"] >= day - pd.Timedelta(days=14)).sum() * 4 / len(base)), 2)
    before, pace = _pace(ref, trained_on, 365), _pace(now, day, 14)
    if before is not None and pace is not None:                # 0.0 is the worst news, not missing news
        out["slow_deliveries"] = round((1 - pace) / max(1 - before, 0.01), 2)
    promised = now["estimated_at"].dt.normalize()
    last = now[now["due"] & (promised >= day - pd.Timedelta(days=PROMISE_WINDOW))]
    if len(last) >= MIN_ORDERS:
        out["missed_promises"] = round(float(last["missed"].mean()), 4)
        out["missed_ratio"] = round(float(last["missed"].mean() / ref_due["missed"].mean()), 2)
    judged = now[now["due"] & (promised >= day - pd.Timedelta(days=WINDOW))]
    if judged["missed"].sum() >= MIN_LATE:
        risk, late = model.risk(judged), judged["missed"].to_numpy()
        top = np.argsort(-risk, kind="stable")[:max(1, len(risk) // 10)]
        out |= {"judged": len(judged), "auc": round(float(roc_auc_score(late, risk)), 3),
                "late_in_top_tenth": round(float(late[top].mean()), 3),
                "predicted_rate": round(float(risk.mean()), 4), "actual_rate": round(float(late.mean()), 4)}
    return out


def later_missed(mart: pd.DataFrame, day, judged_on) -> float:
    """Hindsight, for testing the alerts only: of the orders open and not yet due on `day`, the share that later
    missed their promise, as known on `judged_on`."""
    then, end = known_on(mart, day), known_on(mart, judged_on)
    ids = then.loc[~then["due"] & then["delivered_at"].isna()].index
    end = end.loc[end.index.isin(ids) & end["due"]]
    return round(float(end["missed"].mean()), 4)


# Set on 2017 only (model trained to 1 July 2017, 20 ordinary weeks to 18 November) and committed before 2018 was
# looked at: about 10% above the highest ordinary week. Change them only with a new test on data not used to set them.
LIMITS = {
    "order_surge": (1.3, "Orders are arriving much faster than in the last two months"),
    "slow_deliveries": (1.05, "Fewer orders than usual arrive within 14 days"),
    "missed_ratio": (1.2, "More promised dates are being missed than in the training data"),
    "input_drift": (0.67, "New orders look different from the training data"),
    "score_drift": (2.6, "Risk scores are distributed differently from the training data"),
}
# scoring rules for the alerts, fixed at the same time
BAD_SHARE = 0.233            # twice the 2017 median share of open orders that later missed their promise
LEAD_WEEKS = 2               # an alert counts for a bad week if raised that week or up to two weeks before


def alerts(row: dict) -> list[str]:
    return [name for name, (limit, _) in LIMITS.items() if row.get(name, 0) > limit]


def model_warnings(row: dict) -> list[str]:
    """Faults of the model itself, as opposed to a change in the orders."""
    if "auc" not in row:
        return []
    out = []
    if row["auc"] < 0.55:
        out.append(f"The ranking is close to guessing (AUC {row['auc']:.2f}; 0.50 is guessing)")
    if not 0.5 <= row["predicted_rate"] / row["actual_rate"] <= 2:
        out.append(f"The percentages are off: {row['predicted_rate']:.1%} predicted late, {row['actual_rate']:.1%} actually late")
    return out


def score_alerts(rows: list[dict]) -> dict:
    """How the alerts would have done, using hindsight. Rows are weekly and carry `later_missed`."""
    bad = [r["later_missed"] >= BAD_SHARE for r in rows]
    def result(fired):
        caught = sum(any(fired[max(0, i - LEAD_WEEKS):i + 1]) for i, b in enumerate(bad) if b)
        false = sum(f and not any(bad[i:i + LEAD_WEEKS + 1]) for i, f in enumerate(fired))
        return {"bad_weeks_caught": f"{caught}/{sum(bad)}", "false_alert_weeks": f"{false}/{len(rows)}", "weeks_alerting": sum(fired)}
    return {"any": result([bool(alerts(r)) for r in rows])} | \
           {name: result([name in alerts(r) for r in rows]) for name in LIMITS}


def report(rows: list[dict]) -> str:
    """The latest check in words, with one line per week above it when there are several."""
    cols = [*LIMITS, "auc"]
    lines = []
    if len(rows) > 1:
        lines.append(f"{'week to':<12}" + "".join(f"{c:>17}" for c in cols) + "  alerts")
        lines += [f"{r['day']:<12}" + "".join(f"{r.get(c, '-'):>17}" for c in cols) + "  " + (", ".join(alerts(r)) or "-") for r in rows]
        lines.append("")
    r = rows[-1]
    lines.append(f"{r['day']}: {r['recent_orders']} orders in the last {WINDOW} days")
    lines += [f"  ALERT  {LIMITS[a][1]} ({a} {r[a]}, limit {LIMITS[a][0]})" for a in alerts(r)] or ["  No alerts: orders look like the training data"]
    if "input_drift" not in r:
        lines.append("  Too few recent orders to judge drift")
    lines += [f"  MODEL  {w}" for w in model_warnings(r)]
    return "\n".join(lines)
