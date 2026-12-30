"""The only operations the agent can perform. Every argument is validated here, not trusted.

Read tools return plain dicts. `expedite_order` is the one write; it is never called by the
planner directly, only by the graph's execute node after a human approval."""
from __future__ import annotations

import re

import pandas as pd

from .delay import STATES_ORDER
from .dims import TARGETS, product_frame
from .mart import OPEN_STATUSES
from .state import AppContext

ORDER_ID = re.compile(r"^[0-9a-f]{32}$")
MAX_LIMIT = 25
STALLED_DAYS = 60   # an open order this far past its promise is a lost/abandoned case, not "at risk"


class ToolError(ValueError):
    pass


def _limit(n) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        raise ToolError("limit must be an integer") from None
    return max(1, min(n, MAX_LIMIT))


def _order_id(x) -> str:
    x = str(x).strip().lower()
    if not ORDER_ID.match(x):
        raise ToolError("order_id must be a 32-character hex id")
    return x


def kpis(ctx: AppContext) -> dict:
    r = ctx.con.execute("""select count(*), avg(cast(is_late as int)), avg(delay_days)
        from mart_orders where order_status='delivered'""").fetchone()
    o = ctx.open_orders()
    return {"delivered_orders": r[0], "late_rate": round(r[1], 4), "avg_delay_days": round(r[2], 2),
            "open_orders": int(len(o)), "open_overdue": int((o["days_overdue"] > 0).sum()),
            "open_stalled": int((o["days_overdue"] > STALLED_DAYS).sum()),
            "risk_source": ctx.delay_model.source}


def order_queue(ctx: AppContext, state: str | None = None) -> dict[str, list[dict]]:
    """Every open order in one of three groups: late (most overdue first), risk (not due yet, highest
    risk first) and stalled. An order past its promised date is late, not "at risk": no risk score."""
    o = ctx.open_orders()
    if state is not None:
        state = str(state).strip().upper()
        if state not in STATES_ORDER:
            raise ToolError("state must be the two-letter code of a Brazilian state")
        o = o[o["customer_state"] == state]
    groups: dict[str, list[dict]] = {"late": [], "risk": [], "stalled": []}
    for r in o.itertuples():
        late = r.days_overdue > 0
        groups["stalled" if r.days_overdue > STALLED_DAYS else "late" if late else "risk"].append(
            {"order_id": r.order_id, "status": r.order_status, "customer_state": r.customer_state,
             "days_overdue": int(r.days_overdue), "already_late": bool(late),
             "risk": None if late else round(float(r.risk), 3)})
    for name, rows in groups.items():
        rows.sort(key=lambda r, k="risk" if name == "risk" else "days_overdue": (-r[k], r["order_id"]))
    return groups


def at_risk_orders(ctx: AppContext, limit=10, state: str | None = None, not_yet_due_only: bool = False) -> dict:
    """Late orders, most overdue first; or only those not yet due, highest risk first. Never a mix: a list of
    late orders must hold only late orders. The other group and stalled orders are counted, not listed."""
    limit = _limit(limit)
    q = order_queue(ctx, state)
    rows = q["risk" if not_yet_due_only else "late"][:limit]
    return {"count": len(rows), "state": state and str(state).strip().upper(), "late_total": len(q["late"]),
            "not_yet_due_total": len(q["risk"]), "orders": rows, "stalled_not_shown": len(q["stalled"]),
            "risk_source": ctx.delay_model.source}


def explain_order(ctx: AppContext, order_id) -> dict:
    oid = _order_id(order_id)
    df = ctx.con.execute("select * from mart_orders where order_id = ?", [oid]).df()
    if df.empty:
        raise ToolError("no such order")
    r = df.iloc[0]
    overdue = int(ctx.days_overdue(df).iloc[0])
    pending = r["order_status"] in (*OPEN_STATUSES, "created")
    late_now = pending and overdue > 0
    # a prediction only makes sense while the outcome is still open
    risk = round(float(ctx.delay_model.risk(df)[0]), 3) if pending and not late_now else None
    reasons = [f"already {overdue} day(s) past the promised date"] if late_now else []
    if not bool(r["same_state"]):
        reasons.append(f"cross-state shipment ({r['seller_state']} -> {r['customer_state']})")
    if pd.notna(r["weight_g_known"]) and r["weight_g_known"] > 3000:
        reasons.append(f"heavy ({r['weight_g_known'] / 1000:.1f} kg known weight)")
    if pd.notna(r["n_items_missing_dims"]) and r["n_items_missing_dims"] > 0:
        reasons.append(f"{int(r['n_items_missing_dims'])} item(s) with missing dimensions: freight cost and carrier choice are guesses")
    if pd.notna(r["promised_days"]) and r["promised_days"] < 10:
        reasons.append(f"tight promise ({int(r['promised_days'])} days)")
    out = {"order_id": oid, "status": r["order_status"], "days_overdue": overdue if pending else None,
           "purchased_on": f"{r['purchased_at']:%Y-%m-%d}", "promised_on": f"{r['estimated_at']:%Y-%m-%d}",
           "items": int(r["n_items"]), "seller_state": r["seller_state"],
           "customer_state": r["customer_state"], "promised_days": int(r["promised_days"]) if pd.notna(r["promised_days"]) else None,
           "already_late": late_now, "risk": risk, "risk_source": ctx.delay_model.source, "reasons": reasons}
    if pd.notna(r["delay_days"]):
        out["delay_days"] = int(r["delay_days"])
    return out


def missing_dimensions(ctx: AppContext, limit=10) -> dict:
    limit = _limit(limit)
    prod = product_frame(ctx.con)
    miss = prod[prod[TARGETS].isna().any(axis=1)]
    pred = ctx.imputer.predict(miss)
    rows = []
    for (_, p), (_, q) in zip(miss.iterrows(), pred.iterrows(), strict=True):
        rows.append({"product_id": p["product_id"], "category": p["product_category_name"],
                     "weight_g_est": round(q["product_weight_g_est"]),
                     "weight_g_range": [round(q["product_weight_g_lo"]), round(q["product_weight_g_hi"])],
                     "action": "use estimate" if q["usable"] else "measure physically"})
    rows.sort(key=lambda r: r["action"], reverse=True)   # 'measure physically' first
    return {"missing_products": len(miss), "shown": rows[:limit]}


def check_open(ctx: AppContext, order_id) -> str:
    """Raise unless this order exists and is open. Returns the clean id."""
    oid = _order_id(order_id)
    st = ctx.con.execute("select order_status from mart_orders where order_id = ?", [oid]).fetchone()
    if st is None:
        raise ToolError("no such order")
    if st[0] not in OPEN_STATUSES:
        raise ToolError(f"order is {st[0]}; only open orders can be expedited")
    return oid


def check_expeditable(ctx: AppContext, order_id) -> str:
    """check_open, and not already expedited in the terminal chat."""
    oid = check_open(ctx, order_id)
    prev = ctx.con.execute("select approved_by, created_at from actions where order_id = ? and action = 'expedite' "
                           "order by created_at limit 1", [oid]).fetchone()
    if prev:
        raise ToolError(f"order was already expedited (approved by {prev[0]} on {prev[1]:%Y-%m-%d %H:%M})")
    return oid


def expedite_order(ctx: AppContext, order_id, reason: str, approved_by: str) -> dict:
    """The only write. Requires a named approver; refuses orders that are not open or already expedited."""
    if not approved_by:
        raise ToolError("approval required")
    oid = check_expeditable(ctx, order_id)
    ctx.con.execute("insert into actions(order_id, action, reason, approved_by) values (?,?,?,?)",
                    [oid, "expedite", reason[:200], approved_by])
    return {"order_id": oid, "action": "expedite", "recorded": True}


READ_TOOLS = {"kpis": kpis, "at_risk_orders": at_risk_orders, "explain_order": explain_order,
              "missing_dimensions": missing_dimensions}


def run_read(ctx: AppContext, plan: dict) -> dict:
    """Run the read tool a plan asks for. Shared by the agent and the web app, so their answers agree."""
    intent, limit = plan["intent"], plan.get("limit") or 10
    try:
        if intent == "kpis":
            return kpis(ctx)
        if intent == "at_risk_orders":
            return at_risk_orders(ctx, limit, plan.get("state"), plan.get("not_yet_due_only", False))
        if intent == "explain_order":
            return explain_order(ctx, plan.get("order_id"))
        return missing_dimensions(ctx, limit)
    except ToolError as e:
        return {"error": str(e)}
