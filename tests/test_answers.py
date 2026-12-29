"""Are the numbers in the replies right? Each is recomputed from the raw CSVs with pandas, sharing no code
with the app. Also runs on the real Olist files when they are in data/raw."""
import re
from pathlib import Path

import pandas as pd
import pytest

from warehouse_copilot.agent import build_agent
from warehouse_copilot.state import AppContext

REAL = Path(__file__).parents[1] / "data" / "raw"
OPEN = ["approved", "invoiced", "processing", "shipped"]


@pytest.fixture(scope="module", params=["synthetic", "real"])
def world(request, raw):
    folder = raw
    if request.param == "real":
        if not (REAL / "olist_orders_dataset.csv").exists():
            pytest.skip("real Olist files not present")
        folder = REAL
    dates = {"buy": "order_purchase_timestamp", "got": "order_delivered_customer_date", "due": "order_estimated_delivery_date"}
    o = pd.read_csv(folder / "olist_orders_dataset.csv", parse_dates=list(dates.values()))
    o = o.rename(columns={v: k for k, v in dates.items()})
    today = max(o["buy"].max(), o["got"].max()).normalize()
    o = o[o["order_id"].isin(pd.read_csv(folder / "olist_order_items_dataset.csv")["order_id"])]
    o = o.merge(pd.read_csv(folder / "olist_customers_dataset.csv")[["customer_id", "customer_state"]])
    o["delay"] = (o["got"].dt.normalize() - o["due"].dt.normalize()).dt.days
    o["over"] = (today - o["due"].dt.normalize()).dt.days
    agent = build_agent(AppContext.build(folder))

    def ask(q):
        return agent.invoke({"query": q}, {"configurable": {"thread_id": q}})["response"]
    return o, ask, folder


def test_overall_numbers(world):
    o, ask, _ = world
    done, pending = o[o["order_status"] == "delivered"], o[o["order_status"].isin(OPEN)]
    late = (done["delay"].dropna() > 0).mean()
    text = ask("overview")
    n = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
    assert n[0] == len(done) and n[3:6] == [len(pending), (pending["over"] > 0).sum(), (pending["over"] > 60).sum()]
    assert n[1] == pytest.approx(late * 100, abs=0.051) and n[2] == pytest.approx(done["delay"].mean(), abs=0.0051)


@pytest.mark.parametrize("q,state", [("top 5 late orders", None), ("top 5 late orders in SP", "SP")])
def test_late_order_list(world, q, state):
    o, ask, _ = world
    p = o[o["order_status"].isin(OPEN)]
    p = p if state is None else p[p["customer_state"] == state]
    late = p[(p["over"] > 0) & (p["over"] <= 60)].set_index("order_id")["over"]
    text = ask(q)
    shown = re.findall(r"([0-9a-f]{32}) \w\w LATE by (\d+) d", text)
    assert [int(d) for _, d in shown] == sorted(late, reverse=True)[:5]
    assert all(late[i] == int(d) for i, d in shown) and f"({len(late)} late" in text


def test_single_order_facts(world):
    o, ask, _ = world
    late = o[o["order_status"].isin(OPEN) & (o["over"] > 0)]
    for r in late.head(5).itertuples():
        assert f"already {r.over} day(s) past" in ask(f"explain {r.order_id}")
    for r in o[(o["order_status"] == "delivered") & (o["delay"] > 0)].head(5).itertuples():
        assert f"arrived {int(r.delay)} d late" in ask(f"explain {r.order_id}")


def test_missing_size_count(world):
    _, ask, folder = world
    p = pd.read_csv(folder / "olist_products_dataset.csv")
    cols = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    assert ask("missing dimensions").startswith(f"{p[cols].isna().any(axis=1).sum()} products")
