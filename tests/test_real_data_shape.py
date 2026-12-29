"""Properties of the real Olist files that the synthetic fixture does not have."""
import shutil

import pandas as pd
import pytest

from warehouse_copilot import tools
from warehouse_copilot.delay import STATES_ORDER, make_features
from warehouse_copilot.dims import TARGETS, DimImputer, product_frame
from warehouse_copilot.mart import build_mart
from warehouse_copilot.state import AppContext


@pytest.fixture()
def raw_copy(raw, tmp_path):
    return shutil.copytree(raw, tmp_path / "raw")


def test_integer_dimensions_with_blanks_can_be_fitted(raw_copy):
    f = raw_copy / "olist_products_dataset.csv"
    df = pd.read_csv(f)
    df[TARGETS] = df[TARGETS].round().astype("Int64")      # written as 1500, not 1500.0
    df.to_csv(f, index=False)
    prod = product_frame(build_mart(raw_copy))
    assert prod[TARGETS].isna().any().all()
    assert DimImputer.fit(prod).predict(prod).notna().all().all()


def test_as_of_is_the_last_event_and_can_be_overridden(raw):
    o = pd.read_csv(raw / "olist_orders_dataset.csv",
                    parse_dates=["order_purchase_timestamp", "order_delivered_customer_date"])
    last = max(o["order_purchase_timestamp"].max(), o["order_delivered_customer_date"].max())
    got = build_mart(raw).execute("select as_of from meta").fetchone()[0]
    assert abs(pd.Timestamp(got) - last) < pd.Timedelta(seconds=1)
    got = build_mart(raw, as_of="2018-08-01").execute("select as_of from meta").fetchone()[0]
    assert pd.Timestamp(got) == pd.Timestamp("2018-08-01")


def test_every_state_has_its_own_code(ctx):
    assert len(STATES_ORDER) == len(set(STATES_ORDER)) == 27
    row = ctx.con.execute("select * from mart_orders limit 1").df()
    codes = [make_features(row.assign(customer_state=s))["customer_code"].iloc[0] for s in STATES_ORDER]
    assert len(set(codes)) == 27 and not pd.isna(codes).any()


def test_invoiced_and_approved_orders_are_open(raw_copy):
    f = raw_copy / "olist_orders_dataset.csv"
    df = pd.read_csv(f)
    ids = df.index[df["order_status"] == "shipped"][:2]
    df.loc[ids, "order_status"] = ["invoiced", "approved"]
    df.to_csv(f, index=False)
    ctx = AppContext.build(raw_copy)
    for oid in df.loc[ids, "order_id"]:
        assert oid in set(ctx.open_orders()["order_id"])
        assert tools.expedite_order(ctx, oid, "", approved_by="human")["recorded"]
