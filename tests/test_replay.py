import pandas as pd
import pytest

from warehouse_copilot import tools
from warehouse_copilot.agent import build_agent
from warehouse_copilot.cli import main
from warehouse_copilot.state import AppContext

DAY = pd.Timestamp("2018-03-01")


@pytest.fixture(scope="module")
def replay(raw):
    return AppContext.build(raw, as_of="2018-03-01")


@pytest.fixture(scope="module")
def truth(raw):
    d = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date"]
    return pd.read_csv(raw / "olist_orders_dataset.csv", parse_dates=d).set_index("order_id")


def test_replay_hides_everything_after_the_date(replay, truth):
    m = replay.con.execute("select * from mart_orders").df().set_index("order_id")
    assert set(m.index) == set(truth.index[truth["order_purchase_timestamp"] <= DAY])
    assert m["delivered_at"].max() <= DAY
    future = replay.con.execute("select count(*) from raw_items where order_id not in "
                                "(select order_id from raw_orders)").fetchone()[0]
    assert future == 0


def test_replay_status_follows_the_timestamps(replay, truth):
    m = replay.con.execute("select order_id, order_status from mart_orders").df().set_index("order_id")["order_status"]
    t = truth.loc[m.index]
    t = t[t["order_status"] != "canceled"]
    done = t["order_delivered_customer_date"] <= DAY
    ship = ~done & (t["order_delivered_carrier_date"] <= DAY)
    proc = ~done & ~ship & (t["order_approved_at"] <= DAY)
    assert ship.any() and proc.any()
    assert (m[t.index[done]] == "delivered").all()
    assert (m[t.index[ship]] == "shipped").all()
    assert (m[t.index[proc]] == "processing").all()
    assert (m[t.index[~done & ~ship & ~proc]] == "created").all()


def test_stalled_orders_are_counted_but_not_listed(raw):
    ctx = AppContext.build(raw)
    n = len(ctx.open_orders())
    oid = ctx.open_orders()["order_id"].iloc[0]
    ctx.con.execute("update mart_orders set estimated_at = timestamp '2018-01-01' where order_id = ?", [oid])
    r = tools.at_risk_orders(ctx, 25)
    assert r["stalled_not_shown"] == 1 and oid not in {o["order_id"] for o in r["orders"]}
    k = tools.kpis(ctx)
    assert (k["open_orders"], k["open_stalled"]) == (n, 1)


@pytest.mark.parametrize("q", ["overview", "late orders", "products missing weight"])
def test_answers_can_be_printed_to_a_windows_pipe(ctx, cfg, q):
    build_agent(ctx).invoke({"query": q}, cfg)["response"].encode("cp1252")


def test_reports_are_reproducible(raw, ctx):
    assert AppContext.build(raw).reports == ctx.reports


def test_too_early_replay_is_a_clear_error(raw, capsys):
    assert main(["report", "--raw", str(raw), "--as-of", "2016-01-01"]) == 1
    assert "cannot use this data" in capsys.readouterr().err
