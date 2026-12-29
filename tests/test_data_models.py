import pandas as pd
import pytest

from warehouse_copilot import delay, dims
from warehouse_copilot.delay import DelayModel, make_features
from warehouse_copilot.mart import DataError, build_mart


def test_mart_one_row_per_order_and_status_mix(ctx):
    n, d = ctx.con.execute("select count(*), count(distinct order_id) from mart_orders").fetchone()
    assert n == d == 4000
    statuses = {r[0] for r in ctx.con.execute("select distinct order_status from mart_orders").fetchall()}
    assert {"delivered", "shipped"} <= statuses


def test_missing_file_and_column_fail_loudly(raw, tmp_path):
    with pytest.raises(DataError):
        build_mart(tmp_path)
    import shutil
    shutil.copytree(raw, tmp_path / "bad")
    p = tmp_path / "bad" / "olist_sellers_dataset.csv"
    df = pd.read_csv(p).drop(columns=["seller_state"])
    df.to_csv(p, index=False)
    with pytest.raises(DataError):
        build_mart(tmp_path / "bad")


def test_imputer_intervals_are_roughly_calibrated(ctx):
    rep = ctx.reports["imputation"]
    for t, r in rep["targets"].items():
        assert 0.6 <= r["coverage_80"] <= 0.95, (t, r)
        assert r["mae"] <= r["mae_category_median"] * 1.001   # never worse than the baseline it chose


def test_imputer_refuses_tiny_data():
    df = pd.DataFrame({"product_category_name": ["a"] * 10, **{t: [1.0] * 10 for t in dims.TARGETS},
                       "price": 1.0, "product_name_lenght": 1, "product_description_lenght": 1,
                       "product_photos_qty": 1})
    with pytest.raises(ValueError):
        dims.DimImputer.fit(df)


def test_delay_features_do_not_leak_the_outcome():
    cols = set(make_features(pd.DataFrame({
        "price": [1.0], "freight": [1.0], "weight_g_known": [1.0], "n_items": [1], "same_state": [True],
        "promised_days": [10], "purchased_at": [pd.Timestamp("2018-01-01")], "seller_state": ["SP"],
        "customer_state": ["RJ"]})).columns)
    assert not ({"delay_days", "is_late", "delivered_at"} & cols)


def test_delay_split_is_temporal_and_fallback_is_used_when_model_loses(ctx):
    rep = ctx.reports["delay"]
    d = ctx.con.execute("select min(purchased_at) from mart_orders").fetchone()[0]
    assert pd.Timestamp(rep["holdout_starts"]) > pd.Timestamp(d)
    auc = {"lightgbm": rep["auc_model"], "state_pair_baseline": rep["auc_state_pair_baseline"],
           "promised_days_baseline": rep["auc_promised_days_baseline"]}
    assert auc[rep["deployed_source"]] == max(auc.values())
    assert ctx.delay_model.source == rep["deployed_source"]


def test_baseline_fallback_returns_pair_rates():
    m = DelayModel(model=None, pair_rate={("SP", "RJ"): 0.3}, prior=0.1, use_model=False)
    df = pd.DataFrame({"seller_state": ["SP", "SP"], "customer_state": ["RJ", "BA"]})
    assert list(m.risk(df)) == [0.3, 0.1]
    assert delay.STATES_ORDER[0] == "SP"


def test_promised_days_fallback_returns_late_rate_of_the_bin():
    hist = pd.DataFrame({"promised_days": [5] * 10 + [30] * 10, "is_late": [True] * 8 + [False] * 12})
    m = DelayModel(model=None, pair_rate={}, prior=0.4, use_model=False, promise_rate=delay.fit_promise(hist))
    assert m.source == "promised_days_baseline"
    assert list(m.risk(pd.DataFrame({"promised_days": [4, 40]}))) == [0.8, 0.0]
