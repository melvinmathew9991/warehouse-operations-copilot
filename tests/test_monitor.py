import json

import pandas as pd
import pytest

from warehouse_copilot import monitor as m
from warehouse_copilot.cli import main
from warehouse_copilot.mart import build_mart
from warehouse_copilot.state import AppContext

TRAINED, DAY = "2017-10-01", "2018-02-05"


@pytest.fixture(scope="module")
def mart(raw):
    return build_mart(raw).execute("select * from mart_orders order by order_id").df()


@pytest.fixture(scope="module")
def model(raw):
    return AppContext.build(raw, as_of=TRAINED).delay_model


def test_a_check_uses_nothing_from_after_its_day(mart, model):
    past = mart[mart["purchased_at"] < DAY].copy()
    late_news = past["delivered_at"] >= DAY
    assert late_news.any() and len(past) < len(mart)
    past.loc[late_news, ["delivered_at", "delay_days", "is_late"]] = None
    assert m.signals(mart, model, TRAINED, DAY) == m.signals(past, model, TRAINED, DAY)


def test_missed_promises_count_undelivered_orders():
    d = pd.Timestamp
    f = pd.DataFrame({"purchased_at": d("2018-01-01"), "order_status": ["delivered", "delivered", "shipped", "shipped", "canceled"],
                      "estimated_at": [d("2018-01-10")] * 3 + [d("2018-01-20")] + [d("2018-01-10")],
                      "delivered_at": [d("2018-01-10 18:00"), d("2018-01-14"), pd.NaT, pd.NaT, pd.NaT]})
    now = m.known_on(f, "2018-01-12")
    assert now["missed"].tolist() == [False, True, True, False]          # arriving that day is on time; the last is not due
    assert m.later_missed(f, "2018-01-05", "2018-02-01") == 0.75


def test_drift_is_zero_for_the_same_data_and_grows_with_change():
    x = pd.Series(range(1000), dtype=float).to_numpy()
    assert m.psi(x, x) == 0 and m.psi(x, x + 100) < m.psi(x, x + 400)
    assert m.psi(x % 3, x % 3, discrete=True) == 0 and m.psi(x % 3, x * 0, discrete=True) > 1


def test_an_injected_slowdown_raises_an_alert(mart, model, monkeypatch):
    monkeypatch.setattr(m, "MIN_ORDERS", 50)               # the made-up data is small
    before = m.signals(mart, model, TRAINED, DAY)
    slow = mart.copy()
    recent = slow["purchased_at"] >= pd.Timestamp(DAY) - pd.Timedelta(days=45)
    slow.loc[recent, "delivered_at"] += pd.Timedelta(days=12)
    after = m.signals(slow, model, TRAINED, DAY)
    assert "slow_deliveries" not in m.alerts(before) and {"slow_deliveries", "missed_ratio"} <= set(m.alerts(after))
    assert "ALERT  Fewer orders than usual arrive" in m.report([after]) and "ALERT" not in m.report([before])


def test_alert_scoring():
    def week(bad, fired):
        return {"later_missed": 0.5 if bad else 0.1, "order_surge": 2 if fired else 1}
    r = m.score_alerts([week(0, 1), week(0, 0), week(1, 0), week(0, 1), week(0, 0), week(0, 0), week(1, 0)])
    assert r["order_surge"] == {"bad_weeks_caught": "1/2", "false_alert_weeks": "1/7", "weeks_alerting": 2}


def test_monitor_command(raw, tmp_path, capsys):
    log = tmp_path / "logs" / "monitor.jsonl"
    args = ["monitor", "--raw", str(raw), "--trained-on", TRAINED, "--as-of", DAY]
    assert main([*args, "--weeks", "3", "--hindsight", "--log", str(log)]) == 0
    out = capsys.readouterr().out
    assert DAY in out and "With hindsight" in out
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(rows) == 3 and rows[-1]["day"] == DAY and "alerts" in rows[-1]
    assert main([*args[:-1], "2017-01-01"]) == 1 and "--as-of must be after" in capsys.readouterr().err
