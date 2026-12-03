# -*- coding: utf-8 -*-

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.steady_strategy import CatalystContext, REGIME_GOOD, REGIME_WEAK
from scripts.us_market_scan import (
    Candidate,
    USFundamentalMeta,
    _parse_ishares_holdings_csv,
    build_message,
    build_universe,
    detect_us_intraday_alerts,
    detect_us_regime,
    enrich_us_alert_context,
    evaluate_steady_guardrails,
    mark_alerted,
    normalize_ticker,
    parse_watchlist,
    score_ticker,
    send_wechat_markdown,
    unseen_candidates,
    unseen_intraday_alerts,
)


def _candidate(ticker: str = "AAPL") -> Candidate:
    return Candidate(
        ticker=ticker,
        score=88,
        price=201.25,
        sma20=200.0,
        support=195.0,
        return_5d=0.025,
        return_20d=0.08,
        drawdown_52w=-0.07,
        volatility_20d=0.22,
        median_dollar_volume_20d=1_250_000_000,
        is_watchlist=True,
        reasons=("过去几个月稳步上涨", "最近回落到近期平均价附近，买入位置不高"),
    )


def test_parse_watchlist_normalizes_aliases_and_deduplicates() -> None:
    assert parse_watchlist("AAPL, msft；BRK.B US.NVDA nasdaq:meta AAPL") == [
        "AAPL",
        "MSFT",
        "BRK-B",
        "NVDA",
        "META",
    ]
    assert normalize_ticker("bad ticker!") is None
    assert build_universe(["AAPL", "MSFT"], ["MSFT", "TSLA"]) == [
        "AAPL",
        "MSFT",
        "TSLA",
    ]


def test_parse_ishares_csv_keeps_equities_and_normalizes_berkshire() -> None:
    header = (
        "Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,"
        "Quantity,Price,Location,Exchange,Currency,FX Rate,Market Currency,Accrual Date"
    )
    rows = [
        (
            f'TK{index},"Company {index}",Tech,Equity,1,1,1,1,1,'
            "United States,NASDAQ,USD,1,USD,-"
        )
        for index in range(90)
    ]
    rows[0] = (
        'BRKB,"BERKSHIRE HATHAWAY INC CLASS B",Financials,Equity,1,1,1,1,1,'
        "United States,NYSE,USD,1,USD,-"
    )
    content = "\n".join(["Fund Holdings as of,test", header, *rows])

    tickers = _parse_ishares_holdings_csv(content)

    assert len(tickers) == 90
    assert tickers[0] == "BRK-B"


def test_score_ticker_rewards_liquid_uptrend_with_controlled_pullback() -> None:
    index = pd.date_range("2025-01-01", periods=252, freq="B")
    closes = np.linspace(100.0, 130.0, len(index))
    daily = pd.DataFrame(
        {
            "Close": closes,
            "Volume": np.full(len(index), 10_000_000),
        },
        index=index,
    )
    intraday = pd.DataFrame(
        {"Close": [128.0], "Volume": [500_000]},
        index=[pd.Timestamp("2026-01-02 15:00", tz="America/New_York")],
    )

    result = score_ticker(
        "AAPL",
        daily,
        intraday,
        min_dollar_volume=50_000_000,
        is_watchlist=True,
    )

    assert result is not None
    assert result.ticker == "AAPL"
    assert result.score >= 78
    assert result.is_watchlist is True
    assert result.median_dollar_volume_20d > 1_000_000_000


def test_score_ticker_rejects_chasing_and_downtrend() -> None:
    index = pd.date_range("2025-01-01", periods=252, freq="B")
    up_daily = pd.DataFrame(
        {"Close": np.linspace(100.0, 130.0, len(index)), "Volume": np.full(len(index), 10_000_000)},
        index=index,
    )
    stretched = pd.DataFrame(
        {"Close": [145.0], "Volume": [500_000]},
        index=[pd.Timestamp("2026-01-02 15:00", tz="America/New_York")],
    )
    assert score_ticker("NVDA", up_daily, stretched, min_dollar_volume=50_000_000, is_watchlist=False) is None

    down_daily = pd.DataFrame(
        {"Close": np.linspace(150.0, 90.0, len(index)), "Volume": np.full(len(index), 10_000_000)},
        index=index,
    )
    assert score_ticker("INTC", down_daily, None, min_dollar_volume=50_000_000, is_watchlist=False) is None


def test_detect_us_regime_from_spy() -> None:
    index = pd.date_range("2025-01-01", periods=100, freq="B")
    spy_up = pd.DataFrame({"Close": np.linspace(400.0, 500.0, len(index))}, index=index)
    spy_down = pd.DataFrame({"Close": np.linspace(500.0, 400.0, len(index))}, index=index)
    assert detect_us_regime({"SPY": spy_up}).level == "good"
    assert detect_us_regime({"SPY": spy_down}).level == "weak"


def test_state_deduplicates_same_ticker_for_market_date() -> None:
    state = {"version": 1, "alerts": {}}
    candidate = _candidate()

    assert unseen_candidates([candidate], state, "2026-07-31") == [candidate]
    mark_alerted(
        state,
        [candidate],
        market_date="2026-07-31",
        sent_at="2026-07-31T15:00:00+00:00",
    )
    assert unseen_candidates([candidate], state, "2026-07-31") == []
    assert unseen_candidates([candidate], state, "2026-08-03") == [candidate]


def test_message_marks_watchlist_and_includes_plain_plan_and_risk_disclosure() -> None:
    message = build_message(
        [_candidate()],
        now_et=datetime(2026, 12, 3, 10, 35, tzinfo=ZoneInfo("America/New_York")),
        universe_count=103,
        scored_count=99,
        watchlist_count=3,
        universe_source="iShares OEF 最新持仓",
        regime=REGIME_GOOD,
    )

    assert "AAPL" in message
    assert "`自选`" in message
    assert "买≤" in message
    assert "止损" in message
    assert "止盈" in message
    assert "非投资建议" in message

    weak_msg = build_message(
        [],
        now_et=datetime(2026, 12, 3, 10, 35, tzinfo=ZoneInfo("America/New_York")),
        universe_count=103,
        scored_count=0,
        watchlist_count=3,
        universe_source="iShares OEF 最新持仓",
        regime=REGIME_WEAK,
    )
    assert "暂停新买" in weak_msg


def test_detect_us_intraday_alerts_and_dedup() -> None:
    index = pd.date_range("2025-11-01", periods=10, freq="B")
    daily = {"AAPL": pd.DataFrame({"Close": [200.0] * 10}, index=index)}
    intraday = {
        "AAPL": pd.DataFrame(
            {"Close": [188.0]},
            index=[pd.Timestamp("2026-12-03 11:00", tz="America/New_York")],
        )
    }
    alerts = detect_us_intraday_alerts(daily, intraday, watchlist=["AAPL"])
    assert len(alerts) == 1
    assert alerts[0].alert_type == "急跌预警"

    state = {"version": 1, "alerts": {"2026-12-03": {"__ALERT__AAPL": {"sent_at": "x"}}}}
    assert unseen_intraday_alerts(alerts, state, "2026-12-03") == []
    assert len(unseen_intraday_alerts(alerts, state, "2026-12-04")) == 1

    msg = build_message(
        [],
        now_et=datetime(2026, 12, 3, 11, 0, tzinfo=ZoneInfo("America/New_York")),
        universe_count=101,
        scored_count=0,
        watchlist_count=1,
        universe_source="test",
        regime=REGIME_WEAK,
        alerts=[
            alerts[0].__class__(
                **{
                    **alerts[0].__dict__,
                    "context": CatalystContext(catalyst="盘前下调季度营收指引"),
                }
            )
        ],
    )
    assert "盘中异动" in msg
    assert "下调季度营收指引" in msg


class _FakeResponse:
    status_code = 200

    @staticmethod
    def json() -> dict[str, object]:
        return {"errcode": 0, "errmsg": "ok"}


class _FakeSession:
    def __init__(self) -> None:
        self.payload = None

    def post(self, _url: str, *, json: dict, timeout: float) -> _FakeResponse:
        self.payload = json
        assert timeout == 20.0
        return _FakeResponse()


def test_send_wechat_markdown_uses_expected_payload_and_rejects_other_hosts() -> None:
    session = _FakeSession()
    send_wechat_markdown(
        "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=test",
        "# hello",
        session=session,  # type: ignore[arg-type]
    )

    assert session.payload == {
        "msgtype": "markdown",
        "markdown": {"content": "# hello"},
    }
    try:
        send_wechat_markdown(
            "https://example.com/webhook",
            "hello",
            session=session,  # type: ignore[arg-type]
        )
    except ValueError as exc:
        assert "企业微信" in str(exc)
    else:
        raise AssertionError("non-WeCom webhook host should be rejected")


def test_defensive_valuation_and_capex_stress_guardrails() -> None:
    cost_meta = USFundamentalMeta(
        sector="Consumer Defensive",
        industry="Discount Stores",
        forward_pe=46.5,
    )
    block, extra = evaluate_steady_guardrails("COST", cost_meta, defensive_max_forward_pe=40.0)
    assert block is not None
    assert "远期PE 46.5x > 40x" in block
    assert "只持有不加仓" in block
    assert extra == ""

    reasonable_cost = USFundamentalMeta(sector="Consumer Defensive", forward_pe=32.0)
    block_ok, _ = evaluate_steady_guardrails("COST", reasonable_cost, defensive_max_forward_pe=40.0)
    assert block_ok is None

    amd_meta = USFundamentalMeta(sector="Technology", industry="Semiconductors", forward_pe=28.0)
    block_normal, risk_normal = evaluate_steady_guardrails("AMD", amd_meta, capex_stress_alert=False)
    assert block_normal is None
    assert "CapEx指引" in risk_normal

    block_stress, risk_stress = evaluate_steady_guardrails("AMD", amd_meta, capex_stress_alert=True)
    assert block_stress is not None
    assert "减半防守" in block_stress
    assert "CapEx" in risk_stress

    index = pd.date_range("2025-11-01", periods=10, freq="B")
    daily = {"VRT": pd.DataFrame({"Close": [100.0] * 10}, index=index)}
    intraday = {
        "VRT": pd.DataFrame(
            {"Close": [93.0]},
            index=[pd.Timestamp("2026-12-03 11:00", tz="America/New_York")],
        )
    }
    alert = detect_us_intraday_alerts(daily, intraday, watchlist=["VRT"])[0]
    enriched_alert = enrich_us_alert_context(
        alert,
        daily=daily["VRT"],
        meta=USFundamentalMeta(sector="Industrials", industry="Electrical Equipment"),
        capex_stress_alert=True,
    )
    assert "不抄底/不补仓" in enriched_alert.action_hint
    assert "减半防守" in enriched_alert.action_hint

    msg = build_message(
        [],
        now_et=datetime(2026, 12, 3, 11, 0, tzinfo=ZoneInfo("America/New_York")),
        universe_count=101,
        scored_count=10,
        watchlist_count=2,
        universe_source="test",
        regime=REGIME_GOOD,
        hold_only_notes=[block, block_stress],
        capex_stress_alert=True,
    )
    assert "CapEx 压力模式" in msg
    assert "纪律拦截" in msg
    assert "COST" in msg
    assert "AMD" in msg


def test_leveraged_etf_uses_higher_intraday_alert_threshold() -> None:
    index = pd.date_range("2025-11-01", periods=10, freq="B")
    daily = {"SOXL": pd.DataFrame({"Close": [30.0] * 10}, index=index)}
    # -5% is routine noise for 3x leveraged ETF -> no spam alert
    mild_intraday = {
        "SOXL": pd.DataFrame(
            {"Close": [28.5]},
            index=[pd.Timestamp("2026-12-03 11:00", tz="America/New_York")],
        )
    }
    assert detect_us_intraday_alerts(daily, mild_intraday, watchlist=["SOXL"]) == []

    # -10% is a real anomaly -> alerts
    sharp_intraday = {
        "SOXL": pd.DataFrame(
            {"Close": [27.0]},
            index=[pd.Timestamp("2026-12-03 11:00", tz="America/New_York")],
        )
    }
    alerts = detect_us_intraday_alerts(daily, sharp_intraday, watchlist=["SOXL"])
    assert len(alerts) == 1
    assert alerts[0].symbol == "SOXL"
