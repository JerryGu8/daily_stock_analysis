# -*- coding: utf-8 -*-

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.us_market_scan import (
    Candidate,
    _parse_ishares_holdings_csv,
    build_message,
    build_universe,
    mark_alerted,
    normalize_ticker,
    parse_watchlist,
    score_ticker,
    send_wechat_markdown,
    unseen_candidates,
)


def _candidate(ticker: str = "AAPL") -> Candidate:
    return Candidate(
        ticker=ticker,
        score=88,
        price=201.25,
        return_5d=0.025,
        return_20d=0.08,
        drawdown_52w=-0.07,
        volatility_20d=0.22,
        median_dollar_volume_20d=1_250_000_000,
        is_watchlist=True,
        reasons=("价格位于200日均线上方", "20日动量适中（+8.0%）"),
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
        {"Close": [126.0], "Volume": [500_000]},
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
    assert result.score >= 75
    assert result.is_watchlist is True
    assert result.median_dollar_volume_20d > 1_000_000_000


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


def test_message_marks_watchlist_and_includes_risk_disclosure() -> None:
    message = build_message(
        [_candidate()],
        now_et=datetime(2026, 7, 31, 10, 35, tzinfo=ZoneInfo("America/New_York")),
        universe_count=103,
        scored_count=99,
        watchlist_count=3,
        universe_source="iShares OEF 最新持仓",
    )

    assert "AAPL" in message
    assert "`自选`" in message
    assert "进一步研究候选" in message
    assert "不代表买入建议" in message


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
