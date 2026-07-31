from types import SimpleNamespace

import pandas as pd

from scripts.a_market_scan import build_message, parse_stock_list, score_stock


def test_parse_stock_list_normalizes_and_deduplicates():
    assert parse_stock_list("SH600519, 000001；600519 bad") == ["600519", "000001"]


def test_score_stock_returns_candidate_with_live_quote():
    closes = [10 + index * 0.03 for index in range(80)]
    daily = pd.DataFrame({"close": closes})
    quote = SimpleNamespace(
        price=12.2,
        change_pct=2.1,
        volume_ratio=1.6,
        name="测试股份",
        source=SimpleNamespace(value="tencent"),
    )

    result = score_stock("600001", "旧名称", daily, quote, source="TushareFetcher")

    assert result is not None
    assert result.name == "测试股份"
    assert result.score >= 65
    assert result.source == "TushareFetcher+tencent"


def test_build_message_contains_risk_boundary():
    closes = [10 + index * 0.03 for index in range(80)]
    result = score_stock(
        "600001",
        "测试股份",
        pd.DataFrame({"close": closes}),
        SimpleNamespace(price=12.2, change_pct=2.1, volume_ratio=1.6, source=None),
        source="test",
    )
    message = build_message(
        [result],
        now_cn=pd.Timestamp("2026-07-31 09:35", tz="Asia/Shanghai").to_pydatetime(),
        watchlist_count=2,
        scored_count=2,
    )

    assert "A股开盘机会观察" in message
    assert "测试股份（600001）" in message
    assert "不是买入建议" in message
