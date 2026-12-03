# -*- coding: utf-8 -*-

from types import SimpleNamespace

import pandas as pd

from scripts.a_market_scan import (
    build_message,
    detect_intraday_alert,
    parse_stock_list,
    score_stock,
)
from scripts.steady_strategy import (
    CatalystContext,
    REGIME_GOOD,
    REGIME_WEAK,
    build_history_and_control_note,
    classify_regime,
    send_dingtalk_markdown,
)


def test_parse_stock_list_normalizes_and_deduplicates():
    assert parse_stock_list("SH600519, 000001；600519 bad") == ["600519", "000001"]


def test_score_stock_returns_steady_candidate_near_average():
    closes = [10.0 + index * 0.03 for index in range(80)]
    daily = pd.DataFrame({"close": closes})
    quote = SimpleNamespace(
        price=12.2,
        change_pct=1.2,
        volume_ratio=1.5,
        name="测试股份",
        source=SimpleNamespace(value="tencent"),
    )

    result = score_stock("600001", "旧名称", daily, quote, source="TushareFetcher")

    assert result is not None
    assert result.name == "测试股份"
    assert result.score >= 72
    assert result.source == "TushareFetcher+tencent"


def test_score_stock_rejects_chasing_high_and_falling_knife():
    uptrend = pd.DataFrame({"close": [10.0 + index * 0.03 for index in range(80)]})
    chasing = score_stock(
        "600001",
        "追高股",
        uptrend,
        SimpleNamespace(price=12.2, change_pct=6.5, volume_ratio=2.0, source=None),
        source="test",
    )
    assert chasing is None

    downtrend = pd.DataFrame({"close": [20.0 - index * 0.08 for index in range(80)]})
    falling_knife = score_stock(
        "600002",
        "下跌股",
        downtrend,
        SimpleNamespace(price=13.5, change_pct=0.5, volume_ratio=1.2, source=None),
        source="test",
    )
    assert falling_knife is None

    # Intraday plunge (>3% drop), loss-making / extreme PE, and wild volatility are rejected
    plunge = score_stock(
        "600003",
        "急跌股",
        uptrend,
        SimpleNamespace(price=12.2, change_pct=-3.5, volume_ratio=1.5, pe_ratio=20.0, source=None),
        source="test",
    )
    assert plunge is None

    loss_making = score_stock(
        "600004",
        "亏损股",
        uptrend,
        SimpleNamespace(price=12.2, change_pct=0.5, volume_ratio=1.5, pe_ratio=-12.0, source=None),
        source="test",
    )
    assert loss_making is None

    extreme_pe = score_stock(
        "600005",
        "高估股",
        uptrend,
        SimpleNamespace(price=12.2, change_pct=0.5, volume_ratio=1.5, pe_ratio=120.0, source=None),
        source="test",
    )
    assert extreme_pe is None

    wild = [10.0 * (1.06 if i % 2 == 0 else 0.95) for i in range(80)]
    wild_stock = score_stock(
        "600006",
        "高波股",
        pd.DataFrame({"close": wild}),
        SimpleNamespace(price=wild[-1], change_pct=0.5, volume_ratio=1.5, pe_ratio=20.0, source=None),
        source="test",
    )
    assert wild_stock is None


def test_classify_regime_detects_good_and_weak():
    up = pd.Series([100.0 + i * 0.4 for i in range(80)])
    down = pd.Series([150.0 - i * 0.5 for i in range(80)])
    assert classify_regime(up).level == "good"
    assert classify_regime(down).level == "weak"


def test_build_message_is_plain_language_with_plan_and_risk_boundary():
    closes = [10.0 + index * 0.03 for index in range(80)]
    result = score_stock(
        "600001",
        "测试股份",
        pd.DataFrame({"close": closes}),
        SimpleNamespace(price=12.2, change_pct=1.2, volume_ratio=1.5, source=None),
        source="test",
    )
    assert result is not None
    message = build_message(
        [result],
        now_cn=pd.Timestamp("2026-12-03 09:35", tz="Asia/Shanghai").to_pydatetime(),
        watchlist_count=2,
        scored_count=2,
        regime=REGIME_GOOD,
    )

    assert "A股稳健观察" in message
    assert "测试股份（600001）" in message
    assert "买≤" in message
    assert "止损" in message
    assert "止盈" in message
    assert "非投资建议" in message

    weak_msg = build_message(
        [],
        now_cn=pd.Timestamp("2026-12-03 09:35", tz="Asia/Shanghai").to_pydatetime(),
        watchlist_count=2,
        scored_count=0,
        regime=REGIME_WEAK,
    )
    assert "暂停新买" in weak_msg


def test_detect_intraday_alert_and_catalyst_rendering():
    drop_alert = detect_intraday_alert(
        "600001",
        "测试股份",
        SimpleNamespace(price=11.0, change_pct=-5.2, volume_ratio=1.8, name="测试股份"),
    )
    assert drop_alert is not None
    assert drop_alert.alert_type == "急跌预警"

    vol_alert = detect_intraday_alert(
        "600002",
        "放量股",
        SimpleNamespace(price=15.0, change_pct=2.6, volume_ratio=2.8, name="放量股"),
    )
    assert vol_alert is not None
    assert vol_alert.alert_type == "放量异动"

    msg = build_message(
        [],
        now_cn=pd.Timestamp("2026-12-03 10:35", tz="Asia/Shanghai").to_pydatetime(),
        watchlist_count=2,
        scored_count=2,
        regime=REGIME_WEAK,
        alerts=[
            drop_alert.__class__(
                **{
                    **drop_alert.__dict__,
                    "context": CatalystContext(
                        catalyst="公司昨晚发布股东减持公告",
                        risk_note="短期承压，注意止损",
                    ),
                }
            )
        ],
        intraday=True,
    )
    assert "盘中异动" in msg
    assert "股东减持公告" in msg


def test_send_dingtalk_markdown_signs_and_rejects_other_hosts():
    captured = {}

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"errcode": 0, "errmsg": "ok"}

    class _Session:
        def post(self, url, *, json, timeout):
            captured["url"] = url
            captured["json"] = json
            assert timeout == 20.0
            return _Resp()

    send_dingtalk_markdown(
        "https://oapi.dingtalk.com/robot/send?access_token=testtoken",
        "# 测试标题\n正文",
        title="A股稳健观察",
        secret="SECtestsecret",
        session=_Session(),
    )
    assert "timestamp=" in captured["url"]
    assert "sign=" in captured["url"]
    assert captured["json"]["msgtype"] == "markdown"
    assert captured["json"]["markdown"]["title"] == "A股稳健观察"

    try:
        send_dingtalk_markdown(
            "https://example.com/robot/send",
            "hi",
            session=_Session(),
        )
    except ValueError as exc:
        assert "钉钉" in str(exc)
    else:
        raise AssertionError("non-DingTalk host should be rejected")


def test_history_and_control_note_flags_drop_control_and_previous_mention():
    closes = [10.0 + i * 0.1 for i in range(25)]
    closes[15] = closes[14] * 0.91  # -9% single-day crash
    highs = [c * 1.05 for c in closes]
    lows = [c * 0.95 for c in closes]  # 10% intraday swings
    vols = [1000.0] * 25
    vols[-2] = 4000.0  # 4x volume churn
    closes[-2] = closes[-3] * 0.998
    daily = pd.DataFrame({"close": closes, "high": highs, "low": lows, "volume": vols})
    state = {"alerts": {"2026-12-01": {"600001": {"price": 11.0, "score": 80}}}}

    note = build_history_and_control_note(
        daily,
        current_price=closes[-1],
        state=state,
        symbol="600001",
        today="2026-12-03",
        money="¥",
    )
    assert "近5日" in note
    assert "上次提及12-01" in note
    assert "单日大跌" in note
    assert "巨量滞涨" in note or "扫盘" in note
