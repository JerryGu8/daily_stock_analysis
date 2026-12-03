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

    assert "A股今日稳健观察" in message
    assert "测试股份（600001）" in message
    assert "买入：不超过" in message
    assert "止损：跌到" in message
    assert "止盈：涨到" in message
    assert "不构成投资建议" in message

    weak_msg = build_message(
        [],
        now_cn=pd.Timestamp("2026-12-03 09:35", tz="Asia/Shanghai").to_pydatetime(),
        watchlist_count=2,
        scored_count=0,
        regime=REGIME_WEAK,
    )
    assert "暂停推荐新标的" in weak_msg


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
    assert "盘中异动提醒" in msg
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
