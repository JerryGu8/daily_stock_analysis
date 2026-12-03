# -*- coding: utf-8 -*-
"""Shared helpers for the steady (稳健) A-share / US opportunity & alert scans.

Holds the pieces both markets share:
* market "weather" classification from a broad index proxy (flexible target);
* simple trade plan (buy cap, stop loss, take profit);
* lightweight LLM plain-language catalyst & risk summary (with safe fallback);
* plain-language WeCom formatting for both steady picks and intraday anomalies.

Only ``pandas`` and ``requests`` are required so the lightweight US workflow
can import it directly.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Mapping, Sequence
from urllib.parse import quote_plus, urlparse

import pandas as pd
import requests


LOGGER = logging.getLogger("steady_strategy")


@dataclass(frozen=True)
class MarketRegime:
    """Market weather and the risk budget that goes with it."""

    level: str  # good / normal / weak / unknown
    emoji: str
    label: str
    advice: str
    allow_new_buys: bool
    max_picks: int
    threshold_bonus: int
    take_profit_pct: float
    position_pct: int
    annual_goal: str


REGIME_GOOD = MarketRegime(
    level="good",
    emoji="🟢",
    label="大盘平稳向上",
    advice="可以正常参与，但仍要分批买、守止损",
    allow_new_buys=True,
    max_picks=3,
    threshold_bonus=0,
    take_profit_pct=0.20,
    position_pct=15,
    annual_goal="年化 30% 左右，行情好时争取 50%",
)
REGIME_NORMAL = MarketRegime(
    level="normal",
    emoji="🟡",
    label="大盘震荡",
    advice="少买一点、只挑最稳的，赚到目标就先落袋",
    allow_new_buys=True,
    max_picks=2,
    threshold_bonus=5,
    take_profit_pct=0.12,
    position_pct=10,
    annual_goal="年化 20% 左右",
)
REGIME_WEAK = MarketRegime(
    level="weak",
    emoji="🔴",
    label="大盘偏弱",
    advice="今天不建议买新股票；已有持仓跌到止损价请果断卖出",
    allow_new_buys=False,
    max_picks=0,
    threshold_bonus=0,
    take_profit_pct=0.10,
    position_pct=0,
    annual_goal="先保住本金，等大盘转好再出手",
)
REGIME_UNKNOWN = MarketRegime(
    level="unknown",
    emoji="⚪",
    label="暂时拿不到大盘数据",
    advice="按谨慎模式处理：少买一点、严格止损",
    allow_new_buys=True,
    max_picks=2,
    threshold_bonus=5,
    take_profit_pct=0.12,
    position_pct=10,
    annual_goal="年化 20% 左右",
)


@dataclass(frozen=True)
class CatalystContext:
    """Non-technical & continuity context: news, fundamentals, history, risks."""

    catalyst: str = ""
    fundamental: str = ""
    risk_note: str = ""
    history_note: str = ""


@dataclass(frozen=True)
class IntradayAlert:
    """An intraday anomaly worth looking at (surge, sharp drop, volume spike)."""

    symbol: str
    title: str
    alert_type: str  # e.g. 急跌预警 / 急涨异动 / 放量异动
    price_text: str
    detail: str
    action_hint: str
    is_watchlist: bool = True
    context: CatalystContext = CatalystContext()


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(float(value))


def classify_regime(closes: pd.Series | None) -> MarketRegime:
    """Classify the broad market from an index/ETF close series."""
    if closes is None:
        return REGIME_UNKNOWN
    series = pd.to_numeric(pd.Series(closes), errors="coerce").dropna()
    if len(series) < 61:
        return REGIME_UNKNOWN
    price = float(series.iloc[-1])
    ma20 = float(series.tail(20).mean())
    ma60 = float(series.tail(60).mean())
    return_20d = price / float(series.iloc[-21]) - 1.0
    if not all(_finite(value) for value in (price, ma20, ma60, return_20d)):
        return REGIME_UNKNOWN
    if price < ma60:
        return REGIME_WEAK
    if price > ma20 > ma60 and return_20d > -0.03:
        return REGIME_GOOD
    return REGIME_NORMAL


@dataclass(frozen=True)
class TradePlan:
    buy_max: float
    stop: float
    stop_pct: float
    target: float
    target_pct: float


def build_trade_plan(
    price: float,
    ma20: float,
    support: float,
    regime: MarketRegime,
) -> TradePlan:
    """Max buy price, stop loss (5%–8% below price) and take profit."""
    buy_max = min(price * 1.02, ma20 * 1.05)
    buy_max = max(buy_max, price)
    stop = support * 0.98
    stop = min(max(stop, price * 0.92), price * 0.95)
    target = price * (1.0 + regime.take_profit_pct)
    return TradePlan(
        buy_max=buy_max,
        stop=stop,
        stop_pct=stop / price - 1.0,
        target=target,
        target_pct=regime.take_profit_pct,
    )


def stars(score: int) -> str:
    if score >= 85:
        return "★★★"
    if score >= 78:
        return "★★☆"
    return "★☆☆"


def plain_reasons(
    *,
    trend_up: bool,
    dist_short_avg: float,
    return_20d: float,
    volatility: float,
    calm_volatility: float,
) -> list[str]:
    """Translate the technical metrics into 1–2 crisp, readable clauses."""
    reasons: list[str] = []
    if trend_up:
        reasons.append("近几个月走势稳步向上")
    if -0.03 <= dist_short_avg <= 0.03:
        reasons.append("最近回落到近期均价附近，买入位置不高")
    elif dist_short_avg < -0.03:
        reasons.append("短期小幅回调但大方向没坏")
    elif dist_short_avg <= 0.05:
        reasons.append("小幅高于近期均价，不算追高")
    if 0 <= return_20d <= 0.12:
        reasons.append(f"近1个月温和上涨{return_20d:.0%}")
    if volatility <= calm_volatility:
        reasons.append("平时起伏不大")
    return reasons[:3]


def plain_valuation_note(
    *,
    pe: float | None = None,
    revenue_growth: float | None = None,
    sector: str = "",
) -> str:
    """Convert PE / growth / sector into a compact fundamental tag."""
    parts: list[str] = []
    if sector:
        parts.append(sector)
    if _finite(pe) and pe is not None:
        if pe <= 0:
            parts.append("暂未盈利")
        elif pe <= 20:
            parts.append(f"估值{pe:.0f}x便宜")
        elif pe <= 35:
            parts.append(f"估值{pe:.0f}x适中")
        else:
            parts.append(f"估值{pe:.0f}x偏贵")
    if _finite(revenue_growth) and revenue_growth is not None:
        if revenue_growth >= 0.05:
            parts.append(f"营收+{revenue_growth:.0%}")
        elif revenue_growth < -0.05:
            parts.append(f"营收{revenue_growth:.0%}")
    return "｜".join(parts)


def _fallback_catalyst_context(
    headlines: Sequence[str],
    fundamental: str,
) -> CatalystContext:
    clean = [h.strip()[:36] for h in headlines if h and h.strip()][:1]
    catalyst = clean[0] if clean else "无明显大消息，偏纯走势"
    return CatalystContext(catalyst=catalyst, fundamental=fundamental, risk_note="")


def _extract_json_block(raw: str) -> dict[str, str] | None:
    text = (raw or "").strip()
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return {str(k): str(v or "").strip() for k, v in parsed.items()}
    except ValueError:
        return None
    return None


def summarize_catalyst_plain(
    *,
    name: str,
    headlines: Sequence[str],
    fundamental: str = "",
    extra_note: str = "",
    timeout_seconds: float = 15.0,
    session: requests.Session | None = None,
) -> CatalystContext:
    """Turn raw news headlines & fundamentals into 2 plain-language Chinese sentences.

    Uses the repo's configured OpenAI-compatible endpoint if present; otherwise
    gracefully falls back to showing the cleaned headlines and fundamental note.
    """
    fallback = _fallback_catalyst_context(headlines, fundamental)
    endpoints: list[tuple[str, str, str]] = []
    ds_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if not ds_key:
        ds_keys = (os.getenv("DEEPSEEK_API_KEYS") or "").strip()
        if ds_keys:
            ds_key = ds_keys.split(",")[0].strip()
    if ds_key:
        endpoints.append((ds_key, "https://api.deepseek.com/v1", "deepseek-chat"))

    oa_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not oa_key:
        oa_keys = (os.getenv("OPENAI_API_KEYS") or "").strip()
        if oa_keys:
            oa_key = oa_keys.split(",")[0].strip()
    oa_base = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    oa_model = (os.getenv("OPENAI_MODEL") or "").strip()
    if oa_key and oa_model:
        endpoints.append((oa_key, oa_base, oa_model))

    if not endpoints:
        return fallback

    news_block = "\n".join(f"- {h.strip()}" for h in headlines if h and h.strip()) or "无最新新闻"
    prompt = (
        f"请把【{name}】的近期消息用1–2句通顺的大白话讲清楚，避免专业术语和空话，只返回严格 JSON：\n"
        '{"catalyst":"30–45字，说清最近有什么利好/利空或业务进展；无则写近期暂无明显消息催化，以自身走势为主",'
        '"risk_note":"20–30字，提醒最需要注意的一个风险点；无明显风险可留空"}\n\n'
        f"基本面：{fundamental or '无'}\n"
        f"异动：{extra_note or '无'}\n"
        f"新闻：\n{news_block}"
    )

    client = session or requests.Session()
    for api_key, base_url, model in endpoints:
        try:
            response = client.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": 0.2,
                    "max_tokens": 180,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            parsed = _extract_json_block(content)
            if parsed and parsed.get("catalyst"):
                return CatalystContext(
                    catalyst=parsed["catalyst"],
                    fundamental=fundamental,
                    risk_note=parsed.get("risk_note", ""),
                )
        except Exception as exc:
            LOGGER.warning("消息催化总结调用 %s 失败: %s", model, exc)
    return fallback


def regime_header(regime: MarketRegime) -> list[str]:
    if regime.allow_new_buys:
        return [
            f"- **大盘**：{regime.emoji} {regime.label}｜单只≤{regime.position_pct}%｜止盈+{regime.take_profit_pct:.0%}",
        ]
    return [
        f"- **大盘**：{regime.emoji} {regime.label}｜暂停新买，守住止损",
    ]


def discipline_footer(regime: MarketRegime, *, max_holdings: int = 5) -> list[str]:
    if regime.allow_new_buys:
        return [
            f"> 纪律：最多拿{max_holdings}只，破止损必卖，达止盈先卖半｜仅供参考，非投资建议",
        ]
    return ["> 纪律：弱市观望，不追涨不抄底｜仅供参考，非投资建议"]


def _col_series(frame: pd.DataFrame, name: str) -> pd.Series:
    match = next((c for c in frame.columns if str(c).lower() == name.lower()), None)
    if match is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[match], errors="coerce").dropna()


def previous_mention_note(
    state: Mapping[str, object] | None,
    symbol: str,
    current_price: float,
    *,
    today: str,
    money: str,
) -> str:
    """Look back in state.json to report when this symbol was last mentioned."""
    if not isinstance(state, Mapping):
        return ""
    alerts = state.get("alerts")
    if not isinstance(alerts, Mapping):
        return ""
    for date_str in sorted((d for d in alerts if str(d) < today), reverse=True):
        day_map = alerts.get(date_str)
        if not isinstance(day_map, Mapping):
            continue
        entry = day_map.get(symbol) or day_map.get(f"__ALERT__{symbol}")
        if isinstance(entry, Mapping):
            prev_price = entry.get("price")
            short_date = str(date_str)[5:] if len(str(date_str)) >= 10 else str(date_str)
            if isinstance(prev_price, (int, float)) and prev_price > 0 and _finite(current_price):
                diff = current_price / float(prev_price) - 1.0
                return f"上次提及{short_date}（当时{money}{float(prev_price):.2f}，至今{diff:+.1%}）"
            return f"上次提及{short_date}"
    return ""


def build_history_and_control_note(
    daily: pd.DataFrame | None,
    *,
    current_price: float,
    state: Mapping[str, object] | None = None,
    symbol: str = "",
    today: str = "",
    money: str = "¥",
) -> str:
    """Summarize recent 5-day continuity, past sharp drops, and possible control signs."""
    if daily is None or daily.empty:
        return ""
    closes = _col_series(daily, "close")
    if len(closes) < 10:
        return ""

    parts: list[str] = []

    # 1) 5-day continuity
    rets = closes.pct_change().dropna()
    last5 = rets.tail(5)
    up_days = int((last5 > 0).sum())
    down_days = int((last5 < 0).sum())
    ret_5d = float(closes.iloc[-1] / closes.iloc[-6] - 1.0) if len(closes) >= 6 else 0.0
    if len(last5) >= 3 and (last5.tail(3) > 0).all():
        rhythm = f"近5日连涨（{up_days}涨{down_days}跌，累计{ret_5d:+.1%}）"
    elif len(last5) >= 2 and (last5.tail(2) < 0).all():
        rhythm = f"近5日{up_days}涨{down_days}跌（累计{ret_5d:+.1%}，近2天小幅回调）"
    else:
        rhythm = f"近5日{up_days}涨{down_days}跌（累计{ret_5d:+.1%}）"
    parts.append(rhythm)

    # Cross-day memory if previously mentioned
    prev_note = previous_mention_note(state, symbol, current_price, today=today, money=money)
    if prev_note:
        parts.append(prev_note)

    # 2) Sharp drops / deep drawdown check
    last20_rets = rets.tail(20)
    worst_1d = float(last20_rets.min()) if not last20_rets.empty else 0.0
    last60_closes = closes.tail(60)
    running_max = last60_closes.cummax()
    max_dd_60 = float((last60_closes / running_max - 1.0).min()) if not last60_closes.empty else 0.0

    warnings: list[str] = []
    if worst_1d <= -0.07:
        warnings.append(f"近1月有过单日大跌（最大{worst_1d:.1%}）")
    elif max_dd_60 <= -0.20:
        warnings.append(f"近3月最大回撤达{abs(max_dd_60):.0%}")

    # 3) Observable signs of possible heavy control / wash trading
    highs = _col_series(daily, "high").reindex(closes.index).dropna()
    lows = _col_series(daily, "low").reindex(closes.index).dropna()
    vols = _col_series(daily, "volume").reindex(closes.index).dropna()

    control_flags: list[str] = []
    if len(highs) >= 20 and len(lows) >= 20:
        recent_c = closes.tail(20)
        recent_h = highs.reindex(recent_c.index)
        recent_l = lows.reindex(recent_c.index)
        recent_r = rets.reindex(recent_c.index).abs()
        amp = (recent_h - recent_l) / recent_c.replace(0, float("nan"))
        spiky_days = int(((amp >= 0.07) & (recent_r <= 0.02)).sum())
        if spiky_days >= 4:
            control_flags.append(f"近1月有{spiky_days}天大幅上下扫盘却收平")

    if len(vols) >= 20:
        avg_vol20 = float(vols.tail(20).mean())
        avg_vol5 = float(vols.tail(5).mean())
        if avg_vol20 > 0:
            if ret_5d >= 0.08 and avg_vol5 < avg_vol20 * 0.7:
                control_flags.append("近5日缩量硬拉，留意虚涨")
            recent_vol_ratio = vols.tail(10) / avg_vol20
            recent_r10 = rets.reindex(recent_vol_ratio.index)
            churn_days = int(((recent_vol_ratio >= 3.0) & (recent_r10 <= 0.005)).sum())
            if churn_days >= 1:
                control_flags.append("近期出现巨量滞涨/疑似对倒")

    if len(last20_rets) >= 15:
        flat_days = int((last20_rets.tail(15).abs() <= 0.008).sum())
        if flat_days >= 11:
            control_flags.append("前期走势过于平直，留意高度控盘迹象")

    if warnings or control_flags:
        parts.append("⚠️" + "；".join([*warnings, *control_flags]))
    else:
        parts.append("近1月未见大跌或明显异常控盘痕迹")

    return "；".join(parts)


def format_pick_lines(
    *,
    index: int,
    title: str,
    score: int,
    price_text: str,
    reasons: Sequence[str],
    plan: TradePlan,
    money: str,
    context: CatalystContext | None = None,
) -> list[str]:
    del index
    reason_text = "，".join(reasons) or "整体走势稳健、位置相对安全"
    lines = [
        f"- **{title}** {stars(score)}｜{price_text}",
        f"  - 逻辑：{reason_text}",
    ]
    if context is not None and context.history_note:
        lines.append(f"  - 轨迹：{context.history_note}")
    info_parts: list[str] = []
    if context is not None:
        if context.catalyst:
            info_parts.append(context.catalyst)
        if context.fundamental:
            info_parts.append(context.fundamental)
        if context.risk_note:
            info_parts.append(f"⚠️{context.risk_note}")
    if info_parts:
        lines.append(f"  - 催化：{'｜'.join(info_parts)}")
    lines.append(
        f"  - 价位：买≤{money}{plan.buy_max:.2f}｜止损{money}{plan.stop:.2f}({plan.stop_pct:.0%})｜止盈{money}{plan.target:.2f}(+{plan.target_pct:.0%})"
    )
    return lines


def format_intraday_alert_lines(alerts: Sequence[IntradayAlert]) -> list[str]:
    """Render compact structured intraday anomaly alerts."""
    if not alerts:
        return []
    lines = ["**⚡ 盘中异动**"]
    for alert in alerts:
        tag = " `自选`" if alert.is_watchlist else ""
        lines.append(f"- **{alert.title}**{tag} `{alert.alert_type}`｜{alert.price_text}")
        if alert.context.history_note:
            lines.append(f"  - 轨迹：{alert.context.history_note}")
        cat_parts = [p for p in (alert.context.catalyst, f"⚠️{alert.context.risk_note}" if alert.context.risk_note else "") if p]
        if cat_parts:
            lines.append(f"  - 催化：{'｜'.join(cat_parts)}")
        lines.append(f"  - 动作：{alert.action_hint}")
    lines.append("")
    return lines


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "\n> 内容较长，已截断。".encode("utf-8")
    return encoded[: max_bytes - len(suffix)].decode("utf-8", errors="ignore") + suffix.decode("utf-8")


def send_dingtalk_markdown(
    webhook_url: str,
    message: str,
    *,
    title: str = "股票稳健观察",
    secret: str = "",
    timeout_seconds: float = 20.0,
    session: requests.Session | None = None,
) -> None:
    """Send a Markdown message to a DingTalk custom robot webhook."""
    parsed = urlparse(webhook_url)
    if parsed.scheme != "https" or parsed.hostname != "oapi.dingtalk.com":
        raise ValueError("DINGTALK_WEBHOOK_URL 必须是钉钉 oapi.dingtalk.com 的 HTTPS 地址")

    url = webhook_url
    clean_secret = (secret or "").strip()
    if clean_secret:
        timestamp = str(round(time.time() * 1000))
        string_to_sign = f"{timestamp}\n{clean_secret}".encode("utf-8")
        digest = hmac.new(clean_secret.encode("utf-8"), string_to_sign, digestmod=hashlib.sha256).digest()
        sign = quote_plus(base64.b64encode(digest))
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}timestamp={timestamp}&sign={sign}"

    client = session or requests.Session()
    payload = {
        "msgtype": "markdown",
        "markdown": {
            "title": (title or "股票稳健观察")[:100],
            "text": _truncate_utf8(message, 19000),
        },
    }
    try:
        response = client.post(url, json=payload, timeout=timeout_seconds)
    except requests.RequestException as exc:
        raise RuntimeError(f"钉钉请求失败: {type(exc).__name__}") from exc
    if response.status_code != 200:
        raise RuntimeError(f"钉钉请求失败: HTTP {response.status_code}")
    try:
        body = response.json()
    except ValueError as exc:
        raise RuntimeError("钉钉返回了无法解析的响应") from exc
    if int(body.get("errcode", -1)) != 0:
        raise RuntimeError(
            f"钉钉拒绝消息: errcode={body.get('errcode')}, errmsg={body.get('errmsg', 'unknown')}"
        )


def send_markdown_notification(
    message: str,
    *,
    title: str = "股票稳健观察",
    wechat_sender=None,
    timeout_seconds: float = 20.0,
    session: requests.Session | None = None,
) -> list[str]:
    """Send to configured DingTalk and/or WeCom webhooks; return succeeded channels."""
    dingtalk_url = (os.getenv("DINGTALK_WEBHOOK_URL") or "").strip()
    dingtalk_secret = (os.getenv("DINGTALK_SECRET") or "").strip()
    wechat_url = (os.getenv("WECHAT_WEBHOOK_URL") or "").strip()

    if not dingtalk_url and not wechat_url:
        raise RuntimeError("缺少 DINGTALK_WEBHOOK_URL 或 WECHAT_WEBHOOK_URL，无法发送推送")

    sent: list[str] = []
    errors: list[str] = []

    if dingtalk_url:
        try:
            send_dingtalk_markdown(
                dingtalk_url,
                message,
                title=title,
                secret=dingtalk_secret,
                timeout_seconds=timeout_seconds,
                session=session,
            )
            sent.append("钉钉")
        except Exception as exc:
            LOGGER.error("钉钉推送失败: %s", exc)
            errors.append(f"钉钉: {exc}")

    if wechat_url and wechat_sender is not None:
        try:
            wechat_sender(wechat_url, message)
            sent.append("企业微信")
        except Exception as exc:
            LOGGER.error("企业微信推送失败: %s", exc)
            errors.append(f"企业微信: {exc}")

    if not sent:
        raise RuntimeError("全部通知渠道发送失败: " + "; ".join(errors))
    return sent
