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
    """Non-technical context for one stock: news catalysts, fundamentals, risks."""

    catalyst: str = ""
    fundamental: str = ""
    risk_note: str = ""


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
    """Translate the technical metrics into everyday words."""
    reasons: list[str] = []
    if trend_up:
        reasons.append("过去几个月稳步上涨")
    if -0.03 <= dist_short_avg <= 0.03:
        reasons.append("最近回落到近期平均价附近，买入位置不高")
    elif dist_short_avg < -0.03:
        reasons.append("短期小幅回调，但大方向没坏")
    elif dist_short_avg <= 0.05:
        reasons.append("价格略高于近期平均价，涨得不算急")
    if 0 <= return_20d <= 0.12:
        reasons.append(f"近一个月涨了 {return_20d:.0%}，不急不躁")
    if volatility <= calm_volatility:
        reasons.append("股价起伏小，拿着不折腾")
    return reasons[:3]


def plain_valuation_note(
    *,
    pe: float | None = None,
    revenue_growth: float | None = None,
    sector: str = "",
) -> str:
    """Convert PE / growth / sector into a plain-language fundamental note."""
    parts: list[str] = []
    if sector:
        parts.append(f"所属行业：{sector}")
    if _finite(pe) and pe is not None:
        if pe <= 0:
            parts.append("目前还没盈利，波动可能偏大")
        elif pe <= 20:
            parts.append(f"估值便宜（约 {pe:.0f} 倍盈利）")
        elif pe <= 35:
            parts.append(f"估值适中（约 {pe:.0f} 倍盈利）")
        else:
            parts.append(f"估值偏贵（约 {pe:.0f} 倍盈利），别追高")
    if _finite(revenue_growth) and revenue_growth is not None:
        if revenue_growth >= 0.15:
            parts.append(f"营收增长较快（约 +{revenue_growth:.0%}）")
        elif revenue_growth >= 0.03:
            parts.append(f"营收稳步增长（约 +{revenue_growth:.0%}）")
        elif revenue_growth < -0.05:
            parts.append(f"营收近期下滑（约 {revenue_growth:.0%}），需多留意")
    return "；".join(parts)


def _fallback_catalyst_context(
    headlines: Sequence[str],
    fundamental: str,
) -> CatalystContext:
    clean = [h.strip() for h in headlines if h and h.strip()][:2]
    if clean:
        catalyst = "；".join(clean)
    else:
        catalyst = "近期未查到明显大消息，目前主要是走势偏稳"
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
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        keys = (os.getenv("OPENAI_API_KEYS") or "").strip()
        if keys:
            api_key = keys.split(",")[0].strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    model = (os.getenv("OPENAI_MODEL") or "").strip()

    # Fall back directly to DeepSeek if OPENAI_* is not configured.
    if not api_key or not model:
        ds_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if not ds_key:
            ds_keys = (os.getenv("DEEPSEEK_API_KEYS") or "").strip()
            if ds_keys:
                ds_key = ds_keys.split(",")[0].strip()
        if ds_key:
            api_key = ds_key
            base_url = "https://api.deepseek.com/v1"
            model = model or "deepseek-chat"

    if not api_key or not model:
        return fallback

    news_block = "\n".join(f"- {h.strip()}" for h in headlines if h and h.strip()) or "无最新新闻"
    prompt = (
        f"你是给普通稳健投资者写简报的助手。请根据下面关于【{name}】的资料，用最直白的大白话总结，"
        "严禁使用市盈率/均线/量比/EPS/MACD 等专业黑话，只返回严格 JSON：\n"
        '{"catalyst":"一句话说明最近有没有利好或消息催化（35字以内；没有就写近期暂无明显消息催化，以自身走势为主）",'
        '"risk_note":"一句话提醒潜在风险或要注意的事（30字以内；如无明显利空可留空）"}\n\n'
        f"基本面参考：{fundamental or '暂无'}\n"
        f"补充情况：{extra_note or '无'}\n"
        f"近期新闻标题：\n{news_block}"
    )

    client = session or requests.Session()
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
        LOGGER.warning("消息催化大白话总结失败，回退为原标题展示: %s", exc)
    return fallback


def regime_header(regime: MarketRegime) -> list[str]:
    return [
        f"**大盘状态：{regime.emoji} {regime.label}**",
        f"> {regime.advice}",
    ]


def discipline_footer(regime: MarketRegime, *, max_holdings: int = 5) -> list[str]:
    lines = ["", "———"]
    if regime.allow_new_buys:
        lines.append(
            f"📌 每只最多用总资金的 {regime.position_pct}%，最多同时拿 {max_holdings} 只；"
            "跌到止损价一定要卖，涨到目标先卖一半，剩下的从最高点回落 8% 再卖。"
        )
    else:
        lines.append("📌 今天以观望为主，不追涨、不抄底。")
    lines.append(f"🎯 当前环境的收益目标：{regime.annual_goal}")
    lines.append("⚠️ 以上是程序按规则与公开资讯整理的结果，仅供参考，不构成投资建议。")
    return lines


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
    reason_text = "；".join(reasons) or "走势稳健，位置合适"
    lines = [
        f"**{index}. {title}**  推荐度 {stars(score)}",
        f"> 现价 {price_text}",
        f"> 📈 走势：{reason_text}",
    ]
    if context is not None:
        if context.catalyst:
            lines.append(f"> 📰 消息催化：{context.catalyst}")
        if context.fundamental:
            lines.append(f"> 🏢 基本面：{context.fundamental}")
        if context.risk_note:
            lines.append(f"> ⚠️ 注意点：{context.risk_note}")
    lines.extend(
        [
            f"> ✅ 买入：不超过 {money}{plan.buy_max:.2f}",
            f"> 🛑 止损：跌到 {money}{plan.stop:.2f}（约 {plan.stop_pct:.0%}）就卖",
            f"> 💰 止盈：涨到 {money}{plan.target:.2f}（约 +{plan.target_pct:.0%}）先卖一半",
            "",
        ]
    )
    return lines


def format_intraday_alert_lines(alerts: Sequence[IntradayAlert]) -> list[str]:
    """Render concise plain-language intraday anomaly alerts."""
    if not alerts:
        return []
    lines = ["### ⚡ 盘中异动提醒（值得留意）", ""]
    for idx, alert in enumerate(alerts, start=1):
        tag = " `自选`" if alert.is_watchlist else ""
        lines.extend(
            [
                f"**{idx}. {alert.title}**{tag}｜**{alert.alert_type}**",
                f"> 现价 {alert.price_text}｜{alert.detail}",
            ]
        )
        if alert.context.catalyst:
            lines.append(f"> 📰 相关消息：{alert.context.catalyst}")
        if alert.context.risk_note:
            lines.append(f"> ⚠️ 注意点：{alert.context.risk_note}")
        lines.append(f"> 👉 建议：{alert.action_hint}")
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
