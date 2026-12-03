#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Steady (稳健) A-share watchlist opportunity & intraday anomaly scan.

Features:
* Broad A-share "weather" switch (CSI 300 ETF / index) with flexible targets.
* Hard gates against chasing highs and catching falling knives.
* Non-technical enrichment (news catalysts + valuation + risk notes) in plain
  Chinese for the final 2–3 picks and intraday anomalies.
* Intraday anomaly alerts (sharp drop / sharp surge / volume spike) with
  per-day deduplication so quiet days never spam.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider import DataFetcherManager
from data_provider.base import normalize_stock_code
from scripts.steady_strategy import (
    CatalystContext,
    IntradayAlert,
    MarketRegime,
    REGIME_UNKNOWN,
    TradePlan,
    build_history_and_control_note,
    build_trade_plan,
    classify_regime,
    discipline_footer,
    format_intraday_alert_lines,
    format_pick_lines,
    plain_reasons,
    plain_valuation_note,
    regime_header,
    send_markdown_notification,
    summarize_catalyst_plain,
)


LOGGER = logging.getLogger("a_market_scan")
SHANGHAI = ZoneInfo("Asia/Shanghai")
_CODE_SPLIT_RE = re.compile(r"[,，;；\s]+")
MARKET_PROXY_CODES = ("510300", "000300", "000001")
WEAK_ALERT_KEY = "__MARKET_WEAK__"
ALERT_KEY_PREFIX = "__ALERT__"


@dataclass(frozen=True)
class Opportunity:
    code: str
    name: str
    score: int
    price: float
    ma20: float
    support: float
    change_pct: float | None
    return_5d: float
    return_20d: float
    drawdown_60d: float
    volatility_20d: float
    volume_ratio: float | None
    source: str
    reasons: tuple[str, ...]
    pe_ratio: float | None = None
    context: CatalystContext = CatalystContext()


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        LOGGER.warning("%s=%r 无效，回退为 %d", name, raw, default)
        value = default
    return max(minimum, value)


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.getenv(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        LOGGER.warning("%s=%r 无效，回退为 %s", name, raw, default)
        value = default
    return max(minimum, value)


def parse_stock_list(raw: str | None) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for item in _CODE_SPLIT_RE.split(raw or ""):
        code = normalize_stock_code(item)
        if code.isdigit() and len(code) == 6 and code not in seen:
            seen.add(code)
            values.append(code)
    return values


def _numeric_series(frame: pd.DataFrame, field: str) -> pd.Series:
    matching = next(
        (column for column in frame.columns if str(column).lower() == field.lower()),
        None,
    )
    if matching is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[matching], errors="coerce").dropna()


def _finite(value: float) -> bool:
    return math.isfinite(float(value))


def fetch_market_regime(manager: DataFetcherManager) -> MarketRegime:
    """Detect A-share broad market weather using a broad ETF/index proxy."""
    for proxy in MARKET_PROXY_CODES:
        try:
            daily, _ = manager.get_daily_data(proxy, days=120)
            closes = (
                _numeric_series(daily, "close")
                if daily is not None and not daily.empty
                else pd.Series(dtype=float)
            )
            regime = classify_regime(closes)
            if regime.level != "unknown":
                LOGGER.info("A股大盘状态参考 %s：%s", proxy, regime.label)
                return regime
        except Exception as exc:
            LOGGER.warning("获取大盘参考 %s 失败: %s", proxy, exc)
    return REGIME_UNKNOWN


def detect_intraday_alert(
    code: str,
    name: str,
    quote: Any,
    *,
    move_threshold_pct: float = 4.5,
    volume_ratio_threshold: float = 2.2,
) -> IntradayAlert | None:
    """Detect notable intraday anomalies (sharp drop / surge / volume spike)."""
    if quote is None:
        return None
    price_raw = getattr(quote, "price", None)
    change_raw = getattr(quote, "change_pct", None)
    ratio_raw = getattr(quote, "volume_ratio", None)
    if price_raw in (None, 0) or change_raw is None:
        return None
    try:
        price = float(price_raw)
        change_pct = float(change_raw)
        volume_ratio = float(ratio_raw) if ratio_raw is not None else None
    except (TypeError, ValueError):
        return None
    if not (_finite(price) and _finite(change_pct)):
        return None

    display_name = (getattr(quote, "name", "") or "").strip() or (name or "").strip() or code
    title = f"{display_name}（{code}）"
    price_text = f"¥{price:.2f}（{change_pct:+.1f}%）"

    if change_pct <= -move_threshold_pct:
        return IntradayAlert(
            symbol=code,
            title=title,
            alert_type="急跌预警",
            price_text=price_text,
            detail=f"跌{change_pct:.1f}%",
            action_hint="查利空；破止损必卖，不抄底",
            is_watchlist=True,
        )
    if change_pct >= move_threshold_pct:
        return IntradayAlert(
            symbol=code,
            title=title,
            alert_type="急涨异动",
            price_text=price_text,
            detail=f"涨{change_pct:+.1f}%",
            action_hint="未持不追高；已持可分批止盈",
            is_watchlist=True,
        )
    if (
        volume_ratio is not None
        and _finite(volume_ratio)
        and volume_ratio >= volume_ratio_threshold
        and abs(change_pct) >= 2.0
    ):
        return IntradayAlert(
            symbol=code,
            title=title,
            alert_type="放量异动",
            price_text=price_text,
            detail=f"量比{volume_ratio:.1f}x",
            action_hint="资金活跃，先看催化再定",
            is_watchlist=True,
        )
    return None


def score_stock(
    code: str,
    name: str,
    daily: pd.DataFrame,
    quote: Any,
    *,
    source: str,
) -> Opportunity | None:
    """Build a 0–100 steady score that refuses chasing highs and falling knives."""
    if daily is None or daily.empty:
        return None
    closes = _numeric_series(daily, "close")
    if len(closes) < 65:
        return None

    historical_price = float(closes.iloc[-1])
    quote_price = getattr(quote, "price", None) if quote is not None else None
    price = float(quote_price) if quote_price not in (None, 0) else historical_price
    if not _finite(price) or price <= 0:
        return None

    ma20 = float(closes.tail(20).mean())
    ma60 = float(closes.tail(60).mean())
    return_5d = price / float(closes.iloc[-6]) - 1.0
    return_20d = price / float(closes.iloc[-21]) - 1.0
    drawdown_60d = price / float(closes.tail(60).max()) - 1.0
    daily_returns = closes.pct_change().dropna().tail(20)
    volatility_20d = (
        float(daily_returns.std(ddof=0) * math.sqrt(252))
        if len(daily_returns) >= 10
        else 0.35
    )
    dist_ma20 = price / ma20 - 1.0
    support = float(closes.tail(20).min())

    if not all(
        _finite(value)
        for value in (ma20, ma60, return_5d, return_20d, drawdown_60d, volatility_20d, support)
    ):
        return None

    change_raw = getattr(quote, "change_pct", None) if quote is not None else None
    volume_ratio_raw = getattr(quote, "volume_ratio", None) if quote is not None else None
    pe_raw = getattr(quote, "pe_ratio", None) if quote is not None else None
    change_pct = float(change_raw) if change_raw is not None and _finite(change_raw) else None
    volume_ratio = (
        float(volume_ratio_raw)
        if volume_ratio_raw is not None and _finite(volume_ratio_raw)
        else None
    )
    pe_ratio = float(pe_raw) if pe_raw is not None and _finite(pe_raw) else None

    # Hard gates: no falling knives (不盲目抄底), no chasing highs (不追高),
    # no wild volatility, no intraday plunge buys, and no loss-making / extreme-PE stocks.
    if price < ma60:
        return None
    if dist_ma20 > 0.06 or return_5d > 0.08 or return_20d > 0.22:
        return None
    if return_20d < -0.08:
        return None
    if volatility_20d > 0.55:
        return None
    if change_pct is not None and (change_pct > 5.0 or change_pct < -3.0):
        return None
    if pe_ratio is not None and (pe_ratio <= 0 or pe_ratio > 80.0):
        return None

    # 4 clean, non-overlapping dimensions (total 100 pts):
    # 1) Trend (30), 2) Position near MA20 (30), 3) Gentle momentum (20), 4) Calmness & volume (20)
    score = 0
    if ma20 > ma60:
        score += 20
    if price >= ma20:
        score += 10

    if -0.03 <= dist_ma20 <= 0.03:
        score += 30
    elif -0.05 <= dist_ma20 < -0.03 or 0.03 < dist_ma20 <= 0.06:
        score += 18

    if 0.0 <= return_20d <= 0.12:
        score += 12
    elif 0.12 < return_20d <= 0.20 or -0.05 <= return_20d < 0.0:
        score += 6

    if -0.02 <= return_5d <= 0.05:
        score += 8
    elif -0.05 <= return_5d < -0.02 or 0.05 < return_5d <= 0.08:
        score += 4

    if volatility_20d <= 0.30:
        score += 15
    elif volatility_20d <= 0.45:
        score += 10
    elif volatility_20d <= 0.55:
        score += 5

    if volume_ratio is not None and 1.0 <= volume_ratio <= 2.5:
        score += 5

    reasons = plain_reasons(
        trend_up=(ma20 > ma60 and price >= ma60),
        dist_short_avg=dist_ma20,
        return_20d=return_20d,
        volatility=volatility_20d,
        calm_volatility=0.35,
    )

    display_name = (name or "").strip() or code
    quote_name = (getattr(quote, "name", "") or "").strip() if quote is not None else ""
    if quote_name:
        display_name = quote_name
    quote_source = getattr(getattr(quote, "source", None), "value", None)
    combined_source = f"{source}+{quote_source}" if quote_source else source

    return Opportunity(
        code=code,
        name=display_name,
        score=max(0, min(100, score)),
        price=price,
        ma20=ma20,
        support=support,
        change_pct=change_pct,
        return_5d=return_5d,
        return_20d=return_20d,
        drawdown_60d=drawdown_60d,
        volatility_20d=volatility_20d,
        volume_ratio=volume_ratio,
        source=combined_source,
        reasons=tuple(reasons),
        pe_ratio=pe_ratio,
    )


def fetch_a_stock_headlines(code: str, name: str, *, max_results: int = 4) -> list[str]:
    """Fetch recent news headlines via the repo's SearchService (best-effort)."""
    try:
        from src.search_service import get_search_service

        service = get_search_service()
        response = service.search_stock_news(code, name, max_results=max_results)
        results = getattr(response, "results", None) or []
        headlines: list[str] = []
        for item in results:
            title = (getattr(item, "title", "") or "").strip()
            snippet = (getattr(item, "snippet", "") or "").strip()
            if title:
                headlines.append(f"{title}（{snippet[:60]}）" if snippet else title)
        return headlines[:max_results]
    except Exception as exc:
        LOGGER.warning("获取 %s(%s) 新闻失败，跳过消息面补充: %s", name, code, exc)
        return []


def enrich_opportunity_context(
    item: Opportunity,
    *,
    daily: pd.DataFrame | None = None,
    state: Mapping[str, Any] | None = None,
    market_date: str = "",
) -> Opportunity:
    headlines = fetch_a_stock_headlines(item.code, item.name)
    fundamental = plain_valuation_note(pe=item.pe_ratio)
    context = summarize_catalyst_plain(
        name=f"{item.name}({item.code})",
        headlines=headlines,
        fundamental=fundamental,
    )
    history_note = build_history_and_control_note(
        daily,
        current_price=item.price,
        state=state,
        symbol=item.code,
        today=market_date,
        money="¥",
    )
    return replace(item, context=replace(context, history_note=history_note))


def enrich_alert_context(
    alert: IntradayAlert,
    *,
    daily: pd.DataFrame | None = None,
    state: Mapping[str, Any] | None = None,
    market_date: str = "",
) -> IntradayAlert:
    clean_name = alert.title.split("（", 1)[0]
    headlines = fetch_a_stock_headlines(alert.symbol, clean_name)
    context = summarize_catalyst_plain(
        name=alert.title,
        headlines=headlines,
        extra_note=f"{alert.alert_type}：{alert.detail}",
    )
    current_price = 0.0
    if daily is not None and not daily.empty:
        closes = _numeric_series(daily, "close")
        if not closes.empty:
            current_price = float(closes.iloc[-1])
    history_note = build_history_and_control_note(
        daily,
        current_price=current_price,
        state=state,
        symbol=alert.symbol,
        today=market_date,
        money="¥",
    )
    return replace(alert, context=replace(context, history_note=history_note))


def analyze_one(
    manager: DataFetcherManager,
    code: str,
    *,
    move_threshold_pct: float,
    volume_ratio_threshold: float,
) -> tuple[str, pd.DataFrame | None, Opportunity | None, IntradayAlert | None]:
    try:
        daily, source = manager.get_daily_data(code, days=260)
        quote = manager.get_realtime_quote(code, log_final_failure=False)
        name = manager.get_stock_name(code, allow_realtime=False) or code
        opportunity = score_stock(code, name, daily, quote, source=source)
        alert = detect_intraday_alert(
            code,
            name,
            quote,
            move_threshold_pct=move_threshold_pct,
            volume_ratio_threshold=volume_ratio_threshold,
        )
        return code, daily, opportunity, alert
    except Exception as exc:
        LOGGER.warning("%s 扫描失败，跳过本轮候选: %s", code, exc)
        return code, None, None, None


def scan_watchlist(
    codes: Sequence[str],
    *,
    max_workers: int,
    score_threshold: int,
    max_candidates: int,
    move_threshold_pct: float = 4.5,
    volume_ratio_threshold: float = 2.2,
    manager: DataFetcherManager | None = None,
) -> tuple[list[Opportunity], list[IntradayAlert], dict[str, pd.DataFrame], int]:
    fetcher = manager or DataFetcherManager()
    scored: list[Opportunity] = []
    alerts: list[IntradayAlert] = []
    daily_map: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                analyze_one,
                fetcher,
                code,
                move_threshold_pct=move_threshold_pct,
                volume_ratio_threshold=volume_ratio_threshold,
            ): code
            for code in codes
        }
        for future in as_completed(futures):
            code, daily, opportunity, alert = future.result()
            if daily is not None and not daily.empty:
                daily_map[code] = daily
            if opportunity is not None:
                scored.append(opportunity)
            if alert is not None:
                alerts.append(alert)
    candidates = [item for item in scored if item.score >= score_threshold]
    candidates.sort(key=lambda item: (item.score, -item.volatility_20d), reverse=True)
    priority = {"急跌预警": 0, "急涨异动": 1, "放量异动": 2}
    alerts.sort(key=lambda item: priority.get(item.alert_type, 9))
    return candidates[:max_candidates], alerts[:3], daily_map, len(scored)


def load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("A股监控状态文件不可读，将从空状态开始: %s", exc)
    return {"version": 1, "alerts": {}}


def save_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def prune_state(state: dict[str, Any], *, keep_dates: int = 14) -> None:
    alerts = state.setdefault("alerts", {})
    if not isinstance(alerts, dict):
        state["alerts"] = {}
        return
    for old_date in sorted(alerts)[:-keep_dates]:
        alerts.pop(old_date, None)


def build_message(
    candidates: Sequence[Opportunity],
    *,
    now_cn: datetime,
    watchlist_count: int,
    scored_count: int,
    regime: MarketRegime = REGIME_UNKNOWN,
    alerts: Sequence[IntradayAlert] = (),
    intraday: bool = False,
) -> str:
    del scored_count
    header_title = (
        f"### ⚡ A股盘中异动｜{now_cn:%m-%d %H:%M}"
        if intraday
        else f"### 📊 A股稳健观察｜{now_cn:%m-%d %H:%M}"
    )
    lines = [
        header_title,
        *regime_header(regime),
        "",
    ]

    if alerts:
        lines.extend(format_intraday_alert_lines(alerts))

    if not regime.allow_new_buys:
        if not alerts:
            lines.append("- **结论**：大盘偏弱，暂停新买。")
    elif candidates:
        lines.append(f"**✅ 稳健候选（{len(candidates)}/{watchlist_count}只）**")
        for index, item in enumerate(candidates, start=1):
            plan: TradePlan = build_trade_plan(item.price, item.ma20, item.support, regime)
            change = f" ({item.change_pct:+.1f}%)" if item.change_pct is not None else ""
            lines.extend(
                format_pick_lines(
                    index=index,
                    title=f"{item.name}（{item.code}）",
                    score=item.score,
                    price_text=f"¥{item.price:.2f}{change}",
                    reasons=item.reasons,
                    plan=plan,
                    money="¥",
                    context=item.context,
                )
            )
    elif not alerts:
        lines.append(f"- **结论**：自选{watchlist_count}只暂无稳健买点，继续观望。")

    lines.append("")
    lines.extend(discipline_footer(regime))
    return "\n".join(lines)


def _truncate_utf8(text: str, max_bytes: int = 3900) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "\n> 内容较长，已截断。".encode("utf-8")
    return encoded[: max_bytes - len(suffix)].decode("utf-8", errors="ignore") + suffix.decode("utf-8")


def send_wechat_markdown(webhook_url: str, message: str) -> None:
    parsed = urlparse(webhook_url)
    if parsed.scheme != "https" or parsed.hostname != "qyapi.weixin.qq.com":
        raise ValueError("WECHAT_WEBHOOK_URL 必须是企业微信 qyapi.weixin.qq.com 的 HTTPS 地址")
    response = requests.post(
        webhook_url,
        json={"msgtype": "markdown", "markdown": {"content": _truncate_utf8(message)}},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if int(payload.get("errcode", -1)) != 0:
        raise RuntimeError(
            f"企业微信拒绝消息: errcode={payload.get('errcode')}, "
            f"errmsg={payload.get('errmsg', 'unknown')}"
        )


def is_a_market_open(now: datetime) -> bool:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    try:
        import exchange_calendars as xcals

        calendar = xcals.get_calendar("XSHG")
        minute = pd.Timestamp(now.astimezone(timezone.utc)).floor("min")
        return bool(calendar.is_open_on_minute(minute))
    except Exception as exc:
        LOGGER.warning("交易日历不可用，使用工作日和时段回退判断: %s", exc)
        now_cn = now.astimezone(SHANGHAI)
        minute_of_day = now_cn.hour * 60 + now_cn.minute
        in_session = (
            9 * 60 + 30 <= minute_of_day < 11 * 60 + 30
            or 13 * 60 <= minute_of_day < 15 * 60
        )
        return now_cn.weekday() < 5 and in_session


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A股自选池稳健机会与盘中异动扫描")
    parser.add_argument("--dry-run", action="store_true", help="只打印候选，不发送企业微信")
    parser.add_argument("--force", action="store_true", help="跳过 A 股交易时段检查")
    parser.add_argument(
        "--intraday",
        action="store_true",
        help="盘中巡检模式（按日去重，仅在出现新稳健机会或盘中异动时推送）",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    now = datetime.now(timezone.utc)
    now_cn = now.astimezone(SHANGHAI)
    if not args.force and not is_a_market_open(now):
        LOGGER.info("当前不是 A 股交易时段，本轮安全跳过")
        return 0

    stock_list = parse_stock_list(
        os.getenv("A_SHARE_WATCHLIST") or os.getenv("STOCK_LIST_CONFIG") or os.getenv("STOCK_LIST")
    )
    if not stock_list:
        raise RuntimeError("缺少 A_SHARE_WATCHLIST/STOCK_LIST，无法扫描 A 股自选")

    state_dir = Path(os.getenv("A_SCAN_STATE_DIR", "data/a_market_monitor"))
    state_path = state_dir / "state.json"
    state = load_state(state_path)
    market_date = now_cn.date().isoformat()
    prune_state(state)
    already_sent = state.get("alerts", {}).get(market_date, {})
    if not isinstance(already_sent, dict):
        already_sent = {}

    manager = DataFetcherManager()
    regime = fetch_market_regime(manager)

    max_workers = _env_int("A_SCAN_MAX_WORKERS", 2, minimum=1)
    base_threshold = _env_int("A_SCAN_SCORE_THRESHOLD", 72, minimum=1)
    max_candidates = _env_int("A_SCAN_MAX_CANDIDATES", 3, minimum=1)
    move_threshold = _env_float("A_ALERT_MOVE_PCT", 4.5, minimum=1.0)
    vol_threshold = _env_float("A_ALERT_VOLUME_RATIO", 2.2, minimum=1.2)

    effective_threshold = min(95, base_threshold + regime.threshold_bonus)
    effective_limit = min(max_candidates, regime.max_picks) if regime.allow_new_buys else 0

    raw_candidates, raw_alerts, daily_map, scored_count = scan_watchlist(
        stock_list,
        max_workers=max_workers,
        score_threshold=effective_threshold,
        max_candidates=max(effective_limit, 1),
        move_threshold_pct=move_threshold,
        volume_ratio_threshold=vol_threshold,
        manager=manager,
    )
    candidates = raw_candidates[:effective_limit] if regime.allow_new_buys else []
    alerts = raw_alerts

    if args.intraday:
        candidates = [item for item in candidates if item.code not in already_sent]
        alerts = [
            item
            for item in alerts
            if f"{ALERT_KEY_PREFIX}{item.symbol}" not in already_sent
        ]
        if not candidates and not alerts:
            LOGGER.info("A股盘中巡检无新异动、无新稳健候选，保持静默")
            save_state(state_path, state)
            return 0
    else:
        if not regime.allow_new_buys and not alerts:
            if WEAK_ALERT_KEY in already_sent and not args.dry_run:
                LOGGER.info("今日已发送过 A 股大盘防守提醒，跳过重复推送")
                return 0
        elif not candidates and not alerts:
            LOGGER.info(
                "本轮没有达到阈值的 A 股稳健候选或异动（自选=%d，数据有效=%d，阈值=%d）",
                len(stock_list),
                scored_count,
                effective_threshold,
            )
            return 0

    enriched_candidates = [
        enrich_opportunity_context(
            item,
            daily=daily_map.get(item.code),
            state=state,
            market_date=market_date,
        )
        for item in candidates
    ]
    enriched_alerts = [
        enrich_alert_context(
            item,
            daily=daily_map.get(item.symbol),
            state=state,
            market_date=market_date,
        )
        for item in alerts
    ]

    message = build_message(
        enriched_candidates,
        now_cn=now_cn,
        watchlist_count=len(stock_list),
        scored_count=scored_count,
        regime=regime,
        alerts=enriched_alerts,
        intraday=args.intraday,
    )
    if args.dry_run:
        print(message)
        return 0

    title = "A股盘中异动与机会" if args.intraday else "A股今日稳健观察"
    channels = send_markdown_notification(
        message,
        title=title,
        wechat_sender=send_wechat_markdown,
    )

    day_alerts = state.setdefault("alerts", {}).setdefault(market_date, {})
    sent_at = now.isoformat()
    for item in enriched_candidates:
        day_alerts[item.code] = {"sent_at": sent_at, "score": item.score, "price": item.price}
    for alert in enriched_alerts:
        day_alerts[f"{ALERT_KEY_PREFIX}{alert.symbol}"] = {
            "sent_at": sent_at,
            "type": alert.alert_type,
        }
    if not regime.allow_new_buys and not enriched_alerts:
        day_alerts[WEAK_ALERT_KEY] = {"sent_at": sent_at, "regime": regime.level}
    save_state(state_path, state)
    LOGGER.info(
        "%s推送成功：候选=%d，异动=%d",
        "/".join(channels),
        len(enriched_candidates),
        len(enriched_alerts),
    )
    return 0


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        return run(_build_parser().parse_args())
    except Exception as exc:
        LOGGER.error("A股机会与异动扫描失败: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
