#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight A-share watchlist opportunity scan for the market open.

The scan is deterministic and does not call an LLM.  It evaluates only the
configured A-share watchlist, then sends a WeCom message when at least one
symbol reaches the research-candidate threshold.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider import DataFetcherManager
from data_provider.base import normalize_stock_code


LOGGER = logging.getLogger("a_market_scan")
SHANGHAI = ZoneInfo("Asia/Shanghai")
_CODE_SPLIT_RE = re.compile(r"[,，;；\s]+")


@dataclass(frozen=True)
class Opportunity:
    code: str
    name: str
    score: int
    price: float
    change_pct: float | None
    return_5d: float
    return_20d: float
    drawdown_60d: float
    volume_ratio: float | None
    source: str
    reasons: tuple[str, ...]


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        LOGGER.warning("%s=%r 无效，回退为 %d", name, raw, default)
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


def score_stock(
    code: str,
    name: str,
    daily: pd.DataFrame,
    quote: Any,
    *,
    source: str,
) -> Opportunity | None:
    """Build a transparent 0–100 research score from daily and live data."""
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
    if not all(_finite(value) for value in (ma20, ma60, return_5d, return_20d, drawdown_60d)):
        return None

    change_raw = getattr(quote, "change_pct", None) if quote is not None else None
    volume_ratio_raw = getattr(quote, "volume_ratio", None) if quote is not None else None
    change_pct = float(change_raw) if change_raw is not None and _finite(change_raw) else None
    volume_ratio = (
        float(volume_ratio_raw)
        if volume_ratio_raw is not None and _finite(volume_ratio_raw)
        else None
    )

    score = 0
    reasons: list[str] = []
    if price > ma20:
        score += 18
        reasons.append("价格位于20日均线上方")
    if ma20 > ma60:
        score += 15
        reasons.append("中期均线保持向上")
    if 0 <= return_20d <= 0.20:
        score += 15
        reasons.append(f"20日动量适中（{return_20d:+.1%}）")
    elif -0.05 <= return_20d < 0:
        score += 7
    if -0.03 <= return_5d <= 0.08:
        score += 10
    elif -0.06 <= return_5d < -0.03 or 0.08 < return_5d <= 0.15:
        score += 5
    if -0.18 <= drawdown_60d <= -0.02:
        score += 12
        reasons.append(f"距60日高点回撤{abs(drawdown_60d):.1%}")
    elif drawdown_60d > -0.02:
        score += 7
    if change_pct is not None:
        if -2.0 <= change_pct <= 5.0:
            score += 10
        elif 5.0 < change_pct <= 7.5:
            score += 5
        elif change_pct > 8.0:
            score -= 15
            reasons.append("开盘涨幅偏大，注意追高风险")
    if volume_ratio is not None:
        if 1.0 <= volume_ratio <= 3.5:
            score += 10
            reasons.append(f"量比 {volume_ratio:.2f}")
        elif 0.7 <= volume_ratio < 1.0:
            score += 4
    if return_20d > 0.30:
        score -= 10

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
        change_pct=change_pct,
        return_5d=return_5d,
        return_20d=return_20d,
        drawdown_60d=drawdown_60d,
        volume_ratio=volume_ratio,
        source=combined_source,
        reasons=tuple(reasons[:4]),
    )


def analyze_one(manager: DataFetcherManager, code: str) -> Opportunity | None:
    try:
        daily, source = manager.get_daily_data(code, days=260)
        quote = manager.get_realtime_quote(code, log_final_failure=False)
        name = manager.get_stock_name(code, allow_realtime=False) or code
        return score_stock(code, name, daily, quote, source=source)
    except Exception as exc:
        LOGGER.warning("%s 扫描失败，跳过本轮候选: %s", code, exc)
        return None


def scan_watchlist(
    codes: Sequence[str],
    *,
    max_workers: int,
    score_threshold: int,
    max_candidates: int,
) -> tuple[list[Opportunity], int]:
    manager = DataFetcherManager()
    scored: list[Opportunity] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(analyze_one, manager, code): code for code in codes}
        for future in as_completed(futures):
            opportunity = future.result()
            if opportunity is not None:
                scored.append(opportunity)
    candidates = [item for item in scored if item.score >= score_threshold]
    candidates.sort(key=lambda item: (item.score, item.return_20d), reverse=True)
    return candidates[:max_candidates], len(scored)


def build_message(
    candidates: Sequence[Opportunity],
    *,
    now_cn: datetime,
    watchlist_count: int,
    scored_count: int,
) -> str:
    lines = [
        "# 🔎 A股开盘机会观察",
        f"> 北京时间：{now_cn:%Y-%m-%d %H:%M}",
        f"> 自选 {watchlist_count} 只，数据有效 {scored_count} 只；仅展示达到阈值的研究候选",
        "",
    ]
    for index, item in enumerate(candidates, start=1):
        change = f"{item.change_pct:+.2f}%" if item.change_pct is not None else "暂无"
        ratio = f"{item.volume_ratio:.2f}" if item.volume_ratio is not None else "暂无"
        reasons = "；".join(item.reasons) or "趋势与动量综合达到阈值"
        lines.extend(
            [
                f"**{index}. {item.name}（{item.code}）**｜评分 **{item.score}/100**",
                (
                    f"> 价格 {item.price:.2f}｜开盘涨跌 {change}｜"
                    f"5日 {item.return_5d:+.1%}｜20日 {item.return_20d:+.1%}"
                ),
                f"> 距60日高点 {item.drawdown_60d:.1%}｜量比 {ratio}",
                f"> 观察理由：{reasons}",
                f"> 数据源：{item.source}",
                "",
            ]
        )
    lines.append(
        "> ⚠️ 这是自选池内的规则筛选结果，只用于进一步研究，不是买入建议或收益保证。"
    )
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
    parser = argparse.ArgumentParser(description="A股自选池开盘机会扫描")
    parser.add_argument("--dry-run", action="store_true", help="只打印候选，不发送企业微信")
    parser.add_argument("--force", action="store_true", help="跳过 A 股交易时段检查")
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

    max_workers = _env_int("A_SCAN_MAX_WORKERS", 2, minimum=1)
    score_threshold = _env_int("A_SCAN_SCORE_THRESHOLD", 65, minimum=1)
    max_candidates = _env_int("A_SCAN_MAX_CANDIDATES", 5, minimum=1)
    candidates, scored_count = scan_watchlist(
        stock_list,
        max_workers=max_workers,
        score_threshold=score_threshold,
        max_candidates=max_candidates,
    )
    if not candidates:
        LOGGER.info(
            "本轮没有达到阈值的 A 股候选（自选=%d，数据有效=%d，阈值=%d）",
            len(stock_list),
            scored_count,
            score_threshold,
        )
        return 0

    message = build_message(
        candidates,
        now_cn=now_cn,
        watchlist_count=len(stock_list),
        scored_count=scored_count,
    )
    if args.dry_run:
        print(message)
        return 0
    webhook_url = os.getenv("WECHAT_WEBHOOK_URL", "").strip()
    if not webhook_url:
        raise RuntimeError("缺少 WECHAT_WEBHOOK_URL，无法发送企业微信")
    send_wechat_markdown(webhook_url, message)
    LOGGER.info("企业微信推送成功：%s", ", ".join(item.code for item in candidates))
    return 0


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        return run(_build_parser().parse_args())
    except Exception as exc:
        LOGGER.error("A股开盘机会扫描失败: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
