#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hourly US equity research-candidate scanner.

The scanner is intentionally deterministic: it ranks the current S&P 100
universe plus an optional watchlist using trend, momentum, liquidity and
volatility signals.  It does not place orders and its output is not investment
advice.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests


LOGGER = logging.getLogger("us_market_scan")
NEW_YORK = ZoneInfo("America/New_York")
OEF_HOLDINGS_URL = (
    "https://www.ishares.com/us/products/239723/"
    "ishares-s-p-100-etf/latest-holdings.csv"
)

# Snapshot of OEF equity holdings, retained only as a network-failure fallback.
# The normal path refreshes the list from iShares on every run.
SP100_FALLBACK = (
    "AAPL,NVDA,MSFT,AMZN,GOOGL,AVGO,GOOG,META,LLY,BRKB,JPM,TSLA,MU,AMD,"
    "XOM,JNJ,V,WMT,ABBV,MA,CSCO,COST,BAC,INTC,UNH,GE,CAT,CVX,AMAT,KO,"
    "PG,HD,MRK,LRCX,NFLX,PM,RTX,GS,PLTR,WFC,TXN,MS,GEV,LIN,C,TMO,IBM,"
    "AMGN,ORCL,VZ,PEP,MCD,ABT,NEE,AXP,UNP,DIS,SCHW,BA,T,GILD,QCOM,BKNG,"
    "BLK,CRM,DE,UBER,COP,PFE,CVS,COF,BMY,ISRG,MO,DHR,LOW,NOW,SBUX,LMT,"
    "MDT,SO,ACN,ADBE,BNY,DUK,USB,GD,MMM,INTU,CMCSA,TMUS,AMT,MDLZ,EMR,"
    "GM,UPS,SPG,CL,FDX,HONA,NKE"
).split(",")

_TICKER_SPLIT_RE = re.compile(r"[,，;；\s]+")
_VALID_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.-]{0,11}$")
_TICKER_ALIASES = {
    "BRKB": "BRK-B",
    "BRK.B": "BRK-B",
    "BRK/B": "BRK-B",
    "BFB": "BF-B",
    "BF.B": "BF-B",
    "BF/B": "BF-B",
}


@dataclass(frozen=True)
class Candidate:
    ticker: str
    score: int
    price: float
    return_5d: float
    return_20d: float
    drawdown_52w: float
    volatility_20d: float
    median_dollar_volume_20d: float
    is_watchlist: bool
    reasons: tuple[str, ...]


def _env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.getenv(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        LOGGER.warning("%s=%r 无效，回退为 %s", name, raw, default)
        value = default
    if minimum is not None:
        value = max(minimum, value)
    return value


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        LOGGER.warning("%s=%r 无效，回退为 %s", name, raw, default)
        value = default
    return max(minimum, value)


def normalize_ticker(raw: Any) -> str | None:
    """Normalize common US ticker shapes to the Yahoo Finance form."""
    ticker = str(raw or "").strip().upper().lstrip("$")
    if not ticker:
        return None
    if ticker.startswith("US."):
        ticker = ticker[3:]
    if ":" in ticker:
        ticker = ticker.rsplit(":", 1)[-1]
    ticker = _TICKER_ALIASES.get(ticker, ticker)
    if not _VALID_TICKER_RE.fullmatch(ticker):
        LOGGER.warning("忽略无法识别的美股代码: %r", raw)
        return None
    return ticker


def parse_watchlist(raw: str | None) -> list[str]:
    """Parse a comma/space/semicolon separated watchlist without duplicates."""
    values: list[str] = []
    seen: set[str] = set()
    for part in _TICKER_SPLIT_RE.split(raw or ""):
        ticker = normalize_ticker(part)
        if ticker and ticker not in seen:
            seen.add(ticker)
            values.append(ticker)
    return values


def _parse_ishares_holdings_csv(content: str) -> list[str]:
    lines = content.lstrip("\ufeff").splitlines()
    header_index = next(
        (idx for idx, line in enumerate(lines) if line.startswith("Ticker,Name,Sector,")),
        None,
    )
    if header_index is None:
        raise ValueError("iShares holdings CSV header was not found")

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_index:])))
    tickers: list[str] = []
    for row in reader:
        if (row.get("Asset Class") or "").strip() != "Equity":
            continue
        ticker = normalize_ticker(row.get("Ticker"))
        if ticker and ticker not in tickers:
            tickers.append(ticker)
    if len(tickers) < 90:
        raise ValueError(f"iShares holdings count is unexpectedly low: {len(tickers)}")
    return tickers


def load_sp100_tickers(
    *,
    url: str = OEF_HOLDINGS_URL,
    timeout_seconds: float = 20.0,
    session: requests.Session | None = None,
) -> tuple[list[str], str]:
    """Load the current OEF/S&P 100 equity holdings with a static fallback."""
    client = session or requests.Session()
    try:
        response = client.get(
            url,
            timeout=timeout_seconds,
            headers={"User-Agent": "daily-stock-analysis-us-monitor/1.0"},
        )
        response.raise_for_status()
        return _parse_ishares_holdings_csv(response.text), "iShares OEF 最新持仓"
    except (requests.RequestException, ValueError) as exc:
        LOGGER.warning("S&P 100 官方名单读取失败，使用内置回退名单: %s", exc)
        fallback = [ticker for item in SP100_FALLBACK if (ticker := normalize_ticker(item))]
        return fallback, "内置回退名单"


def build_universe(sp100: Sequence[str], watchlist: Sequence[str]) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for raw in (*sp100, *watchlist):
        ticker = normalize_ticker(raw)
        if ticker and ticker not in seen:
            seen.add(ticker)
            values.append(ticker)
    return values


def _extract_ticker_frame(
    downloaded: pd.DataFrame,
    ticker: str,
    *,
    single_ticker: bool,
) -> pd.DataFrame:
    if downloaded is None or downloaded.empty:
        return pd.DataFrame()

    frame: pd.DataFrame
    if isinstance(downloaded.columns, pd.MultiIndex):
        level_zero = set(map(str, downloaded.columns.get_level_values(0)))
        level_one = set(map(str, downloaded.columns.get_level_values(1)))
        if ticker in level_zero:
            frame = downloaded[ticker].copy()
        elif ticker in level_one:
            frame = downloaded.xs(ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    elif single_ticker:
        frame = downloaded.copy()
    else:
        return pd.DataFrame()

    if "Close" not in frame.columns:
        return pd.DataFrame()
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
    if "Volume" in frame.columns:
        frame["Volume"] = pd.to_numeric(frame["Volume"], errors="coerce")
    return frame.dropna(subset=["Close"])


def _download_interval(
    tickers: Sequence[str],
    *,
    period: str,
    interval: str,
    chunk_size: int = 35,
) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    output: dict[str, pd.DataFrame] = {}
    for offset in range(0, len(tickers), chunk_size):
        chunk = list(tickers[offset : offset + chunk_size])
        try:
            downloaded = yf.download(
                tickers=chunk,
                period=period,
                interval=interval,
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
                timeout=30,
            )
        except Exception as exc:  # yfinance can surface several transport types
            LOGGER.warning("%s 数据批次读取失败（%s...）: %s", interval, ",".join(chunk[:3]), exc)
            continue
        for ticker in chunk:
            frame = _extract_ticker_frame(
                downloaded,
                ticker,
                single_ticker=len(chunk) == 1,
            )
            if not frame.empty:
                output[ticker] = frame
    return output


def download_market_data(
    tickers: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    daily = _download_interval(tickers, period="1y", interval="1d")
    intraday = _download_interval(tickers, period="5d", interval="60m")
    return daily, intraday


def _finite(value: float) -> bool:
    return math.isfinite(float(value))


def score_ticker(
    ticker: str,
    daily: pd.DataFrame,
    intraday: pd.DataFrame | None,
    *,
    min_dollar_volume: float,
    is_watchlist: bool,
) -> Candidate | None:
    """Score one ticker from 0 to 100 using transparent market signals."""
    if daily is None or len(daily) < 200 or "Close" not in daily:
        return None

    closes = pd.to_numeric(daily["Close"], errors="coerce").dropna()
    if len(closes) < 200:
        return None
    volumes = pd.to_numeric(
        daily.get("Volume", pd.Series(index=daily.index, dtype=float)),
        errors="coerce",
    ).reindex(closes.index)

    price = float(closes.iloc[-1])
    if intraday is not None and not intraday.empty and "Close" in intraday:
        intraday_closes = pd.to_numeric(intraday["Close"], errors="coerce").dropna()
        if not intraday_closes.empty:
            price = float(intraday_closes.iloc[-1])

    sma20 = float(closes.tail(20).mean())
    sma50 = float(closes.tail(50).mean())
    sma200 = float(closes.tail(200).mean())
    return_5d = price / float(closes.iloc[-6]) - 1.0
    return_20d = price / float(closes.iloc[-21]) - 1.0
    high_52w = float(closes.tail(252).max())
    drawdown_52w = price / high_52w - 1.0
    daily_returns = closes.pct_change(fill_method=None).dropna().tail(20)
    volatility_20d = float(daily_returns.std(ddof=0) * np.sqrt(252))
    median_dollar_volume = float((closes.tail(20) * volumes.tail(20)).median())

    metrics = (
        price,
        sma20,
        sma50,
        sma200,
        return_5d,
        return_20d,
        drawdown_52w,
        volatility_20d,
        median_dollar_volume,
    )
    if not all(_finite(value) for value in metrics) or price <= 0:
        return None
    if median_dollar_volume < min_dollar_volume:
        return None

    score = 0
    reasons: list[str] = []

    if price > sma200:
        score += 15
        reasons.append("价格位于200日均线上方")
    if sma50 > sma200:
        score += 10
        reasons.append("中期趋势强于长期趋势")
    if price > sma20:
        score += 10
        reasons.append("短期趋势保持向上")

    if 0 <= return_20d <= 0.15:
        score += 15
        reasons.append(f"20日动量适中（{return_20d:+.1%}）")
    elif 0.15 < return_20d <= 0.25:
        score += 9
    elif -0.05 <= return_20d < 0:
        score += 6

    if -0.02 <= return_5d <= 0.08:
        score += 10
    elif -0.05 <= return_5d < -0.02 or 0.08 < return_5d <= 0.15:
        score += 5

    if -0.20 <= drawdown_52w <= -0.03:
        score += 15
        reasons.append(f"距52周高点回撤{abs(drawdown_52w):.1%}")
    elif drawdown_52w > -0.03:
        score += 9
    elif -0.30 <= drawdown_52w < -0.20:
        score += 6

    if median_dollar_volume >= 1_000_000_000:
        score += 10
    elif median_dollar_volume >= 250_000_000:
        score += 8
    else:
        score += 5

    if volatility_20d <= 0.25:
        score += 15
        reasons.append(f"20日年化波动率较低（{volatility_20d:.1%}）")
    elif volatility_20d <= 0.40:
        score += 10
    elif volatility_20d <= 0.60:
        score += 4

    return Candidate(
        ticker=ticker,
        score=min(100, score),
        price=price,
        return_5d=return_5d,
        return_20d=return_20d,
        drawdown_52w=drawdown_52w,
        volatility_20d=volatility_20d,
        median_dollar_volume_20d=median_dollar_volume,
        is_watchlist=is_watchlist,
        reasons=tuple(reasons[:4]),
    )


def rank_candidates(
    daily_data: Mapping[str, pd.DataFrame],
    intraday_data: Mapping[str, pd.DataFrame],
    *,
    watchlist: Iterable[str],
    score_threshold: int,
    watchlist_score_threshold: int,
    min_dollar_volume: float,
) -> tuple[list[Candidate], int]:
    watchlist_set = set(watchlist)
    ranked: list[Candidate] = []
    scored_count = 0
    for ticker, daily in daily_data.items():
        candidate = score_ticker(
            ticker,
            daily,
            intraday_data.get(ticker),
            min_dollar_volume=min_dollar_volume,
            is_watchlist=ticker in watchlist_set,
        )
        if candidate is None:
            continue
        scored_count += 1
        threshold = watchlist_score_threshold if candidate.is_watchlist else score_threshold
        if candidate.score >= threshold:
            ranked.append(candidate)
    ranked.sort(
        key=lambda item: (item.score, item.is_watchlist, item.median_dollar_volume_20d),
        reverse=True,
    )
    return ranked, scored_count


def load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("监控状态文件不可读，将从空状态开始: %s", exc)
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


def unseen_candidates(
    candidates: Sequence[Candidate],
    state: Mapping[str, Any],
    market_date: str,
) -> list[Candidate]:
    alerts = state.get("alerts", {})
    already_sent = alerts.get(market_date, {}) if isinstance(alerts, dict) else {}
    if not isinstance(already_sent, dict):
        already_sent = {}
    return [candidate for candidate in candidates if candidate.ticker not in already_sent]


def mark_alerted(
    state: dict[str, Any],
    candidates: Sequence[Candidate],
    *,
    market_date: str,
    sent_at: str,
) -> None:
    alerts = state.setdefault("alerts", {})
    day_alerts = alerts.setdefault(market_date, {})
    for candidate in candidates:
        day_alerts[candidate.ticker] = {
            "sent_at": sent_at,
            "score": candidate.score,
        }


def _format_billions(value: float) -> str:
    if value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.1f}B"
    return f"${value / 1_000_000:.0f}M"


def build_message(
    candidates: Sequence[Candidate],
    *,
    now_et: datetime,
    universe_count: int,
    scored_count: int,
    watchlist_count: int,
    universe_source: str,
) -> str:
    lines = [
        "# 📈 美股小时机会雷达",
        f"> 美东时间：{now_et:%Y-%m-%d %H:%M}",
        (
            f"> 本轮：共 {universe_count} 只，数据有效 {scored_count} 只，"
            f"自选 {watchlist_count} 只；S&P 100 来源：{universe_source}"
        ),
        "",
    ]
    for index, candidate in enumerate(candidates, start=1):
        watchlist_label = " `自选`" if candidate.is_watchlist else ""
        reasons = "；".join(candidate.reasons) or "综合技术指标达到阈值"
        lines.extend(
            [
                f"**{index}. {candidate.ticker}**{watchlist_label}｜评分 **{candidate.score}/100**",
                (
                    f"> 价格 ${candidate.price:.2f}｜5日 {candidate.return_5d:+.1%}｜"
                    f"20日 {candidate.return_20d:+.1%}｜距52周高点 {candidate.drawdown_52w:.1%}"
                ),
                (
                    f"> 波动率 {candidate.volatility_20d:.1%}｜"
                    f"日均成交额 {_format_billions(candidate.median_dollar_volume_20d)}"
                ),
                f"> 观察理由：{reasons}",
                "",
            ]
        )
    lines.extend(
        [
            "> ⚠️ 这是基于行情的规则筛选结果，仅作为进一步研究候选，"
            "不代表买入建议或收益保证；Yahoo 行情可能延迟。",
        ]
    )
    return "\n".join(lines)


def _truncate_utf8(text: str, max_bytes: int = 3900) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = "\n> 内容较长，已截断。".encode("utf-8")
    return (encoded[: max_bytes - len(suffix)].decode("utf-8", errors="ignore") + suffix.decode("utf-8"))


def send_wechat_markdown(
    webhook_url: str,
    message: str,
    *,
    timeout_seconds: float = 20.0,
    session: requests.Session | None = None,
) -> None:
    parsed = urlparse(webhook_url)
    if parsed.scheme != "https" or parsed.hostname != "qyapi.weixin.qq.com":
        raise ValueError("WECHAT_WEBHOOK_URL 必须是企业微信 qyapi.weixin.qq.com 的 HTTPS 地址")

    client = session or requests.Session()
    try:
        response = client.post(
            webhook_url,
            json={"msgtype": "markdown", "markdown": {"content": _truncate_utf8(message)}},
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"企业微信请求失败: {type(exc).__name__}") from exc
    if response.status_code != 200:
        raise RuntimeError(f"企业微信请求失败: HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("企业微信返回了无法解析的响应") from exc
    if int(payload.get("errcode", -1)) != 0:
        raise RuntimeError(
            f"企业微信拒绝消息: errcode={payload.get('errcode')}, "
            f"errmsg={payload.get('errmsg', 'unknown')}"
        )


def is_us_market_open(now: datetime) -> bool:
    """Return whether XNYS is open, with a weekday/time fallback."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    try:
        import exchange_calendars as xcals

        calendar = xcals.get_calendar("XNYS")
        minute = pd.Timestamp(now.astimezone(timezone.utc)).floor("min")
        return bool(calendar.is_open_on_minute(minute))
    except Exception as exc:
        LOGGER.warning("交易日历不可用，使用工作日和时段回退判断: %s", exc)
        now_et = now.astimezone(NEW_YORK)
        minute_of_day = now_et.hour * 60 + now_et.minute
        return now_et.weekday() < 5 and (9 * 60 + 30) <= minute_of_day < 16 * 60


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="S&P 100 + 自选股美股小时机会扫描")
    parser.add_argument("--dry-run", action="store_true", help="生成候选但不发送企业微信")
    parser.add_argument("--force", action="store_true", help="跳过美股交易时段检查")
    parser.add_argument(
        "--dump-json",
        action="store_true",
        help="在日志中输出候选 JSON，便于人工核验",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    now = datetime.now(timezone.utc)
    now_et = now.astimezone(NEW_YORK)
    state_dir = Path(os.getenv("US_SCAN_STATE_DIR", "data/us_market_monitor"))
    state_path = state_dir / "state.json"
    state_dir.mkdir(parents=True, exist_ok=True)

    if not args.force and not is_us_market_open(now):
        LOGGER.info("当前不是美股常规交易时段，本轮安全跳过")
        return 0

    score_threshold = _env_int("US_SCAN_SCORE_THRESHOLD", 75, minimum=1)
    watchlist_threshold = _env_int("US_WATCHLIST_SCORE_THRESHOLD", 65, minimum=1)
    max_alerts = _env_int("US_SCAN_MAX_ALERTS", 5, minimum=1)
    min_dollar_volume = _env_float(
        "US_SCAN_MIN_DOLLAR_VOLUME",
        50_000_000,
        minimum=0,
    )
    watchlist = parse_watchlist(os.getenv("US_WATCHLIST", ""))
    sp100, source = load_sp100_tickers(
        timeout_seconds=_env_float("US_SP100_DOWNLOAD_TIMEOUT", 20.0, minimum=1.0)
    )
    universe = build_universe(sp100, watchlist)

    LOGGER.info(
        "开始扫描：股票池 %d 只（S&P 100=%d，自选=%d，来源=%s）",
        len(universe),
        len(sp100),
        len(watchlist),
        source,
    )
    daily_data, intraday_data = download_market_data(universe)
    if not daily_data:
        raise RuntimeError("没有获得任何美股日线数据，未发送消息")

    ranked, scored_count = rank_candidates(
        daily_data,
        intraday_data,
        watchlist=watchlist,
        score_threshold=score_threshold,
        watchlist_score_threshold=watchlist_threshold,
        min_dollar_volume=min_dollar_volume,
    )
    state = load_state(state_path)
    market_date = now_et.date().isoformat()
    unseen = unseen_candidates(ranked, state, market_date)[:max_alerts]

    state["version"] = 1
    state["last_scan_at"] = now.isoformat()
    state["last_scan"] = {
        "universe_count": len(universe),
        "scored_count": scored_count,
        "candidate_count": len(ranked),
        "unseen_count": len(unseen),
        "source": source,
    }
    prune_state(state)

    if args.dump_json:
        print(json.dumps([asdict(item) for item in unseen], ensure_ascii=False, indent=2))
    if not unseen:
        save_state(state_path, state)
        LOGGER.info(
            "本轮没有需要发送的新候选（达到阈值=%d，已去重后=0）",
            len(ranked),
        )
        return 0

    message = build_message(
        unseen,
        now_et=now_et,
        universe_count=len(universe),
        scored_count=scored_count,
        watchlist_count=len(watchlist),
        universe_source=source,
    )
    if args.dry_run:
        print(message)
        save_state(state_path, state)
        LOGGER.info("dry-run 完成，未发送消息，也未写入当日提醒记录")
        return 0

    webhook_url = os.getenv("WECHAT_WEBHOOK_URL", "").strip()
    if not webhook_url:
        raise RuntimeError("缺少 WECHAT_WEBHOOK_URL，无法发送企业微信")
    send_wechat_markdown(webhook_url, message)
    sent_at = now.isoformat()
    mark_alerted(state, unseen, market_date=market_date, sent_at=sent_at)
    save_state(state_path, state)
    LOGGER.info("企业微信推送成功：%s", ", ".join(item.ticker for item in unseen))
    return 0


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        return run(_build_parser().parse_args())
    except Exception as exc:
        LOGGER.error("美股小时扫描失败: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
