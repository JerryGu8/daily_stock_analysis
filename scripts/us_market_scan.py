#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Steady (稳健) hourly US equity opportunity & intraday anomaly scanner.

Features:
* Broad US "weather" switch via SPY (flexible return target & risk budget).
* Hard gates against chasing highs, falling knives, and wild volatility.
* Non-technical enrichment (Yahoo Finance news + valuation/growth/sector +
  optional plain-Chinese LLM summary) for the final 2–3 picks & anomalies.
* Intraday anomaly alerts (sharp drop / sharp surge) for watchlist and major
  S&P 100 movers, firing even in weak markets to protect holdings.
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
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


LOGGER = logging.getLogger("us_market_scan")
NEW_YORK = ZoneInfo("America/New_York")
MARKET_PROXY_TICKER = "SPY"
WEAK_ALERT_KEY = "__MARKET_WEAK__"
ALERT_KEY_PREFIX = "__ALERT__"
GUARD_KEY_PREFIX = "__GUARD__"

DEFENSIVE_SECTORS = frozenset({"consumer defensive", "consumer staples", "utilities"})
AI_COMPUTE_SEMI_TICKERS = frozenset(
    {
        "NVDA",
        "AMD",
        "AVGO",
        "VRT",
        "SOXL",
        "MU",
        "INTC",
        "MRVL",
        "SMCI",
        "ARM",
        "TSM",
        "ASML",
        "AMAT",
        "LRCX",
        "KLAC",
        "QCOM",
        "TXN",
        "ANET",
        "GEV",
        "ETN",
    }
)
AI_COMPUTE_INDUSTRY_KEYWORDS = (
    "semiconductor",
    "computer hardware",
    "electronic components",
)
LEVERAGED_ETFS = frozenset(
    {"SOXL", "SOXS", "TQQQ", "SQQQ", "UPRO", "SPXL", "QLD", "SSO", "NVDU", "NVDL", "TSLL"}
)
OEF_HOLDINGS_URL = (
    "https://www.ishares.com/us/products/239723/"
    "ishares-s-p-100-etf/latest-holdings.csv"
)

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
    sma20: float
    support: float
    return_5d: float
    return_20d: float
    drawdown_52w: float
    volatility_20d: float
    median_dollar_volume_20d: float
    is_watchlist: bool
    reasons: tuple[str, ...]
    context: CatalystContext = CatalystContext()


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


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class USFundamentalMeta:
    headlines: tuple[str, ...] = ()
    fundamental: str = ""
    forward_pe: float | None = None
    sector: str = ""
    industry: str = ""


def is_defensive_sector(sector: str) -> bool:
    return (sector or "").strip().lower() in DEFENSIVE_SECTORS


def is_ai_compute_semi(ticker: str, industry: str = "") -> bool:
    if (ticker or "").strip().upper() in AI_COMPUTE_SEMI_TICKERS:
        return True
    ind = (industry or "").strip().lower()
    return bool(ind and any(kw in ind for kw in AI_COMPUTE_INDUSTRY_KEYWORDS))


def evaluate_steady_guardrails(
    ticker: str,
    meta: USFundamentalMeta,
    *,
    defensive_max_forward_pe: float = 40.0,
    capex_stress_alert: bool = False,
) -> tuple[str | None, str]:
    """Return (hold_only_or_block_reason, extra_risk_note) for steady-strategy guardrails."""
    ai_semi = is_ai_compute_semi(ticker, meta.industry)
    if capex_stress_alert and ai_semi:
        return (
            f"{ticker}：CapEx 压力模式已开启，高Beta算力/半导体暂停新买与补仓，已有仓位建议减半防守",
            "CapEx 压力期：四大云商指引承压，高Beta算力/半导体不补仓",
        )
    if (
        is_defensive_sector(meta.sector)
        and meta.forward_pe is not None
        and _finite(meta.forward_pe)
        and meta.forward_pe > defensive_max_forward_pe
    ):
        return (
            f"{ticker}（远期PE {meta.forward_pe:.1f}x > {defensive_max_forward_pe:.0f}x）："
            "防御消费估值偏高，只持有不加仓，注意与AI仓位同向暴露风险",
            "",
        )
    if ai_semi:
        return (
            None,
            "算力/半导体高Beta：财报季紧盯四大云商CapEx指引，若下调超15%优先减仓",
        )
    return None, ""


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
        except Exception as exc:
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


def detect_us_regime(daily_data: Mapping[str, pd.DataFrame]) -> MarketRegime:
    """Detect US broad market weather from SPY daily closes."""
    spy = daily_data.get(MARKET_PROXY_TICKER)
    if spy is None or spy.empty or "Close" not in spy:
        return REGIME_UNKNOWN
    return classify_regime(spy["Close"])


def detect_us_intraday_alerts(
    daily_data: Mapping[str, pd.DataFrame],
    intraday_data: Mapping[str, pd.DataFrame],
    *,
    watchlist: Iterable[str],
    watchlist_move_pct: float = 4.5,
    sp100_move_pct: float = 6.0,
) -> list[IntradayAlert]:
    """Detect notable intraday anomalies (sharp drop / sharp surge)."""
    watchlist_set = set(watchlist)
    found: list[tuple[int, float, IntradayAlert]] = []
    for ticker, daily in daily_data.items():
        if ticker == MARKET_PROXY_TICKER and ticker not in watchlist_set:
            continue
        if daily is None or len(daily) < 2 or "Close" not in daily:
            continue
        closes = pd.to_numeric(daily["Close"], errors="coerce").dropna()
        if len(closes) < 2:
            continue
        prev_close = float(closes.iloc[-2])
        latest = float(closes.iloc[-1])
        intraday = intraday_data.get(ticker)
        if intraday is not None and not intraday.empty and "Close" in intraday:
            ic = pd.to_numeric(intraday["Close"], errors="coerce").dropna()
            if not ic.empty:
                latest = float(ic.iloc[-1])
        if not (_finite(prev_close) and _finite(latest)) or prev_close <= 0:
            continue

        change_pct = (latest / prev_close - 1.0) * 100.0
        is_wl = ticker in watchlist_set
        threshold = watchlist_move_pct if is_wl else sp100_move_pct
        if ticker in LEVERAGED_ETFS:
            threshold = max(threshold * 2.0, 9.0)
        if abs(change_pct) < threshold:
            continue

        if change_pct <= -threshold:
            alert = IntradayAlert(
                symbol=ticker,
                title=ticker,
                alert_type="急跌预警",
                price_text=f"${latest:.2f} ({change_pct:+.1f}%)",
                detail=f"跌{change_pct:.1f}%",
                action_hint="查利空/财报；破止损必卖，不抄底",
                is_watchlist=is_wl,
            )
            priority = 0 if is_wl else 2
        else:
            alert = IntradayAlert(
                symbol=ticker,
                title=ticker,
                alert_type="急涨异动",
                price_text=f"${latest:.2f} ({change_pct:+.1f}%)",
                detail=f"涨{change_pct:+.1f}%",
                action_hint="未持不追高；已持可分批止盈",
                is_watchlist=is_wl,
            )
            priority = 1 if is_wl else 3
        found.append((priority, -abs(change_pct), alert))

    found.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in found]


def score_ticker(
    ticker: str,
    daily: pd.DataFrame,
    intraday: pd.DataFrame | None,
    *,
    min_dollar_volume: float,
    is_watchlist: bool,
) -> Candidate | None:
    """Score one US ticker 0–100, refusing chasing highs and falling knives."""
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
    dist_sma20 = price / sma20 - 1.0
    support = float(closes.tail(20).min())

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
        support,
    )
    if not all(_finite(value) for value in metrics) or price <= 0:
        return None
    if median_dollar_volume < min_dollar_volume:
        return None

    # Hard gates: no falling knives (不盲目抄底), no chasing highs (不追高), no wild swings.
    if price < sma200 or price < sma50:
        return None
    if dist_sma20 > 0.06 or return_5d > 0.08 or return_20d > 0.22:
        return None
    if return_20d < -0.08:
        return None
    if volatility_20d > 0.55:
        return None

    score = 0
    if price > sma200:
        score += 10
    if sma50 > sma200:
        score += 10
    if sma20 > sma50:
        score += 10

    if -0.03 <= dist_sma20 <= 0.03:
        score += 25
    elif -0.05 <= dist_sma20 < -0.03 or 0.03 < dist_sma20 <= 0.06:
        score += 16

    if 0.0 <= return_20d <= 0.12:
        score += 12
    elif 0.12 < return_20d <= 0.20 or -0.05 <= return_20d < 0.0:
        score += 6

    if -0.02 <= return_5d <= 0.05:
        score += 8
    elif -0.05 <= return_5d < -0.02 or 0.05 < return_5d <= 0.08:
        score += 4

    if volatility_20d <= 0.25:
        score += 15
    elif volatility_20d <= 0.35:
        score += 10
    elif volatility_20d <= 0.45:
        score += 5

    if median_dollar_volume >= 1_000_000_000:
        score += 10
    elif median_dollar_volume >= 250_000_000:
        score += 7
    else:
        score += 4

    reasons = plain_reasons(
        trend_up=(price > sma200 and sma50 > sma200),
        dist_short_avg=dist_sma20,
        return_20d=return_20d,
        volatility=volatility_20d,
        calm_volatility=0.30,
    )

    return Candidate(
        ticker=ticker,
        score=min(100, score),
        price=price,
        sma20=sma20,
        support=support,
        return_5d=return_5d,
        return_20d=return_20d,
        drawdown_52w=drawdown_52w,
        volatility_20d=volatility_20d,
        median_dollar_volume_20d=median_dollar_volume,
        is_watchlist=is_watchlist,
        reasons=tuple(reasons),
    )


def _merge_risk_note(base: str, extra: str) -> str:
    base_clean = (base or "").strip()
    extra_clean = (extra or "").strip()
    if not extra_clean:
        return base_clean
    if not base_clean:
        return extra_clean
    if extra_clean in base_clean:
        return base_clean
    return f"{base_clean}；{extra_clean}"


def fetch_us_ticker_meta(ticker: str, *, max_news: int = 4) -> USFundamentalMeta:
    """Fetch recent Yahoo Finance headlines, valuation, forward PE, sector, and industry."""
    headlines: list[str] = []
    fundamental = ""
    forward_pe: float | None = None
    sector = ""
    industry = ""
    try:
        import yfinance as yf

        tk = yf.Ticker(ticker)
        raw_news = tk.news or []
        for item in raw_news:
            if not isinstance(item, dict):
                continue
            content = item.get("content") if isinstance(item.get("content"), dict) else item
            title = (content.get("title") or "").strip()
            if title and title not in headlines:
                headlines.append(title)
            if len(headlines) >= max_news:
                break
        info = tk.info or {}
        if isinstance(info, dict):
            raw_fpe = info.get("forwardPE")
            if isinstance(raw_fpe, (int, float)) and _finite(float(raw_fpe)) and float(raw_fpe) > 0:
                forward_pe = float(raw_fpe)
            pe = info.get("trailingPE")
            rev_growth = info.get("revenueGrowth")
            sector = str(info.get("sector") or "").strip()
            industry = str(info.get("industry") or "").strip()
            fundamental = plain_valuation_note(
                pe=float(pe) if isinstance(pe, (int, float)) else None,
                revenue_growth=float(rev_growth) if isinstance(rev_growth, (int, float)) else None,
                sector=sector,
            )
            if forward_pe is not None:
                fpe_note = f"远期PE {forward_pe:.1f}x"
                fundamental = f"{fundamental}，{fpe_note}" if fundamental else fpe_note
    except Exception as exc:
        LOGGER.warning("获取 %s 美股新闻/基本面失败，回退为纯走势: %s", ticker, exc)
    return USFundamentalMeta(
        headlines=tuple(headlines),
        fundamental=fundamental,
        forward_pe=forward_pe,
        sector=sector,
        industry=industry,
    )


def fetch_us_news_and_fundamental(ticker: str, *, max_news: int = 4) -> tuple[list[str], str]:
    """Fetch recent Yahoo Finance headlines and basic valuation/growth notes."""
    meta = fetch_us_ticker_meta(ticker, max_news=max_news)
    return list(meta.headlines), meta.fundamental


def enrich_candidate_context(
    candidate: Candidate,
    *,
    daily: pd.DataFrame | None = None,
    state: Mapping[str, Any] | None = None,
    market_date: str = "",
    meta: USFundamentalMeta | None = None,
    extra_risk_note: str = "",
) -> Candidate:
    resolved = meta if meta is not None else fetch_us_ticker_meta(candidate.ticker)
    context = summarize_catalyst_plain(
        name=candidate.ticker,
        headlines=list(resolved.headlines),
        fundamental=resolved.fundamental,
    )
    history_note = build_history_and_control_note(
        daily,
        current_price=candidate.price,
        state=state,
        symbol=candidate.ticker,
        today=market_date,
        money="$",
    )
    merged_risk = _merge_risk_note(context.risk_note, extra_risk_note)
    return replace(candidate, context=replace(context, history_note=history_note, risk_note=merged_risk))


def enrich_us_alert_context(
    alert: IntradayAlert,
    *,
    daily: pd.DataFrame | None = None,
    state: Mapping[str, Any] | None = None,
    market_date: str = "",
    meta: USFundamentalMeta | None = None,
    capex_stress_alert: bool = False,
) -> IntradayAlert:
    resolved = meta if meta is not None else fetch_us_ticker_meta(alert.symbol)
    context = summarize_catalyst_plain(
        name=alert.symbol,
        headlines=list(resolved.headlines),
        fundamental=resolved.fundamental,
        extra_note=f"{alert.alert_type}：{alert.detail}",
    )
    current_price = 0.0
    if daily is not None and not daily.empty and "Close" in daily:
        closes = pd.to_numeric(daily["Close"], errors="coerce").dropna()
        if not closes.empty:
            current_price = float(closes.iloc[-1])
    history_note = build_history_and_control_note(
        daily,
        current_price=current_price,
        state=state,
        symbol=alert.symbol,
        today=market_date,
        money="$",
    )
    action_hint = alert.action_hint
    extra_risk = ""
    if is_ai_compute_semi(alert.symbol, resolved.industry):
        if capex_stress_alert:
            extra_risk = "CapEx压力期：四大云商指引承压，高Beta算力/半导体不补仓"
            if alert.alert_type == "急跌预警":
                action_hint = "CapEx压力期不抄底/不补仓，已有高Beta仓位优先减半防守"
        else:
            extra_risk = "算力/半导体高Beta：财报季紧盯四大云商CapEx指引，若下调超15%优先减仓"
    merged_risk = _merge_risk_note(context.risk_note, extra_risk)
    return replace(
        alert,
        action_hint=action_hint,
        context=replace(context, history_note=history_note, risk_note=merged_risk),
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
        if ticker == MARKET_PROXY_TICKER and ticker not in watchlist_set:
            continue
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
        key=lambda item: (item.score, item.is_watchlist, -item.volatility_20d),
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


def unseen_intraday_alerts(
    intraday_alerts: Sequence[IntradayAlert],
    state: Mapping[str, Any],
    market_date: str,
) -> list[IntradayAlert]:
    alerts = state.get("alerts", {})
    already_sent = alerts.get(market_date, {}) if isinstance(alerts, dict) else {}
    if not isinstance(already_sent, dict):
        already_sent = {}
    return [
        item
        for item in intraday_alerts
        if f"{ALERT_KEY_PREFIX}{item.symbol}" not in already_sent
    ]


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
            "price": candidate.price,
        }


def build_message(
    candidates: Sequence[Candidate],
    *,
    now_et: datetime,
    universe_count: int,
    scored_count: int,
    watchlist_count: int,
    universe_source: str,
    regime: MarketRegime = REGIME_UNKNOWN,
    alerts: Sequence[IntradayAlert] = (),
    hold_only_notes: Sequence[str] = (),
    capex_stress_alert: bool = False,
) -> str:
    del scored_count, watchlist_count, universe_source
    lines = [
        f"### 📈 美股稳健与异动｜{now_et:%m-%d %H:%M} 美东",
        *regime_header(regime),
    ]
    if capex_stress_alert:
        lines.append("- **CapEx 压力模式**：⚠️ 已开启（算力/半导体高Beta暂停新买，已有仓位减半防守）")
    lines.append("")

    if alerts:
        lines.extend(format_intraday_alert_lines(alerts))

    if hold_only_notes:
        lines.append("**🛡️ 纪律拦截（只持有不加仓/减半防守）**")
        for note in hold_only_notes:
            lines.append(f"- {note}")
        lines.append("")

    if not regime.allow_new_buys:
        if not alerts and not hold_only_notes:
            lines.append("- **结论**：美股大盘偏弱，暂停新买。")
    elif candidates:
        lines.append(f"**✅ 稳健候选（{len(candidates)}/{universe_count}只）**")
        for index, candidate in enumerate(candidates, start=1):
            watchlist_label = " `自选`" if candidate.is_watchlist else ""
            plan: TradePlan = build_trade_plan(
                candidate.price,
                candidate.sma20,
                candidate.support,
                regime,
            )
            lines.extend(
                format_pick_lines(
                    index=index,
                    title=f"{candidate.ticker}{watchlist_label}",
                    score=candidate.score,
                    price_text=f"${candidate.price:.2f}",
                    reasons=candidate.reasons,
                    plan=plan,
                    money="$",
                    context=candidate.context,
                )
            )

    lines.append("")
    lines.extend(discipline_footer(regime))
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
    parser = argparse.ArgumentParser(description="S&P 100 + 自选股美股稳健机会与异动扫描")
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

    base_threshold = _env_int("US_SCAN_SCORE_THRESHOLD", 78, minimum=1)
    base_watchlist_threshold = _env_int("US_WATCHLIST_SCORE_THRESHOLD", 70, minimum=1)
    max_alerts = _env_int("US_SCAN_MAX_ALERTS", 3, minimum=1)
    min_dollar_volume = _env_float("US_SCAN_MIN_DOLLAR_VOLUME", 50_000_000, minimum=0)
    wl_move_pct = _env_float("US_ALERT_WATCHLIST_MOVE_PCT", 4.5, minimum=1.0)
    sp100_move_pct = _env_float("US_ALERT_SP100_MOVE_PCT", 6.0, minimum=1.0)
    defensive_max_forward_pe = _env_float("US_DEFENSIVE_MAX_FORWARD_PE", 40.0, minimum=5.0)
    capex_stress_alert = _env_bool("CAPEX_STRESS_ALERT", False)

    watchlist = parse_watchlist(os.getenv("US_WATCHLIST", ""))
    sp100, source = load_sp100_tickers(
        timeout_seconds=_env_float("US_SP100_DOWNLOAD_TIMEOUT", 20.0, minimum=1.0)
    )
    universe = build_universe(sp100, watchlist)
    download_tickers = (
        universe if MARKET_PROXY_TICKER in universe else [*universe, MARKET_PROXY_TICKER]
    )

    LOGGER.info(
        "开始扫描：股票池 %d 只（S&P 100=%d，自选=%d，来源=%s）",
        len(universe),
        len(sp100),
        len(watchlist),
        source,
    )
    daily_data, intraday_data = download_market_data(download_tickers)
    if not daily_data:
        raise RuntimeError("没有获得任何美股日线数据，未发送消息")

    regime = detect_us_regime(daily_data)
    LOGGER.info("美股大盘状态（%s）：%s", MARKET_PROXY_TICKER, regime.label)

    state = load_state(state_path)
    market_date = now_et.date().isoformat()
    prune_state(state)

    # Intraday anomalies always run (even in weak markets) so sharp drops are caught.
    raw_intraday_alerts = detect_us_intraday_alerts(
        daily_data,
        intraday_data,
        watchlist=watchlist,
        watchlist_move_pct=wl_move_pct,
        sp100_move_pct=sp100_move_pct,
    )
    new_intraday_alerts = unseen_intraday_alerts(raw_intraday_alerts, state, market_date)[:3]

    scored_count = 0
    effective_limit = 0
    candidate_pool: list[Candidate] = []
    if regime.allow_new_buys:
        effective_threshold = min(95, base_threshold + regime.threshold_bonus)
        effective_watchlist_threshold = min(95, base_watchlist_threshold + regime.threshold_bonus)
        effective_limit = min(max_alerts, regime.max_picks)
        ranked, scored_count = rank_candidates(
            daily_data,
            intraday_data,
            watchlist=watchlist,
            score_threshold=effective_threshold,
            watchlist_score_threshold=effective_watchlist_threshold,
            min_dollar_volume=min_dollar_volume,
        )
        candidate_pool = unseen_candidates(ranked, state, market_date)[: effective_limit + 4]

    alerts_today = state.get("alerts", {}).get(market_date, {})
    already_sent_weak = isinstance(alerts_today, dict) and WEAK_ALERT_KEY in alerts_today
    send_weak_notice = (not regime.allow_new_buys) and (not new_intraday_alerts) and (not already_sent_weak or args.dry_run)

    enriched_candidates: list[Candidate] = []
    hold_only_notes: list[str] = []
    guarded_tickers: list[str] = []
    for item in candidate_pool:
        if len(enriched_candidates) >= effective_limit:
            break
        meta = fetch_us_ticker_meta(item.ticker)
        block_reason, extra_risk = evaluate_steady_guardrails(
            item.ticker,
            meta,
            defensive_max_forward_pe=defensive_max_forward_pe,
            capex_stress_alert=capex_stress_alert,
        )
        if block_reason:
            LOGGER.info("稳健纪律拦截 %s: %s", item.ticker, block_reason)
            guard_key = f"{GUARD_KEY_PREFIX}{item.ticker}"
            if item.is_watchlist and not (isinstance(alerts_today, dict) and guard_key in alerts_today):
                hold_only_notes.append(block_reason)
                guarded_tickers.append(item.ticker)
            continue
        enriched_candidates.append(
            enrich_candidate_context(
                item,
                daily=daily_data.get(item.ticker),
                state=state,
                market_date=market_date,
                meta=meta,
                extra_risk_note=extra_risk,
            )
        )

    state["version"] = 1
    state["last_scan_at"] = now.isoformat()
    state["last_scan"] = {
        "regime": regime.level,
        "universe_count": len(universe),
        "scored_count": scored_count,
        "unseen_count": len(enriched_candidates),
        "intraday_alert_count": len(new_intraday_alerts),
        "hold_only_count": len(hold_only_notes),
        "capex_stress_alert": capex_stress_alert,
        "source": source,
    }

    if args.dump_json:
        print(
            json.dumps(
                {
                    "candidates": [asdict(item) for item in enriched_candidates],
                    "intraday_alerts": [asdict(item) for item in new_intraday_alerts],
                    "hold_only_notes": hold_only_notes,
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    if not enriched_candidates and not new_intraday_alerts and not hold_only_notes and not send_weak_notice:
        save_state(state_path, state)
        LOGGER.info("本轮没有需要发送的新候选或盘中异动，保持静默")
        return 0

    enriched_alerts = [
        enrich_us_alert_context(
            item,
            daily=daily_data.get(item.symbol),
            state=state,
            market_date=market_date,
            capex_stress_alert=capex_stress_alert,
        )
        for item in new_intraday_alerts
    ]

    message = build_message(
        enriched_candidates,
        now_et=now_et,
        universe_count=len(universe),
        scored_count=scored_count,
        watchlist_count=len(watchlist),
        universe_source=source,
        regime=regime,
        alerts=enriched_alerts,
        hold_only_notes=hold_only_notes,
        capex_stress_alert=capex_stress_alert,
    )
    if args.dry_run:
        print(message)
        save_state(state_path, state)
        LOGGER.info("dry-run 完成，未发送消息，也未写入当日提醒记录")
        return 0

    channels = send_markdown_notification(
        message,
        title="美股稳健机会与异动",
        wechat_sender=send_wechat_markdown,
    )

    sent_at = now.isoformat()
    mark_alerted(state, enriched_candidates, market_date=market_date, sent_at=sent_at)
    day_alerts = state.setdefault("alerts", {}).setdefault(market_date, {})
    for alert in enriched_alerts:
        day_alerts[f"{ALERT_KEY_PREFIX}{alert.symbol}"] = {
            "sent_at": sent_at,
            "type": alert.alert_type,
        }
    for ticker in guarded_tickers:
        day_alerts[f"{GUARD_KEY_PREFIX}{ticker}"] = {"sent_at": sent_at, "type": "guardrail"}
    if send_weak_notice:
        day_alerts[WEAK_ALERT_KEY] = {"sent_at": sent_at, "regime": regime.level}
    save_state(state_path, state)
    LOGGER.info(
        "%s推送成功：候选=%d，异动=%d，拦截提示=%d",
        "/".join(channels),
        len(enriched_candidates),
        len(enriched_alerts),
        len(hold_only_notes),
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
        LOGGER.error("美股小时扫描失败: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
