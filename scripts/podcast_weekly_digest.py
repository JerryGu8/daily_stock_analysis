#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Weekly investment-podcast collector & strategy-improvement digest.

Fetches recent episodes from configured podcasts (via Apple Podcasts Lookup API
with optional RSS fallback), synthesizes concise plain-Chinese investment
insights & actionable DSA strategy suggestions using DeepSeek / OpenAI-compatible
LLM, and pushes the weekly digest to DingTalk (or WeCom).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.steady_strategy import send_markdown_notification


LOGGER = logging.getLogger("podcast_weekly_digest")
SHANGHAI = ZoneInfo("Asia/Shanghai")
TAG_RE = re.compile(r"<[^>]+>")
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "podcast_sources.yaml"


@dataclass(frozen=True)
class PodcastShow:
    name: str
    apple_id: int | None = None
    rss_url: str = ""
    focus: str = ""


@dataclass(frozen=True)
class Episode:
    show_name: str
    episode_id: str
    title: str
    published_at: datetime
    description: str
    focus: str = ""


@dataclass(frozen=True)
class DiscoveredPodcast:
    apple_id: int
    name: str
    artist: str
    category: str
    summary: str = ""
    avg_minutes: float = 0.0


DISCOVERY_CHARTS = (
    ("cn", 1410, "中文·职场成长"),
    ("cn", 1321, "中文·商业财经"),
    ("us", 1321, "英文·商业财经"),
    ("us", 1318, "英文·科技前沿"),
)


def load_shows(config_path: Path = DEFAULT_CONFIG_PATH) -> list[PodcastShow]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    shows: list[PodcastShow] = []
    for entry in raw.get("shows", []) or []:
        if not isinstance(entry, dict) or not entry.get("name"):
            continue
        apple_raw = entry.get("apple_id")
        apple_id = int(apple_raw) if apple_raw not in (None, "") else None
        shows.append(
            PodcastShow(
                name=str(entry["name"]).strip(),
                apple_id=apple_id,
                rss_url=str(entry.get("rss_url") or "").strip(),
                focus=str(entry.get("focus") or "").strip(),
            )
        )
    return shows


def _clean_text(text: str, limit: int = 2400) -> str:
    cleaned = TAG_RE.sub(" ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:limit]


def _parse_iso_dt(raw: str) -> datetime | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def fetch_episodes_apple(
    show: PodcastShow,
    *,
    limit: int = 6,
    timeout: float = 20.0,
    session: requests.Session | None = None,
) -> list[Episode]:
    if not show.apple_id:
        return []
    client = session or requests.Session()
    resp = client.get(
        "https://itunes.apple.com/lookup",
        params={"id": show.apple_id, "entity": "podcastEpisode", "limit": limit},
        headers={"User-Agent": "dsa-podcast-digest/1.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    episodes: list[Episode] = []
    for item in resp.json().get("results", []):
        if item.get("wrapperType") != "podcastEpisode":
            continue
        dt = _parse_iso_dt(str(item.get("releaseDate") or ""))
        title = str(item.get("trackName") or "").strip()
        if not dt or not title:
            continue
        ep_id = f"apple:{show.apple_id}:{item.get('trackId') or title}"
        episodes.append(
            Episode(
                show_name=show.name,
                episode_id=ep_id,
                title=title,
                published_at=dt,
                description=_clean_text(str(item.get("description") or "")),
                focus=show.focus,
            )
        )
    return episodes


def fetch_episodes_rss(
    show: PodcastShow,
    *,
    limit: int = 6,
    timeout: float = 20.0,
    session: requests.Session | None = None,
) -> list[Episode]:
    if not show.rss_url:
        return []
    client = session or requests.Session()
    resp = client.get(
        show.rss_url,
        headers={"User-Agent": "dsa-podcast-digest/1.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    episodes: list[Episode] = []
    for item in root.findall(".//item")[:limit]:
        title = (item.findtext("title") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        if not title or not pub_raw:
            continue
        try:
            dt = parsedate_to_datetime(pub_raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        except Exception:
            continue
        guid = (item.findtext("guid") or title).strip()
        desc = _clean_text(item.findtext("description") or "")
        episodes.append(
            Episode(
                show_name=show.name,
                episode_id=f"rss:{show.name}:{guid}",
                title=title,
                published_at=dt,
                description=desc,
                focus=show.focus,
            )
        )
    return episodes


def collect_recent_episodes(
    shows: Sequence[PodcastShow],
    *,
    now: datetime,
    lookback_days: int = 7,
    session: requests.Session | None = None,
) -> list[Episode]:
    cutoff = now - timedelta(days=lookback_days)
    collected: list[Episode] = []
    for show in shows:
        episodes: list[Episode] = []
        try:
            episodes = fetch_episodes_apple(show, session=session)
        except Exception as exc:
            LOGGER.warning("Apple 接口读取 %s 失败: %s", show.name, exc)
        if not episodes and show.rss_url:
            try:
                episodes = fetch_episodes_rss(show, session=session)
            except Exception as exc:
                LOGGER.warning("RSS 读取 %s 失败: %s", show.name, exc)
        for ep in episodes:
            if ep.published_at >= cutoff:
                collected.append(ep)
    collected.sort(key=lambda ep: ep.published_at, reverse=True)
    return collected


def load_exclude_keywords(config_path: Path = DEFAULT_CONFIG_PATH) -> list[str]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return [str(x).strip().lower() for x in (raw.get("exclude_shows") or []) if str(x).strip()]


def _fetch_avg_episode_minutes(
    apple_id: int,
    *,
    timeout: float = 10.0,
    session: requests.Session | None = None,
) -> float:
    client = session or requests.Session()
    try:
        resp = client.get(
            "https://itunes.apple.com/lookup",
            params={"id": apple_id, "entity": "podcastEpisode", "limit": 3},
            headers={"User-Agent": "dsa-podcast-digest/1.0"},
            timeout=timeout,
        )
        resp.raise_for_status()
        durations = [
            float(item["trackTimeMillis"]) / 60000.0
            for item in resp.json().get("results", [])
            if item.get("wrapperType") == "podcastEpisode"
            and isinstance(item.get("trackTimeMillis"), (int, float))
            and item["trackTimeMillis"] > 0
        ]
        return sum(durations) / len(durations) if durations else 0.0
    except Exception:
        return 0.0


def discover_top_podcasts(
    *,
    exclude_ids: set[int],
    exclude_keywords: Sequence[str] = (),
    min_avg_minutes: float = 35.0,
    limit_per_chart: int = 18,
    max_candidates: int = 8,
    timeout: float = 15.0,
    session: requests.Session | None = None,
) -> list[DiscoveredPodcast]:
    """Fetch high-ranking long-form (>=35 min) CN/US career, business, and tech podcasts."""
    client = session or requests.Session()
    seen: set[int] = set(exclude_ids)
    banned = [k.strip().lower() for k in exclude_keywords if k and k.strip()]
    candidates: list[DiscoveredPodcast] = []
    per_bucket_cap = max(1, max_candidates // len(DISCOVERY_CHARTS))

    for region, genre_id, category in DISCOVERY_CHARTS:
        url = f"https://itunes.apple.com/{region}/rss/toppodcasts/limit={limit_per_chart}/genre={genre_id}/json"
        added = 0
        try:
            resp = client.get(url, headers={"User-Agent": "dsa-podcast-digest/1.0"}, timeout=timeout)
            resp.raise_for_status()
            entries = resp.json().get("feed", {}).get("entry", []) or []
        except Exception as exc:
            LOGGER.warning("拉取 %s 榜单失败: %s", category, exc)
            continue

        for entry in entries:
            if added >= per_bucket_cap:
                break
            if not isinstance(entry, dict):
                continue
            raw_id = entry.get("id", {}).get("attributes", {}).get("im:id")
            try:
                apple_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            if apple_id in seen:
                continue
            name = str(entry.get("im:name", {}).get("label") or "").strip()
            artist = str(entry.get("im:artist", {}).get("label") or "").strip()
            summary = _clean_text(str(entry.get("summary", {}).get("label") or ""), limit=180)
            if not name:
                continue
            name_lower = name.lower()
            if any(k in name_lower for k in banned):
                continue
            avg_min = _fetch_avg_episode_minutes(apple_id, timeout=10.0, session=client)
            if avg_min < min_avg_minutes:
                continue
            seen.add(apple_id)
            candidates.append(
                DiscoveredPodcast(
                    apple_id=apple_id,
                    name=name,
                    artist=artist,
                    category=category,
                    summary=summary,
                    avg_minutes=round(avg_min, 0),
                )
            )
            added += 1
    return candidates[:max_candidates]


def load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        pass
    return {"version": 1, "seen_ids": [], "recommended_ids": []}


def save_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _resolve_llm_credentials() -> tuple[str, str, str]:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        keys = (os.getenv("OPENAI_API_KEYS") or "").strip()
        if keys:
            api_key = keys.split(",")[0].strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    model = (os.getenv("OPENAI_MODEL") or "").strip()

    if not api_key or not model:
        ds_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if not ds_key:
            ds_keys = (os.getenv("DEEPSEEK_API_KEYS") or "").strip()
            if ds_keys:
                ds_key = ds_keys.split(",")[0].strip()
        if ds_key:
            return ds_key, "https://api.deepseek.com/v1", model or "deepseek-chat"
    return api_key, base_url, model


def _fallback_digest(
    episodes: Sequence[Episode],
    now_cn: datetime,
    discoveries: Sequence[DiscoveredPodcast] = (),
) -> str:
    lines = [
        f"### 🎧 本周播客投研学习｜{now_cn:%m-%d}",
        f"- **收录**：共 {len(episodes)} 期新节目",
        "",
    ]
    for ep in episodes:
        date_s = ep.published_at.astimezone(SHANGHAI).strftime("%m-%d")
        snippet = ep.description[:110] + ("…" if len(ep.description) > 110 else "")
        lines.append(f"- **【{ep.show_name}】{ep.title}**（{date_s}）")
        if snippet:
            lines.append(f"  - 摘要：{snippet}")
    if discoveries:
        lines.extend(["", "**✨ 本周新播客发现（未订阅）**"])
        for item in discoveries[:2]:
            lines.append(f"- **{item.name}**（{item.category}｜ID `{item.apple_id}`）：{item.summary[:80] or item.artist}")
    lines.append("")
    lines.append("> 未配置模型接口，已展示原节目摘要；仅供参考，非投资建议。")
    return "\n".join(lines)


def synthesize_weekly_digest(
    episodes: Sequence[Episode],
    *,
    now_cn: datetime,
    a_watchlist: str = "",
    us_watchlist: str = "",
    discoveries: Sequence[DiscoveredPodcast] = (),
    timeout_seconds: float = 45.0,
    session: requests.Session | None = None,
) -> str:
    """Use DeepSeek/OpenAI-compatible LLM to distill podcast insights into strategy advice."""
    api_key, base_url, model = _resolve_llm_credentials()
    if not api_key or not model:
        return _fallback_digest(episodes, now_cn, discoveries=discoveries)

    ep_blocks: list[str] = []
    for idx, ep in enumerate(episodes, start=1):
        date_s = ep.published_at.astimezone(SHANGHAI).strftime("%Y-%m-%d")
        ep_blocks.append(
            f"{idx}. 【{ep.show_name}】{ep.title}（{date_s}）\n"
            f"内容简介：{ep.description[:1600]}"
        )

    discovery_block = "\n".join(
        f"- {d.name}（{d.category}，均长约{d.avg_minutes:.0f}分钟，作者：{d.artist}，ID：{d.apple_id}）：{d.summary or '榜单深度节目'}"
        for d in discoveries
    ) or "暂无新候选"

    prompt = f"""你是服务于稳健型个人投资者（A股+美股，不追高、不盲目抄底、严格止损）的投研学习助手。
请根据本周收录的播客节目，输出一份**结构清晰、简单明了、有1–2句大白话解释**的周度学习与策略优化简报（总字数控制在 500–750 字，禁止堆砌专业黑话和空话）：

用户当前自选池参考：
- A股自选：{a_watchlist or '未提供'}
- 美股自选：{us_watchlist or '未提供'}

本周收录播客：
{chr(10).join(ep_blocks)}

本周高口碑/高播放榜单未订阅候选（涵盖职场/商业/科技）：
{discovery_block}

严格按以下 Markdown 结构输出：

### 🎧 本周播客投研学习｜{now_cn:%m-%d}

**1. 本周收录（{len(episodes)}期）**
- （逐条列出：【节目名】标题 + 一句话概括讲了什么）

**2. 核心风向与大白话启示**
- （提炼 2–3 条最有价值的宏观/行业判断，每条 1–2 句大白话，说清逻辑和影响）

**3. 与你自选池的关联**
- （明确指出哪些内容与上述 A 股/美股自选标的或对应板块相关，是偏利好还是风险提醒；若无直接关联如实说明）

**4. 给 DSA 策略的 1–2 条优化建议**
- （结合本周播客观点，给出具体可落地的稳健策略改进建议，例如仓位节奏、哪类风险需要警惕、哪些方向值得纳入观察池）

**5. 本周宝藏新播客推荐（从上面单期≥35分钟的深度长节目里挑 1–2 档最硬核的，拒绝短资讯/泛闲聊/鸡汤）**
- （格式：**节目名**（分类｜均长约XX分钟｜ID `xxx`）— 1 句话说明为什么干货硬、适合职场/商业/投资听；看中了可随时加进订阅）

> 以上由播客公开简介自动提炼，用于策略复盘参考，非投资建议。"""

    client = session or requests.Session()
    try:
        resp = client.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.3,
                "max_tokens": 1300,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout_seconds,
        )
        resp.raise_for_status()
        content = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        if content:
            return content
    except Exception as exc:
        LOGGER.warning("播客周报 LLM 总结失败，回退为原摘要: %s", exc)
    return _fallback_digest(episodes, now_cn, discoveries=discoveries)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="每周播客投研学习与策略建议汇总")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="播客配置文件路径")
    parser.add_argument("--days", type=int, default=7, help="回看最近多少天的单集（默认 7 天）")
    parser.add_argument("--dry-run", action="store_true", help="只打印周报，不发送钉钉/企微")
    parser.add_argument("--force", action="store_true", help="忽略已收录去重，强制重新汇总")
    return parser


def run(args: argparse.Namespace) -> int:
    now = datetime.now(timezone.utc)
    now_cn = now.astimezone(SHANGHAI)
    shows = load_shows(Path(args.config))
    if not shows:
        raise RuntimeError("播客配置为空，请检查 config/podcast_sources.yaml")

    state_dir = Path(os.getenv("PODCAST_STATE_DIR", "data/podcast_digest"))
    state_path = state_dir / "state.json"
    state = load_state(state_path)
    seen_ids = set(state.get("seen_ids") or [])
    recommended_ids = {int(x) for x in (state.get("recommended_ids") or []) if str(x).isdigit()}

    recent = collect_recent_episodes(shows, now=now, lookback_days=max(1, args.days))
    target = recent if args.force else [ep for ep in recent if ep.episode_id not in seen_ids]
    if not target:
        LOGGER.info("最近 %d 天没有新的播客单集，本轮保持静默", args.days)
        return 0

    subscribed_ids = {s.apple_id for s in shows if s.apple_id}
    exclude_keywords = load_exclude_keywords(Path(args.config))
    discoveries = discover_top_podcasts(
        exclude_ids=subscribed_ids | recommended_ids,
        exclude_keywords=exclude_keywords,
    )

    digest = synthesize_weekly_digest(
        target,
        now_cn=now_cn,
        a_watchlist=os.getenv("STOCK_LIST", ""),
        us_watchlist=os.getenv("US_WATCHLIST", ""),
        discoveries=discoveries,
    )

    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "latest_insights.md").write_text(digest, encoding="utf-8")

    if args.dry_run:
        print(digest)
        return 0

    channels = send_markdown_notification(digest, title="每周播客投研学习")
    merged_seen = list(seen_ids | {ep.episode_id for ep in target})[-200:]
    merged_rec = list(recommended_ids | {d.apple_id for d in discoveries[:2]})[-100:]
    state["version"] = 1
    state["last_run_at"] = now.isoformat()
    state["seen_ids"] = merged_seen
    state["recommended_ids"] = merged_rec
    state["last_episodes"] = [
        {"show": ep.show_name, "title": ep.title, "date": ep.published_at.isoformat()}
        for ep in target
    ]
    save_state(state_path, state)
    LOGGER.info("%s推送播客周报成功（共 %d 期）", "/".join(channels), len(target))
    return 0


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        return run(_build_parser().parse_args())
    except Exception as exc:
        LOGGER.error("每周播客投研汇总失败: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
