# -*- coding: utf-8 -*-

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from scripts.podcast_weekly_digest import (
    DEFAULT_CONFIG_PATH,
    Episode,
    PodcastShow,
    collect_recent_episodes,
    discover_top_podcasts,
    load_exclude_keywords,
    load_shows,
    synthesize_weekly_digest,
)


def test_load_default_podcast_sources_contains_cn_and_en_shows() -> None:
    shows = load_shows(DEFAULT_CONFIG_PATH)
    names = [s.name for s in shows]
    assert len(shows) == 7
    assert any("晚点聊" in n for n in names)
    assert any("非共识的20分钟" in n for n in names)
    assert any("Wanderers" in n for n in names)
    assert any("1000x" in n for n in names)
    assert any("Odd Lots" in n for n in names)


def test_collect_recent_episodes_filters_by_lookback_window() -> None:
    class _Resp:
        def raise_for_status(self) -> None:
            return None

        @staticmethod
        def json() -> dict:
            return {
                "results": [
                    {"wrapperType": "collection"},
                    {
                        "wrapperType": "podcastEpisode",
                        "trackId": 101,
                        "trackName": "最新一期：芯片与超市分化",
                        "releaseDate": "2026-12-02T01:00:00Z",
                        "description": "讨论英伟达与Costco的分化。",
                    },
                    {
                        "wrapperType": "podcastEpisode",
                        "trackId": 100,
                        "trackName": "很早以前的一期",
                        "releaseDate": "2026-10-01T01:00:00Z",
                        "description": "旧内容",
                    },
                ]
            }

    class _Session:
        def get(self, *_args, **_kwargs) -> _Resp:
            return _Resp()

    show = PodcastShow(name="非共识的20分钟", apple_id=6802156175)
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    episodes = collect_recent_episodes([show], now=now, lookback_days=7, session=_Session())

    assert len(episodes) == 1
    assert episodes[0].title == "最新一期：芯片与超市分化"


def test_synthesize_weekly_digest_uses_llm_and_falls_back(monkeypatch) -> None:
    ep = Episode(
        show_name="非共识的20分钟",
        episode_id="apple:6802156175:101",
        title="芯片与超市分化",
        published_at=datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc),
        description="11月芯片回调、消费超市走强。",
    )
    now_cn = datetime(2026, 12, 3, 20, 0, tzinfo=timezone.utc)

    # Without any API key -> clean fallback digest
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEYS", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEYS", raising=False)
    fallback = synthesize_weekly_digest([ep], now_cn=now_cn)
    assert "本周播客投研学习" in fallback
    assert "芯片与超市分化" in fallback

    # With DeepSeek key -> calls DeepSeek endpoint
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-deepseek")
    captured = {}

    class _LLMResp:
        def raise_for_status(self) -> None:
            return None

        @staticmethod
        def json() -> dict:
            return {
                "choices": [
                    {"message": {"content": "### 🎧 本周播客投研学习｜12-03\n- 芯片波动大，消费防御更稳"}}
                ]
            }

    class _LLMSession:
        def post(self, url, *, headers, json, timeout) -> _LLMResp:
            captured["url"] = url
            captured["model"] = json["model"]
            captured["max_tokens"] = json["max_tokens"]
            return _LLMResp()

    result = synthesize_weekly_digest([ep], now_cn=now_cn, session=_LLMSession())
    assert captured["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert captured["model"] == "deepseek-chat"
    assert captured["max_tokens"] >= 4096
    assert "消费防御更稳" in result


def test_discover_top_podcasts_filters_short_and_excluded_shows() -> None:
    excludes = load_exclude_keywords(DEFAULT_CONFIG_PATH)
    assert "声动早咖啡" in excludes
    assert "知行小酒馆" in excludes

    class _ChartResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _Session:
        def get(self, url: str, params=None, **_kwargs) -> _ChartResp:
            if "toppodcasts" in url:
                return _ChartResp(
                    {
                        "feed": {
                            "entry": [
                                {"id": {"attributes": {"im:id": "1"}}, "im:name": {"label": "声动早咖啡"}, "im:artist": {"label": "A"}},
                                {"id": {"attributes": {"im:id": "2"}}, "im:name": {"label": "15分钟短新闻"}, "im:artist": {"label": "B"}},
                                {"id": {"attributes": {"im:id": "3"}}, "im:name": {"label": "深度商业长访谈"}, "im:artist": {"label": "C"}},
                            ]
                        }
                    }
                )
            pid = int((params or {}).get("id", 0))
            ms = 15 * 60_000 if pid == 2 else 65 * 60_000
            return _ChartResp({"results": [{"wrapperType": "podcastEpisode", "trackTimeMillis": ms}]})

    picks = discover_top_podcasts(
        exclude_ids=set(),
        exclude_keywords=excludes,
        min_avg_minutes=35.0,
        max_candidates=4,
        session=_Session(),
    )
    assert len(picks) == 1
    assert picks[0].name == "深度商业长访谈"
    assert picks[0].avg_minutes == 65.0
