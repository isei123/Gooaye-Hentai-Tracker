"""Parse an RSS podcast feed and filter episodes.

Filters supported (combinable):
  - latest_n: keep only the most recent N episodes (after sort).
  - date_from / date_to: keep episodes within an inclusive date window.
  - keyword: case-insensitive substring match on episode title.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, List, Optional

import feedparser

logger = logging.getLogger(__name__)


class FeedParseError(RuntimeError):
    """Raised when the RSS feed cannot be parsed or contains no episodes."""


@dataclass(frozen=True)
class Episode:
    title: str
    audio_url: str
    published: Optional[datetime]
    duration: Optional[str] = None
    guid: Optional[str] = None

    def published_iso(self) -> str:
        if self.published is None:
            return "unknown-date"
        return self.published.strftime("%Y-%m-%d")


def _entry_to_episode(entry) -> Optional[Episode]:
    enclosures = entry.get("enclosures") or []
    audio_url: Optional[str] = None
    for enc in enclosures:
        href = enc.get("href") or enc.get("url")
        if not href:
            continue
        mime = (enc.get("type") or "").lower()
        if mime.startswith("audio") or href.lower().endswith(
            (".mp3", ".m4a", ".aac", ".ogg", ".wav")
        ):
            audio_url = href
            break

    if audio_url is None:
        return None

    published: Optional[datetime] = None
    parsed_struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed_struct is not None:
        try:
            published = datetime(*parsed_struct[:6], tzinfo=timezone.utc)
        except (TypeError, ValueError) as exc:
            logger.debug("Skipping malformed timestamp: %s", exc)
            published = None

    title = (entry.get("title") or "untitled").strip()
    duration = entry.get("itunes_duration")
    guid = entry.get("id") or entry.get("guid")

    return Episode(
        title=title,
        audio_url=audio_url,
        published=published,
        duration=duration,
        guid=guid,
    )


def parse_feed(feed_url: str) -> List[Episode]:
    """Fetch and parse the RSS feed, returning all episodes sorted newest first."""
    logger.info("Parsing feed: %s", feed_url)
    parsed = feedparser.parse(feed_url)

    if parsed.bozo and not parsed.entries:
        reason = getattr(parsed, "bozo_exception", "unknown parse error")
        raise FeedParseError(f"Failed to parse feed {feed_url}: {reason}")

    episodes: List[Episode] = []
    for entry in parsed.entries:
        ep = _entry_to_episode(entry)
        if ep is not None:
            episodes.append(ep)

    if not episodes:
        raise FeedParseError(f"Feed {feed_url} contained no audio enclosures.")

    episodes.sort(
        key=lambda e: e.published or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    logger.info("Parsed %d episodes from %s", len(episodes), feed_url)
    return episodes


def filter_episodes(
    episodes: Iterable[Episode],
    *,
    latest_n: Optional[int] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    keyword: Optional[str] = None,
) -> List[Episode]:
    """Apply combined filters; episodes are assumed to be newest-first."""
    items = list(episodes)

    if keyword:
        needle = keyword.lower()
        items = [e for e in items if needle in e.title.lower()]

    if date_from is not None:
        items = [
            e for e in items
            if e.published is not None and e.published >= date_from
        ]
    if date_to is not None:
        items = [
            e for e in items
            if e.published is not None and e.published <= date_to
        ]

    if latest_n is not None and latest_n > 0:
        items = items[:latest_n]

    return items
