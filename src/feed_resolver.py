"""Resolve podcast platform URLs to their underlying RSS feed.

Supports: Apple Podcasts, Spotify (best-effort), SoundOn, Podcast Addict.
Strategy:
  1. If URL already looks like an RSS/Atom feed -> return as-is.
  2. Apple Podcasts -> extract numeric ID, query iTunes Lookup API.
  3. SoundOn / Podcast Addict -> scrape page for RSS link tag or iTunes ID.
  4. Spotify -> not officially resolvable; raise with guidance.
"""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

ITUNES_LOOKUP_ENDPOINT = "https://itunes.apple.com/lookup"
DEFAULT_TIMEOUT = 15
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)


class FeedResolutionError(RuntimeError):
    """Raised when an RSS feed cannot be derived from the given URL."""


# Errors we should NEVER retry — they're caller bugs, not transient network issues.
# Retrying just delays the inevitable and pollutes logs.
_NON_RETRYABLE_EXC = (
    requests.exceptions.InvalidURL,
    requests.exceptions.InvalidSchema,
    requests.exceptions.MissingSchema,
    requests.exceptions.URLRequired,
)


def _request_with_backoff(
    url: str,
    *,
    params: Optional[dict] = None,
    max_retries: int = 4,
    base_delay: float = 1.5,
) -> requests.Response:
    """GET with exponential backoff. Bails immediately on non-retryable errors."""
    last_exc: Optional[Exception] = None
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    for attempt in range(max_retries):
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=DEFAULT_TIMEOUT,
            )
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.HTTPError(
                    f"Retryable status {response.status_code} for {url}"
                )
            response.raise_for_status()
            return response
        except _NON_RETRYABLE_EXC as exc:
            raise FeedResolutionError(
                f"URL is malformed and cannot be fetched: {url!r} ({exc})"
            ) from exc
        except (requests.RequestException, requests.HTTPError) as exc:
            last_exc = exc
            delay = base_delay * (2 ** attempt) + random.uniform(0, 0.5)
            logger.warning(
                "Request to %s failed (attempt %d/%d): %s. Retrying in %.1fs",
                url, attempt + 1, max_retries, exc, delay,
            )
            time.sleep(delay)
    raise FeedResolutionError(
        f"Network request to {url} failed after {max_retries} retries: {last_exc}"
    )


def _looks_like_feed(url: str) -> bool:
    lowered = url.lower()
    return lowered.endswith((".rss", ".xml")) or "/feed" in lowered or "/rss" in lowered


def _extract_apple_id(url: str) -> Optional[str]:
    """Extract Apple Podcasts numeric ID from a podcasts.apple.com URL."""
    if "podcasts.apple.com" not in url:
        return None
    match = re.search(r"/id(\d+)", url)
    return match.group(1) if match else None


def _resolve_apple(apple_id: str) -> str:
    """Use iTunes Lookup API to fetch the feedUrl for a given podcast ID."""
    response = _request_with_backoff(
        ITUNES_LOOKUP_ENDPOINT,
        params={"id": apple_id, "entity": "podcast"},
    )
    payload = response.json()
    results = payload.get("results") or []
    if not results:
        raise FeedResolutionError(
            f"iTunes Lookup returned no results for podcast id={apple_id}"
        )
    feed_url = results[0].get("feedUrl")
    if not feed_url:
        raise FeedResolutionError(
            f"iTunes Lookup result for id={apple_id} did not contain feedUrl"
        )
    return feed_url


_RSS_LINK_PATTERNS = (
    re.compile(
        r'<link[^>]+type=["\']application/rss\+xml["\'][^>]+href=["\']([^"\']+)["\']',
        re.IGNORECASE,
    ),
    re.compile(
        r'<link[^>]+href=["\']([^"\']+)["\'][^>]+type=["\']application/rss\+xml["\']',
        re.IGNORECASE,
    ),
)


def _scrape_rss_link(page_url: str) -> Optional[str]:
    """Scrape an HTML page for a <link rel="alternate" type="application/rss+xml">."""
    response = _request_with_backoff(page_url)
    html = response.text
    for pattern in _RSS_LINK_PATTERNS:
        match = pattern.search(html)
        if match:
            return match.group(1)
    return None


_URL_SHAPE = re.compile(r"^https?://[^\s]+$", re.IGNORECASE)


def _validate_url_shape(url: str) -> str:
    """Fast structural check — reject obviously bogus inputs before network I/O.

    Catches the common 'pasted a log line as the URL' mistake: multi-line text,
    embedded whitespace, or missing http(s) scheme.
    """
    if not url or not isinstance(url, str):
        raise FeedResolutionError("URL must be a non-empty string.")
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\n", "\r", "\t")):
        raise FeedResolutionError(
            "URL contains newlines or tabs — did you paste a log line by mistake?"
        )
    if not _URL_SHAPE.match(cleaned):
        raise FeedResolutionError(
            f"URL must start with http:// or https:// and contain no whitespace. "
            f"Got: {cleaned[:80]!r}"
        )
    return cleaned


def resolve_to_feed(url: str) -> str:
    """Resolve any supported podcast URL to its canonical RSS feed URL.

    Raises:
        FeedResolutionError: when the URL cannot be resolved.
    """
    url = _validate_url_shape(url)

    if _looks_like_feed(url):
        logger.info("URL %s already looks like a feed; using as-is.", url)
        return url

    host = (urlparse(url).hostname or "").lower()

    if "podcasts.apple.com" in host or "itunes.apple.com" in host:
        apple_id = _extract_apple_id(url)
        if not apple_id:
            raise FeedResolutionError(
                f"Unable to extract Apple Podcast ID from URL: {url}"
            )
        logger.info("Resolving Apple Podcast id=%s via iTunes Lookup", apple_id)
        return _resolve_apple(apple_id)

    if "open.spotify.com" in host or "spotify.com" in host:
        raise FeedResolutionError(
            "Spotify does not expose RSS feeds directly. "
            "Please find the show on Apple Podcasts or provide the original RSS URL."
        )

    if "sndn.link" in host or "soundon.fm" in host or "podcastaddict.com" in host:
        logger.info("Attempting to scrape RSS <link> tag from %s", url)
        scraped = _scrape_rss_link(url)
        if scraped:
            return scraped
        raise FeedResolutionError(
            f"Could not locate an RSS <link> tag on {url}; "
            "please provide the original RSS URL."
        )

    # Generic fallback: try to scrape any RSS link tag.
    logger.info("Unknown host %s; attempting generic RSS scrape", host)
    scraped = _scrape_rss_link(url)
    if scraped:
        return scraped

    raise FeedResolutionError(
        f"Unsupported or unrecognized podcast URL: {url}. "
        "Provide an Apple Podcasts URL or the original RSS feed URL."
    )
