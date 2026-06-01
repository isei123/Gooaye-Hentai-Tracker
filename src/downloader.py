"""Streaming HTTP downloader with Range-based resume.

- Streams in 8192-byte chunks (per ARCHITECTURE.md §2.2).
- Detects an existing partial file and sends `Range: bytes={local}-`.
- Sanitizes filenames before touching the filesystem (per CODING_RULES §1).
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

CHUNK_SIZE = 8192
DEFAULT_TIMEOUT = 30
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)

ProgressCallback = Callable[[int, Optional[int]], None]


class DownloadError(RuntimeError):
    """Raised when a download fails irrecoverably."""


_EMOJI_OR_NONBMP = re.compile(
    "["
    "\U0001F300-\U0001FAFF"  # symbols & pictographs, emoticons, etc.
    "\U00002600-\U000027BF"  # misc symbols + dingbats
    "\U0001F000-\U0001F2FF"  # mahjong / playing cards / enclosed
    "︀-️"          # variation selectors
    "\U0001F1E6-\U0001F1FF"  # regional indicators (flags)
    "]+"
)


def sanitize_filename(filename: str) -> str:
    """Strip OS-reserved characters AND emoji/symbols.

    Emoji removal matters because PyAV / libavformat (used by faster-whisper
    for audio decode) can silently fail on Windows when the input path
    contains non-BMP characters — producing zero transcribed segments.
    """
    cleaned = re.sub(r'[\/\\\:\*\?\"\<\>\|]', "_", filename)
    cleaned = _EMOJI_OR_NONBMP.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    return cleaned or "untitled"


def _guess_extension(url: str, default: str = ".mp3") -> str:
    path = urlparse(url).path
    _, ext = os.path.splitext(path)
    if ext and len(ext) <= 5:
        return ext
    return default


def build_target_path(output_dir: Path, title: str, audio_url: str) -> Path:
    """Compose `<output_dir>/<sanitized-title><ext>`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = _guess_extension(audio_url)
    safe = sanitize_filename(title)
    # Cap filename length to avoid Windows MAX_PATH issues.
    if len(safe) > 120:
        safe = safe[:120]
    return output_dir / f"{safe}{ext}"


def download(
    audio_url: str,
    target_path: Path,
    *,
    progress: Optional[ProgressCallback] = None,
) -> Path:
    """Download `audio_url` to `target_path`, resuming if a partial file exists.

    Returns the final path. Raises DownloadError on unrecoverable failure.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    mode = "wb"
    resume_from = 0

    if target_path.exists():
        resume_from = target_path.stat().st_size
        if resume_from > 0:
            headers["Range"] = f"bytes={resume_from}-"
            mode = "ab"
            logger.info(
                "Resuming download of %s from byte %d", target_path.name, resume_from
            )

    try:
        with requests.get(
            audio_url,
            headers=headers,
            stream=True,
            timeout=DEFAULT_TIMEOUT,
        ) as response:
            if response.status_code == 416:
                logger.info("File %s already complete (HTTP 416).", target_path.name)
                return target_path
            if response.status_code not in (200, 206):
                raise DownloadError(
                    f"Unexpected HTTP {response.status_code} for {audio_url}"
                )

            total_header = response.headers.get("Content-Length")
            try:
                content_length = int(total_header) if total_header else None
            except ValueError:
                content_length = None

            total_size: Optional[int]
            if response.status_code == 206 and content_length is not None:
                total_size = resume_from + content_length
            else:
                total_size = content_length

            downloaded = resume_from
            with open(target_path, mode) as fh:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress is not None:
                        progress(downloaded, total_size)
    except requests.RequestException as exc:
        raise DownloadError(f"Network error downloading {audio_url}: {exc}") from exc
    except OSError as exc:
        raise DownloadError(f"Filesystem error writing {target_path}: {exc}") from exc

    logger.info("Download complete: %s (%d bytes)", target_path, target_path.stat().st_size)
    return target_path
