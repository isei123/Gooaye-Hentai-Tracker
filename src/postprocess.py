"""Streaming terminology post-processor.

Reads `data/terms.csv` (source,target) and compiles them into ONE regex.
Uses `\b` for ASCII tokens; for CJK source terms (no word boundary), falls
back to plain longest-match alternation (which is safe — `re` honors the
order of alternatives only insofar as it is leftmost-longest, so we sort
sources by descending length).
"""

from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Iterable, List, Tuple

logger = logging.getLogger(__name__)

_ASCII_TOKEN = re.compile(r"^[\x00-\x7f]+$")


class PostProcessError(RuntimeError):
    """Raised when the terminology map cannot be loaded."""


def _load_term_pairs(terms_csv: Path) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    if not terms_csv.exists():
        logger.warning("terms.csv not found at %s; post-processing is a no-op.", terms_csv)
        return pairs

    try:
        # utf-8-sig: tolerate a BOM (Excel adds one when saving CSV as UTF-8).
        with open(terms_csv, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or "source" not in reader.fieldnames \
                    or "target" not in reader.fieldnames:
                raise PostProcessError(
                    f"{terms_csv} must have 'source' and 'target' columns."
                )
            for row in reader:
                src = (row.get("source") or "").strip()
                tgt = (row.get("target") or "").strip()
                if not src or not tgt or src == tgt:
                    continue
                pairs.append((src, tgt))
    except OSError as exc:
        raise PostProcessError(f"Failed to read {terms_csv}: {exc}") from exc

    # Longest-first => avoid prefix shadowing within a single alternation.
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    return pairs


def build_replacer(terms_csv: Path):
    """Compile a single regex from the term map.

    Returns a callable `replace(text: str) -> str`. If the map is empty,
    the returned callable is the identity function.
    """
    pairs = _load_term_pairs(terms_csv)
    if not pairs:
        return lambda text: text

    mapping = {src: tgt for src, tgt in pairs}

    alternatives: List[str] = []
    for src, _ in pairs:
        if _ASCII_TOKEN.match(src):
            alternatives.append(rf"\b{re.escape(src)}\b")
        else:
            alternatives.append(re.escape(src))

    pattern = re.compile("|".join(alternatives), flags=re.IGNORECASE)

    def replace(text: str) -> str:
        return pattern.sub(
            lambda m: mapping.get(m.group(0), mapping.get(m.group(0).lower(), m.group(0))),
            text,
        )

    return replace


def stream_to_file(
    segments: Iterable[str],
    output_path: Path,
    terms_csv: Path,
    *,
    line_separator: str = "\n",
) -> Path:
    """Apply term replacement to each segment and stream-write to disk.

    Each segment is written immediately (line-by-line) — no full-transcript
    buffering, per CODING_RULES §2.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    replacer = build_replacer(terms_csv)

    written = 0
    try:
        with open(output_path, "w", encoding="utf-8") as fh:
            for raw in segments:
                if not raw:
                    continue
                cleaned = replacer(raw)
                fh.write(cleaned)
                fh.write(line_separator)
                fh.flush()
                written += 1
    except OSError as exc:
        raise PostProcessError(f"Failed to write transcript to {output_path}: {exc}") from exc

    logger.info("Wrote %d segments -> %s", written, output_path)
    return output_path
