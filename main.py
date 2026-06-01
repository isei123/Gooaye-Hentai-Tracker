"""Headless podcast transcription pipeline.

Resolves the configured Podcast Addict show URL, picks the newest episode,
downloads its audio, and transcribes it to a .txt file under ./output.
No GUI, no prompts; safe defaults are baked in (skip if transcript exists,
auto-fallback to CPU if GPU is unusable).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

from src import (
    downloader,
    feed_parser,
    feed_resolver,
    postprocess,
    transcriber,
)

PODCAST_URL = "https://podcastaddict.com/podcast/gooaye/3370525"

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DOWNLOADS_DIR = PROJECT_ROOT / "downloads"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = PROJECT_ROOT / "models"
TERMS_CSV = DATA_DIR / "terms.csv"

os.environ.setdefault("HF_HOME", str(MODELS_DIR))
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("main")


def _target_mp3(ep: feed_parser.Episode) -> Path:
    return downloader.build_target_path(
        DOWNLOADS_DIR, f"{ep.published_iso()} {ep.title}", ep.audio_url
    )


def _target_txt(ep: feed_parser.Episode) -> Path:
    return OUTPUT_DIR / (_target_mp3(ep).stem + ".txt")


def _pick_runtime() -> tuple[str, str, Optional[str]]:
    """Diagnose GPU; fall back to CPU automatically if not usable.

    Returns (device, compute_type, fallback_reason).
    """
    diag = transcriber.diagnose_environment()
    logger.info("GPU diagnosis: %s", diag.summary())
    if diag.usable:
        return "cuda", transcriber.DEFAULT_COMPUTE_TYPE, None

    bits = []
    if diag.cuda_device_count == 0:
        bits.append("no CUDA device visible")
    if not diag.cublas_loaded:
        bits.append("cublas64_12.dll cannot be loaded")
    if not diag.cudnn_loaded:
        bits.append("cuDNN 9 runtime cannot be loaded")
    reason = "; ".join(bits) or "GPU not usable"
    logger.warning("GPU unusable (%s); falling back to CPU.", reason)
    return "cpu", transcriber.CPU_FALLBACK_COMPUTE, reason


def _log_progress(label: str):
    """Build a progress callback that logs at ~10% increments."""
    state = {"last": -1}

    def cb(done, total):
        if isinstance(done, float) and (total is None or isinstance(total, str)):
            pct = max(0.0, min(1.0, done)) * 100
            status = total or ""
            bucket = int(pct) // 10
            if bucket != state["last"]:
                state["last"] = bucket
                logger.info("%s: %.0f%% %s", label, pct, status)
            return
        if total:
            pct = int(done * 100 / total)
            bucket = pct // 10
            if bucket != state["last"]:
                state["last"] = bucket
                logger.info("%s: %d%% (%d/%d bytes)", label, pct, done, total)

    return cb


def run(url: str = PODCAST_URL, language: Optional[str] = None) -> int:
    logger.info("HF_HOME = %s", os.environ.get("HF_HOME"))
    logger.info("Resolving URL -> RSS: %s", url)
    feed_url = feed_resolver.resolve_to_feed(url)
    logger.info("RSS: %s", feed_url)

    episodes = feed_parser.parse_feed(feed_url)
    if not episodes:
        logger.error("No episodes found in feed.")
        return 2
    latest = episodes[0]
    logger.info("Latest episode: %s  (%s)", latest.title, latest.published_iso())

    target_audio = _target_mp3(latest)
    output_txt = _target_txt(latest)
    if output_txt.exists():
        logger.info("Transcript already exists, skipping: %s", output_txt)
        return 0

    device, compute_type, fallback_reason = _pick_runtime()

    def model_progress(pct: float, status: str) -> None:
        logger.info("Model: %.0f%% %s", max(0.0, min(1.0, pct)) * 100, status)

    tx = transcriber.Transcriber(
        device=device,
        compute_type=compute_type,
        allow_cpu_fallback=False,
        model_download_progress=model_progress,
    )

    terms = transcriber.load_terms(TERMS_CSV)
    initial_prompt = transcriber.build_initial_prompt(terms)
    if initial_prompt:
        logger.info("initial_prompt seeded with %d term(s).", len(terms))

    logger.info("Downloading -> %s", target_audio)
    downloader.download(
        latest.audio_url, target_audio, progress=_log_progress("Download")
    )

    def tx_progress(pct: float, status: str) -> None:
        bucket = int(max(0.0, min(1.0, pct)) * 10)
        if bucket != tx_progress._last:  # type: ignore[attr-defined]
            tx_progress._last = bucket  # type: ignore[attr-defined]
            logger.info("Transcribe: %.0f%% %s", pct * 100, status)
    tx_progress._last = -1  # type: ignore[attr-defined]

    segments = tx.transcribe_stream(
        target_audio,
        language=language,
        initial_prompt=initial_prompt or None,
        progress=tx_progress,
    )

    def tee():
        for seg in segments:
            logger.info("%s", seg)
            yield seg

    postprocess.stream_to_file(tee(), output_txt, TERMS_CSV)
    logger.info("Transcript saved -> %s", output_txt)

    local = tx.local_model_dir
    if local and local.exists():
        size_mb = sum(p.stat().st_size for p in local.rglob("*") if p.is_file()) / (1024 * 1024)
        weights = f"{local} ({size_mb:.1f} MB)"
    else:
        weights = transcriber.describe_model_storage(tx.hf_home, tx.model_name)
    logger.info("-" * 60)
    logger.info(
        "Model: %s | device=%s compute_type=%s batch_size=%s",
        tx.model_name, tx.effective_device or "?",
        tx.effective_compute_type or "?", tx.batch_size,
    )
    if tx.fallback_reason or fallback_reason:
        logger.info("Fallback: %s", tx.fallback_reason or fallback_reason)
    logger.info("Weights: %s", weights)
    logger.info("HF_HOME: %s", tx.hf_home)
    logger.info("Transcripts dir: %s", OUTPUT_DIR)
    return 0


def main() -> None:
    try:
        sys.exit(run())
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
