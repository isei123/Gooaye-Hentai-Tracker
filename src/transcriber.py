"""GPU-accelerated transcription via faster-whisper BatchedInferencePipeline.

Configuration (per ARCHITECTURE.md §2.3):
  - model: large-v3
  - compute_type: int8_float16   (Tensor-Core friendly on RTX 3060)
  - batch_size: 16               (saturates 12 GB VRAM)
  - vad_filter: True             (Silero VAD trims silence -> less hallucination)

Iterators returned by faster-whisper are streamed segment-by-segment (NEVER list()'d,
per CODING_RULES §2).

DEBUG FLOW (run on every model init):
  1. diagnose_environment() probes CUDA device count, locates / pre-loads
     cublas64_12.dll and cudnn_ops*64_9.dll. Result dict goes to the logger
     (and therefore the UI panel).
  2. If user asks for device='cuda' but the diagnostic says GPU is not usable,
     _resolve_runtime_target() degrades to device='cpu', compute_type='int8'
     with a prominent log line. The fix instructions (pip install nvidia-...)
     are printed alongside.
  3. Actual (device, compute_type) used by CTranslate2 is exposed as
     `Transcriber.effective_device` / `effective_compute_type` so the UI can
     report what really ran.
"""

from __future__ import annotations

import csv
import ctypes
import hashlib
import logging
import os
import shutil
import site
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

ProgressCallback = Callable[[float, str], None]  # (pct 0-1, status text) -> None

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "large-v3"
DEFAULT_DEVICE = "cuda"
DEFAULT_COMPUTE_TYPE = "int8_float16"
DEFAULT_BATCH_SIZE = 16
PROMPT_TOKEN_CAP = 200

CPU_FALLBACK_COMPUTE = "int8"

# Whisper emits Simplified Chinese (zh-CN) for Mandarin audio by default.
# `s2twp` = Simplified -> Traditional Chinese (Taiwan variant, with phrase mapping).
DEFAULT_OPENCC_CONFIG = "s2twp"


def _build_opencc_converter(config: str = DEFAULT_OPENCC_CONFIG):
    """Lazy-load an OpenCC converter; None means conversion is disabled.

    Safe to apply to non-CJK text: ASCII passes through unchanged.
    """
    try:
        from opencc import OpenCC
    except ImportError:
        logger.warning(
            "opencc is not installed; transcripts will be in whichever script "
            "Whisper emits (typically Simplified Chinese for Mandarin audio). "
            "Run `pip install opencc-python-reimplemented` to enable Traditional "
            "Chinese conversion."
        )
        return None
    try:
        cc = OpenCC(config)
    except Exception as exc:
        logger.warning("OpenCC(%s) init failed: %s", config, exc)
        return None
    logger.info("OpenCC enabled: %s (Simplified -> Traditional Chinese).", config)
    return cc

# Per-platform DLL/so names CTranslate2 needs for CUDA execution.
if sys.platform.startswith("win"):
    _CUBLAS_LIB = "cublas64_12.dll"
    _CUDNN_LIBS = (
        "cudnn_ops_infer64_9.dll",
        "cudnn_ops64_9.dll",  # cuDNN 9 unified name in some releases
        "cudnn_cnn_infer64_9.dll",
    )
else:
    _CUBLAS_LIB = "libcublas.so.12"
    _CUDNN_LIBS = ("libcudnn_ops.so.9", "libcudnn.so.9")


class TranscriptionError(RuntimeError):
    """Raised when transcription cannot complete."""


# ---------- Terminology / prompt helpers ----------

def load_terms(terms_csv: Path) -> List[str]:
    """Load the `source` column from data/terms.csv as prompt-seed vocabulary."""
    if not terms_csv.exists():
        logger.warning("terms.csv not found at %s; skipping initial_prompt seeding.", terms_csv)
        return []
    terms: List[str] = []
    # utf-8-sig: tolerate a BOM (Excel adds one when saving CSV as UTF-8).
    with open(terms_csv, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            source = (row.get("source") or "").strip()
            target = (row.get("target") or "").strip()
            chosen = target or source
            if chosen:
                terms.append(chosen)
    return terms


def build_initial_prompt(terms: List[str], max_chars: int = PROMPT_TOKEN_CAP) -> str:
    if not terms:
        return ""
    buf: List[str] = []
    used = 0
    for term in terms:
        addition = len(term) + 2
        if used + addition > max_chars:
            break
        buf.append(term)
        used += addition
    return "、".join(buf)


# ---------- Environment diagnostics ----------

@dataclass
class CudaDiagnostic:
    cuda_device_count: int = 0
    cublas_loaded: bool = False
    cudnn_loaded: bool = False
    extra_dll_dirs: List[str] = field(default_factory=list)
    missing_libs: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.cuda_device_count > 0 and self.cublas_loaded and self.cudnn_loaded

    def summary(self) -> str:
        bits = [
            f"cuda_devices={self.cuda_device_count}",
            f"cublas={'OK' if self.cublas_loaded else 'MISSING'}",
            f"cudnn={'OK' if self.cudnn_loaded else 'MISSING'}",
        ]
        if self.extra_dll_dirs:
            bits.append(f"added_dll_dirs={len(self.extra_dll_dirs)}")
        if self.missing_libs:
            bits.append("missing=" + ",".join(self.missing_libs))
        return " ".join(bits)


def _nvidia_pip_bin_dirs() -> List[Path]:
    """Find nvidia-* pip-installed lib dirs (cublas, cudnn) under site-packages.

    Users who run `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` end up with
    DLLs in site-packages/nvidia/<lib>/bin (Windows) or .../lib (Linux), which
    are NOT on PATH by default. We surface them so we can register search dirs.
    """
    candidates: List[Path] = []
    seen: set = set()
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    if hasattr(sys, "prefix"):
        roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    for root in roots:
        root_p = Path(root)
        if not root_p.is_dir() or str(root_p) in seen:
            continue
        seen.add(str(root_p))
        nvidia_root = root_p / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for sub in nvidia_root.iterdir():
            for leaf in ("bin", "lib"):
                d = sub / leaf
                if d.is_dir():
                    candidates.append(d)
    return candidates


def _register_dll_search_dirs(dirs: List[Path]) -> List[str]:
    """Windows-only: prepend dirs to the DLL search path so CTranslate2 finds them."""
    registered: List[str] = []
    if not sys.platform.startswith("win"):
        return registered
    add = getattr(os, "add_dll_directory", None)
    if add is None:
        return registered
    for d in dirs:
        try:
            add(str(d))
            registered.append(str(d))
        except OSError as exc:
            logger.debug("add_dll_directory(%s) failed: %s", d, exc)
    return registered


def _try_load_lib(name: str) -> bool:
    try:
        if sys.platform.startswith("win"):
            ctypes.WinDLL(name)
        else:
            ctypes.CDLL(name)
        return True
    except OSError:
        return False


def diagnose_environment() -> CudaDiagnostic:
    """Probe CUDA / cuBLAS / cuDNN. Side effect: register nvidia pip DLL dirs."""
    diag = CudaDiagnostic()

    # 1. Register pip-installed nvidia lib dirs into the DLL search path FIRST
    # so the subsequent load probes use them.
    pip_dirs = _nvidia_pip_bin_dirs()
    diag.extra_dll_dirs = _register_dll_search_dirs(pip_dirs)
    if pip_dirs and not diag.extra_dll_dirs and sys.platform.startswith("win"):
        diag.notes.append("Found nvidia/* pip dirs but os.add_dll_directory unavailable.")

    # 2. Ask CTranslate2 how many CUDA devices it can see.
    try:
        import ctranslate2
        try:
            diag.cuda_device_count = int(ctranslate2.get_cuda_device_count())
        except Exception as exc:  # CT2 raises if CUDA isn't compiled in
            diag.notes.append(f"ctranslate2.get_cuda_device_count: {exc}")
    except ImportError:
        diag.notes.append("ctranslate2 not installed (install faster-whisper).")

    # 3. Try loading the libraries CT2 will dlopen at model construction time.
    diag.cublas_loaded = _try_load_lib(_CUBLAS_LIB)
    if not diag.cublas_loaded:
        diag.missing_libs.append(_CUBLAS_LIB)

    cudnn_any = False
    for name in _CUDNN_LIBS:
        if _try_load_lib(name):
            cudnn_any = True
            break
    diag.cudnn_loaded = cudnn_any
    if not cudnn_any:
        diag.missing_libs.append("cudnn(9)")

    logger.info("CUDA diagnostic: %s", diag.summary())
    for note in diag.notes:
        logger.info("CUDA diagnostic note: %s", note)
    return diag


def _resolve_runtime_target(
    requested_device: str,
    requested_compute: str,
    diag: CudaDiagnostic,
) -> Tuple[str, str, Optional[str]]:
    """Decide the (device, compute_type) we will actually pass to CT2.

    Returns (device, compute_type, fallback_reason). fallback_reason is None
    when no change was made.
    """
    if requested_device != "cuda":
        return requested_device, requested_compute, None
    if diag.usable:
        return requested_device, requested_compute, None

    reasons = []
    if diag.cuda_device_count == 0:
        reasons.append("no CUDA device visible to CTranslate2")
    if not diag.cublas_loaded:
        reasons.append(f"{_CUBLAS_LIB} not loadable")
    if not diag.cudnn_loaded:
        reasons.append("cuDNN 9 runtime not loadable")
    reason = "; ".join(reasons) or "GPU not usable"
    return "cpu", CPU_FALLBACK_COMPUTE, reason


def cuda_fix_hint() -> str:
    return (
        "To enable GPU acceleration on Windows, install the matching NVIDIA "
        "runtime libraries into your venv:\n"
        "    pip install nvidia-cublas-cu12 nvidia-cudnn-cu12\n"
        "Or install CUDA Toolkit 12.x + cuDNN 9 system-wide and ensure their "
        "bin\\ folders are on PATH."
    )


# ---------- Model download (Windows-symlink-safe) ----------

# Mirrors faster_whisper.utils._MODELS — keep in sync for any short names we
# want to support. Anything with "/" in it is treated as a literal HF repo id.
_FASTER_WHISPER_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large": "Systran/faster-whisper-large-v3",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
}


def _resolve_repo_id(model_name: str) -> str:
    if "/" in model_name:
        return model_name
    repo = _FASTER_WHISPER_REPOS.get(model_name)
    if not repo:
        raise TranscriptionError(
            f"Unknown short model name '{model_name}'. "
            f"Use one of {sorted(_FASTER_WHISPER_REPOS.keys())} "
            f"or a full HuggingFace repo id like 'Systran/faster-whisper-large-v3'."
        )
    return repo


def ensure_model_downloaded(
    model_name: str,
    hf_home: Path,
    progress: Optional[ProgressCallback] = None,
) -> Path:
    """Download model weights to a flat local dir — bypasses Windows symlinks.

    WinError 1314 (`A required privilege is not held by the client`) happens
    because HuggingFace Hub's default cache layout writes files to `blobs/`
    and creates relative symlinks under `snapshots/<hash>/`. On Windows,
    creating symlinks needs admin rights OR Developer Mode. We sidestep this
    by calling snapshot_download with `local_dir=...` so files are written
    directly (copied) into a flat directory.
    """
    repo_id = _resolve_repo_id(model_name)
    target_dir = hf_home / "models" / repo_id.replace("/", "--")
    target_dir.mkdir(parents=True, exist_ok=True)

    # If the model.bin already exists and is non-empty, assume it's done.
    if (target_dir / "model.bin").exists() and (target_dir / "model.bin").stat().st_size > 0:
        logger.info("Model already present at %s", target_dir)
        if progress:
            progress(1.0, "Model already cached")
        return target_dir

    if progress:
        progress(0.0, f"Downloading model weights for {repo_id}…")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise TranscriptionError(
            "huggingface_hub is required to download the model. "
            "Install it via `pip install huggingface_hub`."
        ) from exc

    logger.info("Downloading %s -> %s (no symlinks)", repo_id, target_dir)
    try:
        # `local_dir_use_symlinks=False` was deprecated in newer hub versions
        # (default is now copy-mode). Try old then new signature.
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target_dir),
                local_dir_use_symlinks=False,
            )
        except TypeError:
            snapshot_download(repo_id=repo_id, local_dir=str(target_dir))
    except Exception as exc:
        raise TranscriptionError(
            f"Failed to download {repo_id} into {target_dir}: {exc}"
        ) from exc

    if progress:
        progress(1.0, "Model downloaded")
    return target_dir


# ---------- Model storage ----------

def get_default_hf_home(project_root: Path) -> Path:
    """Use project-local models/ unless HF_HOME is already set externally."""
    existing = os.environ.get("HF_HOME")
    if existing:
        return Path(existing)
    return project_root / "models"


def _dir_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for p in root.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def describe_model_storage(hf_home: Path, model_name: str) -> str:
    """Human-readable summary of where the model lives + size on disk."""
    if not hf_home.exists():
        return f"HF_HOME={hf_home} (not yet populated)"
    # HuggingFace cache layout: <hf_home>/hub/models--Systran--faster-whisper-large-v3
    hub = hf_home / "hub"
    match: Optional[Path] = None
    if hub.exists():
        needle = model_name.replace("/", "--").lower()
        for d in hub.iterdir():
            if needle in d.name.lower() or model_name.split("/")[-1].lower() in d.name.lower():
                match = d
                break
    target = match or hf_home
    size_mb = _dir_size_bytes(target) / (1024 * 1024)
    return f"{target} ({size_mb:.1f} MB)"


# ---------- Transcriber ----------

class Transcriber:
    """Lazy wrapper around faster-whisper's BatchedInferencePipeline."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        device: str = DEFAULT_DEVICE,
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        hf_home: Optional[str] = None,
        allow_cpu_fallback: bool = True,
        model_download_progress: Optional[ProgressCallback] = None,
        convert_to_traditional: bool = True,
        opencc_config: str = DEFAULT_OPENCC_CONFIG,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.requested_compute_type = compute_type
        self.batch_size = batch_size
        self.allow_cpu_fallback = allow_cpu_fallback
        self._model_download_progress = model_download_progress
        self._cc = _build_opencc_converter(opencc_config) if convert_to_traditional else None
        self.opencc_config = opencc_config if self._cc is not None else None

        # Resolved at pipeline init; expose for UI reporting.
        self.effective_device: Optional[str] = None
        self.effective_compute_type: Optional[str] = None
        self.fallback_reason: Optional[str] = None
        self.local_model_dir: Optional[Path] = None

        # HF_HOME goes through os.environ so faster-whisper / huggingface_hub see it.
        if hf_home:
            os.environ["HF_HOME"] = hf_home
        self.hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))

        self._pipeline = None

    # Backwards-compat for the UI's cache-invalidation check.
    @property
    def device(self) -> str:
        return self.effective_device or self.requested_device

    @property
    def compute_type(self) -> str:
        return self.effective_compute_type or self.requested_compute_type

    def _ensure_pipeline(self):
        """Resolve device, download weights, load model.

        Device selection rule (after the UI's preflight already prompted the
        user): trust whatever `requested_device` is set to. The UI is the only
        place that owns the "ask the human for consent" decision.
        """
        if self._pipeline is not None:
            return self._pipeline
        try:
            from faster_whisper import BatchedInferencePipeline, WhisperModel
        except ImportError as exc:
            raise TranscriptionError(
                "faster-whisper is not installed. "
                "Run `pip install -r requirements.txt`."
            ) from exc

        device = self.requested_device
        compute_type = self.requested_compute_type

        # int8_float16 is CUDA-only. If caller picked CPU, force a valid combo.
        if device == "cpu" and compute_type == "int8_float16":
            compute_type = CPU_FALLBACK_COMPUTE

        # Step 1: download weights to a flat dir (works without Windows admin).
        local_dir = ensure_model_downloaded(
            self.model_name, self.hf_home, progress=self._model_download_progress,
        )
        self.local_model_dir = local_dir

        self.effective_device = device
        self.effective_compute_type = compute_type

        logger.info(
            "Loading WhisperModel from %s on device=%s compute_type=%s",
            local_dir, device, compute_type,
        )
        try:
            base_model = WhisperModel(
                str(local_dir),
                device=device,
                compute_type=compute_type,
            )
        except Exception as exc:
            hint = ""
            if device == "cuda" and self._looks_like_cuda_runtime_error(exc):
                hint = " " + cuda_fix_hint()
            raise TranscriptionError(
                f"Failed to load WhisperModel from {local_dir} on {device}: {exc}.{hint}"
            ) from exc

        self._pipeline = BatchedInferencePipeline(model=base_model)
        return self._pipeline

    def _ensure_decoder_safe_path(self, audio_path: Path) -> Path:
        try:
            str(audio_path).encode("ascii")
            return audio_path
        except UnicodeEncodeError:
            digest = hashlib.sha1(str(audio_path).encode("utf-8")).hexdigest()[:8]
            staged = Path(tempfile.gettempdir()) / f"podcast_{digest}{audio_path.suffix}"
            if not staged.exists() or staged.stat().st_size != audio_path.stat().st_size:
                logger.info("Staging non-ASCII path %s -> %s", audio_path, staged)
                shutil.copy2(audio_path, staged)
            return staged

    def _looks_like_cuda_runtime_error(self, exc: BaseException) -> bool:
        msg = str(exc).lower()
        return any(tag in msg for tag in (
            "cublas", "cudnn", "cuda", "no kernel image", "cublaslt",
        ))

    def _transcribe_once(
        self,
        decode_path: Path,
        *,
        language: Optional[str],
        initial_prompt: Optional[str],
    ):
        pipeline = self._ensure_pipeline()
        runtime_batch = self.batch_size if self.effective_device == "cuda" else 1
        if runtime_batch != self.batch_size:
            logger.info(
                "Reducing batch_size %d -> %d for CPU execution.",
                self.batch_size, runtime_batch,
            )
        return pipeline.transcribe(
            str(decode_path),
            batch_size=runtime_batch,
            vad_filter=True,
            language=language,
            initial_prompt=initial_prompt or None,
        )

    def transcribe_stream(
        self,
        audio_path: Path,
        *,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
        progress: Optional[ProgressCallback] = None,
    ) -> Iterator[str]:
        decode_path = self._ensure_decoder_safe_path(audio_path)
        self._ensure_pipeline()  # may trigger model download via callback
        logger.info(
            "Transcribing %s on %s/%s (batch_size=%d, vad=True, lang=%s)",
            decode_path, self.effective_device, self.effective_compute_type,
            self.batch_size, language or "auto",
        )
        if progress:
            progress(0.0, f"Transcribing on {self.effective_device}…")

        try:
            segments, info = self._transcribe_once(
                decode_path, language=language, initial_prompt=initial_prompt,
            )
        except Exception as exc:
            self._pipeline = None
            hint = " " + cuda_fix_hint() if self._looks_like_cuda_runtime_error(exc) else ""
            raise TranscriptionError(
                f"BatchedInferencePipeline.transcribe failed for {decode_path}: {exc}.{hint}"
            ) from exc

        duration = float(getattr(info, "duration", 0.0)) or 0.0
        logger.info(
            "Detected language=%s (prob=%.2f), duration=%.1fs",
            getattr(info, "language", "?"),
            getattr(info, "language_probability", 0.0),
            duration,
        )

        emitted = 0
        try:
            for segment in segments:
                text = (segment.text or "").strip()
                if text:
                    if self._cc is not None:
                        text = self._cc.convert(text)
                    emitted += 1
                    yield text
                if progress and duration > 0:
                    pct = min(1.0, max(0.0, float(getattr(segment, "end", 0.0)) / duration))
                    progress(pct, f"Transcribing {pct*100:.0f}% on {self.effective_device}")
        except Exception as exc:
            self._pipeline = None
            hint = " " + cuda_fix_hint() if self._looks_like_cuda_runtime_error(exc) else ""
            raise TranscriptionError(
                f"Failed mid-stream after {emitted} segment(s) for {audio_path}: {exc}.{hint}"
            ) from exc

        if progress:
            progress(1.0, f"Transcription done ({emitted} segments)")
        logger.info("Transcription finished: %d non-empty segment(s).", emitted)
        if emitted == 0:
            logger.warning(
                "Zero segments produced for %s. Common causes: non-ASCII path "
                "(handled), silent audio, or codec backend missing.",
                audio_path,
            )
