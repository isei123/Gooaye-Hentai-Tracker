"""Tkinter GUI for the local podcast transcription pipeline.

Two-step UX:
  1. Paste a podcast URL, click "Fetch Episodes". The feed is resolved and
     parsed in a background thread; episodes appear in a multi-select list.
  2. Highlight one or more episodes (Ctrl/Shift), then "Transcribe Selected".
     Before any download we scan for pre-existing mp3/txt files and ask the
     user how to resolve duplicates (skip / overwrite / cancel).

Heavy work runs on a background thread; UI updates flow through a thread-safe
queue drained on the Tk mainloop (per CODING_RULES §2).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox, scrolledtext
from typing import List, Optional, Tuple

from src import (
    downloader,
    feed_parser,
    feed_resolver,
    postprocess,
    transcriber,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DOWNLOADS_DIR = PROJECT_ROOT / "downloads"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = PROJECT_ROOT / "models"
TERMS_CSV = DATA_DIR / "terms.csv"
UI_STATE_PATH = DATA_DIR / "ui_state.json"

# Park HuggingFace model cache inside the project (per CODING_RULES §1).
os.environ.setdefault("HF_HOME", str(MODELS_DIR))
MODELS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)

# Subtle, neutral help-text colour so it's clearly secondary to the controls.
HELP_FG = "#666666"


def _load_last_url() -> str:
    try:
        with UI_STATE_PATH.open("r", encoding="utf-8") as fh:
            return (json.load(fh) or {}).get("last_url", "") or ""
    except (OSError, ValueError):
        return ""


def _save_last_url(url: str) -> None:
    try:
        UI_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with UI_STATE_PATH.open("w", encoding="utf-8") as fh:
            json.dump({"last_url": url}, fh, ensure_ascii=False, indent=2)
    except OSError:
        logging.getLogger(__name__).warning(
            "Could not persist last URL to %s", UI_STATE_PATH
        )


class _QueueLogHandler(logging.Handler):
    def __init__(self, target_queue: "queue.Queue[str]") -> None:
        super().__init__(level=logging.INFO)
        self._queue = target_queue
        self.setFormatter(logging.Formatter("[%(name)s] %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._queue.put(self.format(record))
        except Exception:
            self.handleError(record)


class PodcastTranscriberUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Local Podcast Transcriber")
        self.geometry("820x680")
        self.minsize(760, 600)

        self._msg_queue: "queue.Queue[str]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._transcriber: Optional[transcriber.Transcriber] = None
        self._fetched_episodes: List[feed_parser.Episode] = []

        ui_handler = _QueueLogHandler(self._msg_queue)
        for name in ("src", "src.feed_resolver", "src.feed_parser",
                     "src.downloader", "src.transcriber", "src.postprocess",
                     "faster_whisper"):
            logging.getLogger(name).addHandler(ui_handler)

        self._build_widgets()
        self.after(150, self._drain_queue)

    # ---------- UI ----------

    def _build_widgets(self) -> None:
        pad = {"padx": 10, "pady": 3}
        root = ttk.Frame(self)
        root.pack(fill=tk.BOTH, expand=True)

        # --- URL row ---
        url_row = ttk.Frame(root)
        url_row.pack(fill=tk.X, **pad)
        ttk.Label(url_row, text="Podcast URL:").pack(side=tk.LEFT)
        self.url_var = tk.StringVar(value=_load_last_url())
        ttk.Entry(url_row, textvariable=self.url_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 6)
        )
        self.fetch_btn = ttk.Button(url_row, text="Fetch Episodes",
                                    command=self._on_fetch)
        self.fetch_btn.pack(side=tk.LEFT)
        ttk.Label(
            root,
            text="Paste an Apple Podcasts / SoundOn / Podcast Addict / RSS URL, "
                 "then click Fetch Episodes.",
            foreground=HELP_FG,
        ).pack(anchor="w", padx=10)

        # --- Episode list ---
        list_frame = ttk.LabelFrame(root, text="Episodes")
        list_frame.pack(fill=tk.BOTH, expand=True, **pad)
        ttk.Label(
            list_frame,
            text="Ctrl+Click for individual picks, Shift+Click for ranges. "
                 "Episodes are sorted newest first.",
            foreground=HELP_FG,
        ).pack(anchor="w", padx=8, pady=(4, 2))
        listbox_holder = ttk.Frame(list_frame)
        listbox_holder.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)
        self.episode_list = tk.Listbox(
            listbox_holder, selectmode=tk.EXTENDED, activestyle="dotbox",
            font=("Consolas", 10),
        )
        scrollbar = ttk.Scrollbar(
            listbox_holder, orient=tk.VERTICAL, command=self.episode_list.yview
        )
        self.episode_list.configure(yscrollcommand=scrollbar.set)
        self.episode_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Options row ---
        opts = ttk.Frame(root)
        opts.pack(fill=tk.X, **pad)
        ttk.Label(opts, text="Language:").pack(side=tk.LEFT)
        self.lang_var = tk.StringVar(value="auto")
        ttk.Combobox(
            opts, textvariable=self.lang_var, width=8, state="readonly",
            values=("auto", "zh", "en", "ja"),
        ).pack(side=tk.LEFT, padx=(4, 18))
        self.fallback_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            opts, text="Allow CPU fallback (will prompt for confirmation)",
            variable=self.fallback_var,
        ).pack(side=tk.LEFT)
        ttk.Label(
            root,
            text="`auto` lets Whisper detect the spoken language. Model = "
                 "large-v3 (~3 GB, auto-downloaded on first run).",
            foreground=HELP_FG,
        ).pack(anchor="w", padx=10)

        # --- Action row ---
        action = ttk.Frame(root)
        action.pack(fill=tk.X, **pad)
        self.start_btn = ttk.Button(
            action, text="Transcribe Selected", command=self._on_transcribe,
            state=tk.DISABLED,
        )
        self.start_btn.pack(side=tk.LEFT)
        self.status_var = tk.StringVar(value="Idle.")
        ttk.Label(action, textvariable=self.status_var,
                  foreground="#444").pack(side=tk.LEFT, padx=10)

        self.progress_var = tk.DoubleVar(value=0)
        ttk.Progressbar(
            root, variable=self.progress_var, maximum=100, mode="determinate",
        ).pack(fill=tk.X, **pad)

        log_frame = ttk.LabelFrame(root, text="Log")
        log_frame.pack(fill=tk.BOTH, expand=True, **pad)
        self.log = scrolledtext.ScrolledText(log_frame, height=12, wrap=tk.WORD)
        self.log.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    # ---------- Queue / thread plumbing ----------

    def _log(self, msg: str) -> None:
        self._msg_queue.put(msg)

    def _drain_queue(self) -> None:
        try:
            while True:
                msg = self._msg_queue.get_nowait()
                self.log.insert(tk.END, msg + "\n")
                self.log.see(tk.END)
        except queue.Empty:
            pass
        self.after(150, self._drain_queue)

    def _set_status(self, text: str) -> None:
        self.after(0, lambda: self.status_var.set(text))

    def _set_progress(self, pct: float, status: Optional[str] = None) -> None:
        clamped = max(0.0, min(1.0, pct))
        def update():
            self.progress_var.set(clamped * 100)
            if status:
                self.status_var.set(status)
        self.after(0, update)

    def _set_busy(self, busy: bool) -> None:
        def update():
            state = tk.DISABLED if busy else tk.NORMAL
            self.fetch_btn.config(state=state)
            # Transcribe button only enabled when we have a fetched list AND not busy.
            if busy:
                self.start_btn.config(state=tk.DISABLED)
            elif self._fetched_episodes:
                self.start_btn.config(state=tk.NORMAL)
        self.after(0, update)

    def _ask_yes_no(self, title: str, message: str) -> bool:
        return self._ask_dialog(title, message, kind="yesno") is True

    def _ask_yes_no_cancel(self, title: str, message: str) -> Optional[bool]:
        """Returns True (yes), False (no), or None (cancel)."""
        return self._ask_dialog(title, message, kind="yesnocancel")

    def _ask_dialog(self, title: str, message: str, *, kind: str):
        result: dict = {}
        evt = threading.Event()
        def show():
            try:
                if kind == "yesno":
                    result["v"] = messagebox.askyesno(title, message)
                else:
                    result["v"] = messagebox.askyesnocancel(title, message)
            finally:
                evt.set()
        self.after(0, show)
        evt.wait()
        return result.get("v")

    # ---------- Step 1: fetch episodes ----------

    def _on_fetch(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            messagebox.showinfo("Busy", "Another job is running.")
            return
        url = self.url_var.get().strip()
        if not url:
            messagebox.showerror("Missing URL", "Please paste a podcast URL.")
            return
        if any(c in url for c in ("\n", "\r", "\t")) or not url.lower().startswith(
            ("http://", "https://")
        ):
            messagebox.showerror(
                "Invalid URL",
                "URL must start with http:// or https:// and contain no whitespace.",
            )
            return

        self._set_busy(True)
        self._set_status("Fetching feed…")
        self.log.delete("1.0", tk.END)
        self.after(0, lambda: self.episode_list.delete(0, tk.END))
        self._fetched_episodes = []

        self._worker = threading.Thread(
            target=self._fetch_worker, args=(url,), daemon=True
        )
        self._worker.start()

    def _fetch_worker(self, url: str) -> None:
        try:
            self._log(f"Resolving URL → RSS: {url}")
            feed_url = feed_resolver.resolve_to_feed(url)
            self._log(f"RSS: {feed_url}")
            episodes = feed_parser.parse_feed(feed_url)
            self._log(f"Parsed {len(episodes)} episode(s).")
            self._fetched_episodes = episodes
            self.after(0, self._populate_episode_list)
            _save_last_url(url)
            self._set_status(f"Fetched {len(episodes)} episode(s). Select and transcribe.")
        except Exception as exc:
            self._log(f"ERROR: {exc}")
            self._set_status("Fetch failed.")
        finally:
            self._set_busy(False)

    def _populate_episode_list(self) -> None:
        self.episode_list.delete(0, tk.END)
        for i, ep in enumerate(self._fetched_episodes, start=1):
            mark_mp3 = " [✓mp3]" if self._target_mp3(ep).exists() else ""
            mark_txt = " [✓txt]" if self._target_txt(ep).exists() else ""
            label = f"{i:>3}. {ep.published_iso()}  {ep.title[:80]}{mark_mp3}{mark_txt}"
            self.episode_list.insert(tk.END, label)

    # ---------- Step 2: transcribe selected ----------

    def _on_transcribe(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            messagebox.showinfo("Busy", "Another job is running.")
            return
        if not self._fetched_episodes:
            messagebox.showinfo("No episodes", "Fetch episodes first.")
            return
        indices = self.episode_list.curselection()
        if not indices:
            messagebox.showinfo(
                "Nothing selected",
                "Pick one or more episodes in the list (Ctrl/Shift to multi-select).",
            )
            return

        episodes = [self._fetched_episodes[i] for i in indices]
        language = self.lang_var.get().strip()
        if language == "auto" or not language:
            language = None
        allow_fallback = bool(self.fallback_var.get())

        self._set_busy(True)
        self._set_status("Starting…")
        self._worker = threading.Thread(
            target=self._run_job,
            kwargs=dict(
                episodes=episodes,
                language=language,
                allow_fallback=allow_fallback,
            ),
            daemon=True,
        )
        self._worker.start()

    # ---------- Duplicate detection ----------

    def _target_mp3(self, ep: feed_parser.Episode) -> Path:
        return downloader.build_target_path(
            DOWNLOADS_DIR, f"{ep.published_iso()} {ep.title}", ep.audio_url
        )

    def _target_txt(self, ep: feed_parser.Episode) -> Path:
        return OUTPUT_DIR / (self._target_mp3(ep).stem + ".txt")

    def _scan_duplicates(
        self, episodes: List[feed_parser.Episode]
    ) -> List[Tuple[feed_parser.Episode, bool, bool]]:
        """For each episode, return (ep, mp3_exists, txt_exists)."""
        return [(ep, self._target_mp3(ep).exists(), self._target_txt(ep).exists())
                for ep in episodes]

    def _resolve_duplicates(
        self, episodes: List[feed_parser.Episode]
    ) -> Optional[List[feed_parser.Episode]]:
        """Pre-flight: if any target file exists, ask user how to handle.

        Returns:
          - The (possibly filtered) episode list to process, OR
          - None if the user cancelled the whole job.
        """
        report = self._scan_duplicates(episodes)
        dups = [(ep, m, t) for ep, m, t in report if m or t]
        if not dups:
            return episodes

        lines = []
        for ep, m, t in dups:
            tags = []
            if m: tags.append("mp3")
            if t: tags.append("txt")
            lines.append(f"  • {ep.published_iso()}  {ep.title[:70]}  [{', '.join(tags)}]")
        msg = (
            f"{len(dups)} of {len(episodes)} selected episode(s) already have "
            f"files on disk:\n\n"
            + "\n".join(lines[:15])
            + ("\n  …" if len(lines) > 15 else "")
            + "\n\nYES   → Skip these, process only the new ones\n"
              "NO    → Overwrite the existing mp3 / txt files\n"
              "CANCEL → Abort the whole job"
        )
        choice = self._ask_yes_no_cancel("Existing files detected", msg)
        if choice is None:
            self._log("User cancelled duplicate resolution.")
            return None
        if choice is True:
            # Skip episodes whose .txt already exists. (.mp3-only is OK; we
            # still want to transcribe so the missing .txt gets produced.)
            keep = [ep for ep, _m, t in report if not t]
            skipped = len(episodes) - len(keep)
            self._log(f"Skipping {skipped} episode(s) with existing transcripts.")
            return keep
        # Overwrite: delete existing mp3/txt so download/transcribe start fresh.
        for ep, m, t in dups:
            if m:
                try:
                    self._target_mp3(ep).unlink()
                except OSError as exc:
                    self._log(f"WARN: could not delete {self._target_mp3(ep)}: {exc}")
            if t:
                try:
                    self._target_txt(ep).unlink()
                except OSError as exc:
                    self._log(f"WARN: could not delete {self._target_txt(ep)}: {exc}")
        self._log(f"Overwriting {len(dups)} existing file pair(s).")
        return episodes

    # ---------- The job ----------

    def _run_job(
        self,
        *,
        episodes: List[feed_parser.Episode],
        language: Optional[str],
        allow_fallback: bool,
    ) -> None:
        try:
            self._log(f"HF_HOME = {os.environ.get('HF_HOME')}")

            episodes = self._resolve_duplicates(episodes)
            if episodes is None:
                self._set_status("Aborted by user.")
                return
            if not episodes:
                self._log("Nothing left to process after duplicate filter.")
                self._set_status("Done (nothing to do).")
                return
            self._log(f"Will process {len(episodes)} episode(s).")

            # --- GPU preflight + consent ---
            self._log("Diagnosing GPU runtime…")
            diag = transcriber.diagnose_environment()
            self._log(f"  {diag.summary()}")

            effective_device = "cuda"
            effective_compute = transcriber.DEFAULT_COMPUTE_TYPE
            if not diag.usable:
                bits = []
                if diag.cuda_device_count == 0:
                    bits.append("no CUDA device visible")
                if not diag.cublas_loaded:
                    bits.append("cublas64_12.dll cannot be loaded")
                if not diag.cudnn_loaded:
                    bits.append("cuDNN 9 runtime cannot be loaded")
                reason = "; ".join(bits) or "GPU not usable"

                if not allow_fallback:
                    raise transcriber.TranscriptionError(
                        f"GPU not usable: {reason}. {transcriber.cuda_fix_hint()}"
                    )
                consent = self._ask_yes_no(
                    "GPU not available",
                    f"GPU runtime is not usable:\n  {reason}\n\n"
                    f"Run on CPU instead? (Much slower — roughly real-time or worse.)\n\n"
                    f"To enable GPU later:\n"
                    f"    pip install nvidia-cublas-cu12 nvidia-cudnn-cu12\n\n"
                    f"YES = proceed on CPU, NO = abort.",
                )
                if not consent:
                    self._log("User declined CPU fallback. Aborting.")
                    self._set_status("Aborted by user.")
                    return
                effective_device = "cpu"
                effective_compute = transcriber.CPU_FALLBACK_COMPUTE

            # --- Build / reuse transcriber ---
            need_rebuild = (
                self._transcriber is None
                or self._transcriber.requested_device != effective_device
                or self._transcriber.requested_compute_type != effective_compute
            )
            if need_rebuild:
                def model_progress(pct: float, status: str) -> None:
                    self._set_progress(pct, f"Model: {status}")
                self._transcriber = transcriber.Transcriber(
                    device=effective_device,
                    compute_type=effective_compute,
                    allow_cpu_fallback=False,  # consent is owned by UI
                    model_download_progress=model_progress,
                )

            terms = transcriber.load_terms(TERMS_CSV)
            initial_prompt = transcriber.build_initial_prompt(terms)
            if initial_prompt:
                self._log(f"initial_prompt seeded with {len(terms)} term(s).")

            for idx, ep in enumerate(episodes, start=1):
                target_audio = self._target_mp3(ep)
                output_txt = self._target_txt(ep)
                self._log(f"\n[{idx}/{len(episodes)}] {ep.title}")

                def dl_progress(done: int, total: Optional[int]) -> None:
                    if total:
                        self._set_progress(
                            done / total,
                            f"Downloading {idx}/{len(episodes)}… {int(done*100/total)}%",
                        )
                self._set_progress(0.0, f"Downloading {idx}/{len(episodes)}…")
                downloader.download(ep.audio_url, target_audio, progress=dl_progress)
                self._log(f"  Saved → {target_audio}")

                def tx_progress(pct: float, status: str) -> None:
                    self._set_progress(pct, f"[{idx}/{len(episodes)}] {status}")

                segments_iter = self._transcriber.transcribe_stream(
                    target_audio,
                    language=language,
                    initial_prompt=initial_prompt or None,
                    progress=tx_progress,
                )

                def tee():
                    for seg in segments_iter:
                        self._log(seg)
                        yield seg

                postprocess.stream_to_file(tee(), output_txt, TERMS_CSV)
                self._log(f"  Transcript → {output_txt}")

            self._set_status("Done.")
            self._set_progress(1.0, "Done.")
            self._log("All episodes processed.")
            self._report_model_summary()
            self.after(0, self._populate_episode_list)  # refresh ✓ markers

        except Exception as exc:
            self._log(f"ERROR: {exc}")
            self._set_status("Failed.")
            self._set_progress(0.0, "Failed.")
            self._report_model_summary()
        finally:
            self._set_busy(False)

    def _report_model_summary(self) -> None:
        if self._transcriber is None:
            return
        t = self._transcriber
        local = t.local_model_dir
        if local and local.exists():
            size_mb = sum(p.stat().st_size for p in local.rglob("*") if p.is_file()) / (1024 * 1024)
            weights = f"{local} ({size_mb:.1f} MB)"
        else:
            weights = transcriber.describe_model_storage(t.hf_home, t.model_name)
        self._log("─" * 60)
        self._log(
            f"Model:       {t.model_name}\n"
            f"Runtime:     device={t.effective_device or '?'}, "
            f"compute_type={t.effective_compute_type or '?'}, "
            f"batch_size={t.batch_size}"
        )
        if t.fallback_reason:
            self._log(f"Fallback:    {t.fallback_reason}")
        self._log(
            f"Weights:     {weights}\n"
            f"HF_HOME:     {t.hf_home}\n"
            f"Transcripts: {OUTPUT_DIR}"
        )


def main() -> None:
    app = PodcastTranscriberUI()
    app.mainloop()


if __name__ == "__main__":
    main()
