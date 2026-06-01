# Gooaye-Hentai-Tracker

> 股癌 Gooaye Podcast — Local Transcription & Stock-Mention Extraction Pipeline
> 股癌 Podcast 本地語音轉錄與選股資訊抽取流水線

Two interchangeable entry points (CLI + Tkinter GUI) that resolve a podcast URL,
download the latest episode, and transcribe it with `faster-whisper large-v3`
on GPU (with automatic CPU fallback). Designed for the weekly Gooaye episode but
works with any Apple Podcasts / SoundOn / Podcast Addict / generic RSS feed.

兩個可互換的入口點（命令列 + Tkinter 圖形介面）：解析 podcast 網址、下載最新一集，
並透過 `faster-whisper large-v3` 在 GPU 上轉錄（無 GPU 時自動回退至 CPU）。
專為股癌每週節目設計，亦支援任意 Apple Podcasts / SoundOn / Podcast Addict / 通用 RSS 來源。

---

## English

### Features
- **Multi-platform feed resolution** — Apple Podcasts (via iTunes Lookup API),
  SoundOn, Podcast Addict, and any URL exposing an `application/rss+xml` `<link>`.
  Spotify is detected and rejected with a helpful message (no public RSS).
- **Resumable download** — streams in 8 KiB chunks with HTTP `Range` resume on
  partial files; filenames are sanitized (emoji stripped) to dodge a known
  PyAV / libavformat Windows bug.
- **GPU transcription with auto-fallback** — `large-v3` at `int8_float16` on
  CUDA; if cuBLAS 12 / cuDNN 9 isn't loadable, transparently degrades to CPU
  `int8` and tells you why.
- **Streaming post-processing** — segments are flushed to disk as they arrive
  (no full-transcript buffering), with a configurable `data/terms.csv` glossary
  rewriting common mistranscriptions (e.g. `tsmc` → `TSMC`).
- **OpenCC Simplified → Traditional (Taiwan)** — Whisper emits Simplified
  Chinese by default; output is converted to `zh-TW` with phrase mapping.
- **Two front-ends** — `main.py` for headless / cron-style runs, `main_ui.py`
  for an interactive Tkinter UI with multi-episode select and a live log panel.

### Prerequisites
- Python 3.10+ (3.11 recommended).
- Windows 10/11, macOS, or Linux. (Windows is the primary target — the
  filename sanitizer and DLL probes are Windows-aware.)
- *Optional, for GPU:* an NVIDIA GPU with recent drivers. The pipeline ships
  cuBLAS 12 / cuDNN 9 via pip wheels — no system-wide CUDA Toolkit required.

### Installation

```powershell
git clone https://github.com/isei123/Gooaye-Hentai-Tracker.git
cd Gooaye-Hentai-Tracker

python -m venv .venv
.venv\Scripts\Activate.ps1     # macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

# Optional: GPU acceleration (NVIDIA only)
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

The `large-v3` model (~3 GB) downloads on first run into `models/` (controlled
by the `HF_HOME` env var, which is auto-pointed at the project's `models/`
folder so weights stay self-contained).

### Usage

**Headless (default URL = Gooaye on Podcast Addict)**

```powershell
python main.py
# or: start.bat
```

**Interactive UI**

```powershell
python main_ui.py
# or: start_ui.bat
```

In the UI: paste an Apple Podcasts / SoundOn / Podcast Addict / RSS URL →
*Fetch Episodes* → Ctrl/Shift-click episodes → *Transcribe Selected*.

Outputs:
- `downloads/<YYYY-MM-DD> <episode title>.mp3`
- `output/<YYYY-MM-DD> <episode title>.txt`

### Project layout

```
.
├── main.py              # CLI entry point (headless pipeline)
├── main_ui.py           # Tkinter GUI entry point
├── start.bat            # Windows launcher for CLI
├── start_ui.bat         # Windows launcher for GUI
├── requirements.txt
├── src/
│   ├── feed_resolver.py # URL  -> RSS feed URL  (Apple, SoundOn, generic scrape)
│   ├── feed_parser.py   # RSS  -> Episode dataclasses (sorted newest-first)
│   ├── downloader.py    # Resumable streaming download + filename sanitization
│   ├── transcriber.py   # faster-whisper wrapper, GPU diagnosis, OpenCC s2twp
│   └── postprocess.py   # Glossary regex rewriter, stream-to-file
├── data/
│   └── terms.csv        # source,target pairs for transcript corrections
├── downloads/           # .mp3 cache (gitignored)
├── output/              # .txt transcripts (gitignored)
└── models/              # HuggingFace cache; large-v3 weights (gitignored)
```

### Customising the glossary
Edit `data/terms.csv` — UTF-8, two columns (`source,target`). ASCII tokens get
word-boundary matching; CJK tokens use plain longest-match alternation. Excel
BOMs are tolerated.

### Notes & known limits
- Spotify URLs cannot be resolved to RSS (Spotify doesn't publish one). Use the
  Apple Podcasts URL of the same show instead.
- The `models/` cache (~3 GB for `large-v3`) is **not** committed to git.
- If GPU transcription returns zero segments, that's almost always a Windows
  `cudnn_ops*64_9.dll` load failure — the diagnostic in `transcriber.diagnose_environment()`
  will tell you which DLL is missing.

### License
Personal / educational use. Not affiliated with the Gooaye podcast or its host.

---

## 中文 (繁體)

### 功能特色
- **多平台 RSS 解析** — 支援 Apple Podcasts（透過 iTunes Lookup API）、
  SoundOn、Podcast Addict，以及任何在 HTML 中包含 `application/rss+xml`
  `<link>` 標籤的網址。偵測到 Spotify 時會直接拒絕並提示替代方案
  （Spotify 未公開 RSS）。
- **可斷點續傳的下載** — 以 8 KiB 區塊串流下載，遇到部分檔案會送出 HTTP
  `Range` 標頭續傳；檔名會做安全化處理（移除 emoji），避開 Windows 上
  PyAV / libavformat 的已知 bug。
- **GPU 轉錄並自動回退** — 預設使用 CUDA 上的 `large-v3`（`int8_float16`）；
  若無法載入 cuBLAS 12 / cuDNN 9，會自動降級至 CPU `int8` 並印出原因。
- **串流後處理** — 字幕段落會即時寫入檔案（不會把整份逐字稿放入記憶體），
  並透過 `data/terms.csv` 自訂詞庫修正常見誤判（例如 `tsmc` → `TSMC`）。
- **OpenCC 簡轉繁（台灣用語）** — Whisper 對中文預設輸出簡體；本程式會
  以 `s2twp` 設定轉為繁體中文（台灣慣用詞）。
- **兩種介面** — `main.py` 適合排程／無頭執行；`main_ui.py` 提供 Tkinter
  圖形介面，可多選集數並即時觀察 log。

### 環境需求
- Python 3.10 以上（建議 3.11）。
- Windows 10/11、macOS 或 Linux（以 Windows 為主要測試平台）。
- *選用，GPU 加速：* NVIDIA 顯示卡與較新驅動。不需要系統層級安裝
  CUDA Toolkit，pip wheels 已包含 cuBLAS 12 / cuDNN 9 執行期。

### 安裝步驟

```powershell
git clone https://github.com/isei123/Gooaye-Hentai-Tracker.git
cd Gooaye-Hentai-Tracker

python -m venv .venv
.venv\Scripts\Activate.ps1     # macOS / Linux: source .venv/bin/activate

pip install -r requirements.txt

# 選用：啟用 GPU 加速（僅限 NVIDIA）
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

首次執行會自動下載 `large-v3` 模型（約 3 GB）到 `models/`。透過 `HF_HOME`
環境變數已將快取指向專案內的 `models/`，確保模型權重不會散落在使用者目錄。

### 使用方式

**命令列（預設網址 = Podcast Addict 上的股癌）**

```powershell
python main.py
# 或執行 start.bat
```

**圖形介面**

```powershell
python main_ui.py
# 或執行 start_ui.bat
```

UI 操作流程：貼上 Apple Podcasts / SoundOn / Podcast Addict / RSS 網址 →
按下 *Fetch Episodes* → 使用 Ctrl/Shift 點選集數 → 按 *Transcribe Selected*。

輸出檔案：
- `downloads/<YYYY-MM-DD> <集數標題>.mp3`
- `output/<YYYY-MM-DD> <集數標題>.txt`

### 專案結構

```
.
├── main.py              # CLI 入口（無頭流水線）
├── main_ui.py           # Tkinter GUI 入口
├── start.bat            # Windows CLI 啟動器
├── start_ui.bat         # Windows GUI 啟動器
├── requirements.txt
├── src/
│   ├── feed_resolver.py # 網址 → RSS 解析（Apple / SoundOn / 通用爬取）
│   ├── feed_parser.py   # RSS → Episode 物件（依日期新到舊排序）
│   ├── downloader.py    # 串流續傳下載與檔名安全化
│   ├── transcriber.py   # faster-whisper 封裝、GPU 偵測、OpenCC 簡轉繁
│   └── postprocess.py   # 詞庫正則替換、串流寫檔
├── data/
│   └── terms.csv        # source,target 詞庫，用於修正逐字稿用語
├── downloads/           # 音檔快取（已加入 .gitignore）
├── output/              # 逐字稿輸出（已加入 .gitignore）
└── models/              # HuggingFace 模型快取（已加入 .gitignore）
```

### 自訂詞庫
編輯 `data/terms.csv`（UTF-8，兩欄：`source,target`）。ASCII 詞會套用單字邊界比對；
中文詞則採用最長優先的純字串比對。容許 Excel 存檔時加入的 BOM。

### 注意事項與已知限制
- Spotify 網址無法解析為 RSS（Spotify 未公開 feed），請改用同一節目的
  Apple Podcasts 網址。
- `models/` 內的 `large-v3` 權重（約 3 GB）**不會**進入 git 版控。
- 若 GPU 轉錄回傳 0 段字幕，幾乎都是 Windows 上 `cudnn_ops*64_9.dll`
  載入失敗；執行時 `transcriber.diagnose_environment()` 會印出缺少的 DLL。

### 授權
僅供個人 / 教育研究使用。本專案與股癌 podcast 及其主持人並無任何關係。
