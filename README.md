<div align="center">
  <img src="./assets/banner.png" alt="ScreenMind banner" width="100%" />
</div>
<p align="center">
  <a href="https://github.com/Kryzentop/ScreenMind/actions/workflows/ci.yml"><img src="https://github.com/Kryzentop/ScreenMind/actions/workflows/ci.yml/badge.svg" alt="ScreenMind CI" /></a>
</p>


# ScreenMind

**Privacy-first local AI & OCR Personal Memory engine.**

ScreenMind indexes your screenshots, Markdown notes, source code, plain text, and PDFs into a single local SQLite + FTS5 database — zero cloud uploads, zero Python third-party dependencies, and optional native macOS Apple `Vision` OCR + local `Ollama` RAG Q&A. 

---

## Key Features

- **Zero-dependency Python 3.9+ core** — built entirely on the Python standard library (`sqlite3` with FTS5, `zlib`, `urllib`, `hashlib`, `argparse`).
- **Incremental SHA-256 indexing** — skips unchanged files before invoking OCR/PDF extraction and atomically re-chunks modified files.
- **Native macOS Apple Vision OCR** — on-device `VNRecognizeTextRequest` (accurate mode, automatic language detection, reading-order sorting) compiled from [`ocr/vision_ocr.swift`](ocr/vision_ocr.swift).
- **Hybrid Search Engine** — combines SQLite FTS5 BM25 ranking + TF-IDF token cosine similarity + recency decay boost with contextual highlighted snippets.
- **Local RAG Q&A with graceful offline fallback** — synthesizes grounded, inline-cited answers via local `Ollama` (`http://localhost:11434/api/generate`), automatically falling back to clean extractive local citations whenever Ollama is offline.
- **Lightweight Folder Watcher** — continuously monitors screenshot and note folders and indexes changes incrementally.

---

## Architecture

```text
+-------------------------------------------------------------------+
|                        Source Directories                         |
|   Notes (.md/.txt)   Code (.py/.swift/.ts/...)   PDFs   Images    |
+----------+------------------+---------------------+-------+-------+
           |                  |                     |       |
           v                  v                     v       v
  +-----------------------------------+   +--------------------------+
  |      screenmind/extractors.py     |   |   ocr/vision_ocr.swift   |
  |  Text/Code  |  pdftotext / PurePy |<--|  Apple Vision Framework  |
  |  SHA-256 Deduplication & Chunking |   |  (optional macOS binary) |
  +-----------------+-----------------+   +--------------------------+
                    |
                    v
  +-----------------------------------------------------------------+
  |                screenmind/db.py (SQLite WAL)                    |
  |   documents (path, kind, sha256, mtime, size, tags, metadata)   |
  |   chunks    (overlapping boundary-aware text slices)            |
  |   chunks_fts (FTS5 porter unicode61 full-text index)            |
  +-----------------+---------------------------+-------------------+
                    |                           |
                    v                           v
  +-------------------------------+   +-----------------------------+
  |     screenmind/search.py      |   |    screenmind/watcher.py    |
  |  FTS5 BM25 + TF-IDF Cosine    |   |  Incremental polling watch  |
  |  + Recency Boost + Snippets   |   +-----------------------------+
  +---------------+---------------+
                  |
                  v
  +-----------------------------------------------------------------+
  |                  screenmind/rag.py (ask)                        |
  |   Top-K Retrieval --> Local Ollama (/api/generate)              |
  |                   `-> Offline Extractive Citations Fallback     |
  +-----------------------------------------------------------------+
```

---


### Install via Homebrew

```bash
brew tap Kryzentop/tap
brew install screenmind
```

## Quick Start

### Run directly (no install required)

```bash
python3 -m screenmind --help
```

### Or install as a CLI tool

```bash
pip install -e .
screenmind --help
```

---

## macOS Apple Vision OCR Setup

Compile the optional native Swift OCR helper once on macOS (requires Xcode Command Line Tools):

```zsh
zsh ocr/build_ocr.sh
```

This builds `ocr/vision-ocr`, which ScreenMind detects automatically whenever indexing `.png`, `.jpg`, `.jpeg`, `.heic`, `.webp`, `.tiff`, or `.bmp` files. You can also test it standalone:

```zsh
./ocr/vision-ocr ~/Desktop/screenshot.png
```

To point ScreenMind at a custom binary location, pass `--ocr-bin /path/to/vision-ocr` or set `SCREENMIND_OCR_BIN`.

---

## CLI Examples

### 1. Index notes, code, PDFs, and screenshots

```bash
screenmind index ~/Notes ~/Desktop/Screenshots --tag personal
```

Use `--db /path/to/custom.db` (or `SCREENMIND_DB`) to store the index anywhere other than the default `~/.screenmind/memory.db`.

### 2. Hybrid Search (BM25 + TF-IDF + Recency)

```bash
screenmind search "sqlite wal mode performance" --limit 5
screenmind search "invoice october" --kind image --json
screenmind search "retry backoff" --kind code --tag backend
```

### 3. Ask Questions (Local Ollama RAG + Offline Fallback)

```bash
# Uses local Ollama if running, else falls back cleanly to extractive local citations
screenmind ask "How did we configure Redis caching?"

# Specify an Ollama model (or set OLLAMA_MODEL)
screenmind ask "Summarize the Q3 roadmap decisions" --model qwen2.5:7b

# Force pure offline extractive citations without contacting Ollama
screenmind ask "What port does the local proxy use?" --offline --json
```

### 4. Watch a folder for new screenshots & notes

```bash
screenmind watch ~/Desktop/Screenshots ~/Notes --interval 3 --tag inbox
```

### 5. Inspect database statistics

```bash
screenmind stats
screenmind stats --json
```

---

## Ollama Integration

ScreenMind communicates with Ollama over local HTTP (`http://localhost:11434/api/generate`) using Python's built-in `urllib.request`:

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server base URL |
| `OLLAMA_MODEL` | `llama3.2` | Default model for `screenmind ask` |
| `SCREENMIND_DB` | `~/.screenmind/memory.db` | Default SQLite database path |
| `SCREENMIND_OCR_BIN` | `ocr/vision-ocr` | Path to compiled Vision OCR binary |

If Ollama is not installed or not running, `screenmind ask` never crashes — it seamlessly switches to **offline extractive mode** and returns grounded findings with numbered `[1]`, `[2]` source citations.

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

MIT License — Copyright (c) 2026 Edgar / Kryzentop. See [LICENSE](LICENSE).

## Developer Shortcuts (`Makefile`)

```bash
make ocr     # Compile Apple Vision OCR helper
make test    # Run full unittest suite
make stats   # Inspect local memory index stats
make clean   # Remove caches & build artifacts
```
