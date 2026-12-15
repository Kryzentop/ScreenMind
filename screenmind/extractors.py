"""File discovery and text/PDF/OCR extractors for ScreenMind."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from screenmind.db import MemoryDB, sha256_file

MARKDOWN_EXTENSIONS = {".md", ".markdown"}
TEXT_EXTENSIONS = {".txt", ".rst", ".csv", ".log"}
CODE_EXTENSIONS = {
    ".swift",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".sh",
    ".zsh",
    ".sql",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cpp",
    ".html",
    ".css",
}
PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".heic", ".webp", ".tiff", ".bmp"}

SUPPORTED_EXTENSIONS = (
    MARKDOWN_EXTENSIONS
    | TEXT_EXTENSIONS
    | CODE_EXTENSIONS
    | PDF_EXTENSIONS
    | IMAGE_EXTENSIONS
)

IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".screenmind",
}

_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_PDF_BT_ET_RE = re.compile(rb"BT(.*?)ET", re.DOTALL)


@dataclass
class ExtractionResult:
    """Extracted text and metadata for a single file."""

    path: str
    kind: str
    text: str
    sha256: str
    mtime: float
    size: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class IndexSummary:
    """Aggregate summary for an indexing run."""

    indexed: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    total_chunks: int = 0
    errors: List[Dict[str, str]] = field(default_factory=list)

    @property
    def processed(self) -> int:
        return self.indexed + self.updated + self.skipped + self.failed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "indexed": self.indexed,
            "updated": self.updated,
            "skipped": self.skipped,
            "failed": self.failed,
            "total_chunks": self.total_chunks,
            "errors": list(self.errors),
        }


def classify_kind(path: Path) -> Optional[str]:
    """Classify a file path into a ScreenMind document kind, or None if unsupported."""
    ext = path.suffix.lower()
    if ext in MARKDOWN_EXTENSIONS:
        return "markdown"
    if ext in TEXT_EXTENSIONS:
        return "text"
    if ext in CODE_EXTENSIONS:
        return "code"
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    return None


def find_ocr_binary(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Locate the compiled Apple Vision OCR helper binary if available."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    env_bin = os.environ.get("SCREENMIND_OCR_BIN")
    if env_bin:
        candidates.append(Path(env_bin).expanduser())

    # Repo-local ocr/vision-ocr relative to this module
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / "ocr" / "vision-ocr")

    which_bin = shutil.which("vision-ocr")
    if which_bin:
        candidates.append(Path(which_bin))

    for candidate in candidates:
        if candidate.is_file() and os.access(str(candidate), os.X_OK):
            return candidate.resolve()
    return None


def _decode_pdf_literal(raw: bytes) -> str:
    """Decode a PDF parenthesized literal string."""
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == 92 and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            escape_map = {
                ord("n"): 10,
                ord("r"): 13,
                ord("t"): 9,
                ord("b"): 8,
                ord("f"): 12,
                ord("("): ord("("),
                ord(")"): ord(")"),
                ord("\\"): ord("\\"),
            }
            if nxt in escape_map:
                out.append(escape_map[nxt])
                i += 2
                continue
            if nxt in (10, 13):  # line continuation
                i += 2
                if nxt == 13 and i < n and raw[i] == 10:
                    i += 1
                continue
            if 48 <= nxt <= 55:  # octal escape up to 3 digits
                oct_digits = bytes([nxt])
                j = i + 2
                while j < n and len(oct_digits) < 3 and 48 <= raw[j] <= 55:
                    oct_digits += bytes([raw[j]])
                    j += 1
                out.append(int(oct_digits, 8) & 0xFF)
                i = j
                continue
            out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="replace")


def _decode_pdf_hex(raw: bytes) -> str:
    """Decode a PDF hex string (<...>) into text."""
    hex_clean = re.sub(rb"\s+", b"", raw)
    if len(hex_clean) % 2 == 1:
        hex_clean += b"0"
    try:
        data = bytes.fromhex(hex_clean.decode("ascii"))
    except ValueError:
        return ""
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def _extract_pdf_text_from_content_stream(stream_data: bytes) -> List[str]:
    """Extract text runs from PDF BT ... ET operator blocks."""
    lines: List[str] = []
    for block_match in _PDF_BT_ET_RE.finditer(stream_data):
        block = block_match.group(1)
        pieces: List[str] = []
        i = 0
        n = len(block)
        while i < n:
            b = block[i]
            if b == ord("("):
                depth = 1
                start = i + 1
                i += 1
                while i < n and depth > 0:
                    if block[i] == 92:  # escaped char
                        i += 2
                        continue
                    if block[i] == ord("("):
                        depth += 1
                    elif block[i] == ord(")"):
                        depth -= 1
                    i += 1
                literal = block[start : max(start, i - 1)]
                decoded = _decode_pdf_literal(literal)
                if decoded:
                    pieces.append(decoded)
            elif b == ord("<") and (i + 1 >= n or block[i + 1] != ord("<")):
                end = block.find(b">", i + 1)
                if end == -1:
                    break
                decoded = _decode_pdf_hex(block[i + 1 : end])
                if decoded:
                    pieces.append(decoded)
                i = end + 1
            else:
                # Detect line-moving operators T*, TD, Td, '
                if block[i : i + 2] in (b"T*", b"Td", b"TD") and pieces:
                    pieces.append("\n")
                    i += 2
                else:
                    i += 1
        joined = "".join(pieces).strip()
        if joined:
            lines.append(joined)
    return lines


def extract_pdf_pure_python(path: Path) -> str:
    """Lightweight pure-Python PDF text extraction fallback."""
    raw = path.read_bytes()
    collected: List[str] = []

    for match in _PDF_STREAM_RE.finditer(raw):
        stream_bytes = match.group(1)
        candidates = [stream_bytes]
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                decompressed = zlib.decompress(stream_bytes, wbits)
                candidates.insert(0, decompressed)
                break
            except zlib.error:
                continue

        for candidate in candidates:
            if b"BT" in candidate and b"ET" in candidate:
                extracted = _extract_pdf_text_from_content_stream(candidate)
                if extracted:
                    collected.extend(extracted)
                    break

    # Also scan top-level uncompressed BT...ET outside streams if nothing found
    if not collected and b"BT" in raw and b"ET" in raw:
        collected.extend(_extract_pdf_text_from_content_stream(raw))

    text = "\n".join(collected)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(path: Path) -> Tuple[str, Dict[str, Any]]:
    """Extract text from a PDF using pdftotext if available, else pure-Python fallback."""
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        try:
            proc = subprocess.run(
                [pdftotext_bin, "-layout", str(path), "-"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip(), {"extractor": "pdftotext"}
        except (OSError, subprocess.SubprocessError):
            pass

    text = extract_pdf_pure_python(path)
    return text, {"extractor": "pure_python_pdf"}


def extract_image_ocr(
    path: Path,
    ocr_bin: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Run the compiled Apple Vision OCR helper on an image file."""
    binary = find_ocr_binary(ocr_bin)
    if binary is None:
        return (
            "",
            {
                "extractor": "vision_ocr",
                "ocr_available": False,
                "note": "Vision OCR helper not built. Run `zsh ocr/build_ocr.sh` on macOS.",
            },
        )

    try:
        proc = subprocess.run(
            [str(binary), str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (
            "",
            {
                "extractor": "vision_ocr",
                "ocr_available": True,
                "ocr_error": str(exc),
            },
        )

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        return (
            "",
            {
                "extractor": "vision_ocr",
                "ocr_available": True,
                "ocr_error": err or f"OCR exited with code {proc.returncode}",
            },
        )

    return (
        proc.stdout.strip(),
        {
            "extractor": "vision_ocr",
            "ocr_available": True,
            "ocr_binary": str(binary),
        },
    )


def extract_text_file(path: Path) -> Tuple[str, Dict[str, Any]]:
    """Read a UTF-8 (with replacement fallback) text, markdown, or code file."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        encoding = "utf-8-replace"
    return text, {"extractor": "text", "encoding": encoding, "extension": path.suffix.lower()}


def extract_file(path: Path, ocr_bin: Optional[str] = None) -> ExtractionResult:
    """Extract text and file metadata from a supported file."""
    resolved = path.expanduser().resolve()
    kind = classify_kind(resolved)
    if kind is None:
        raise ValueError(f"Unsupported file type: {resolved.suffix or resolved.name}")

    stat = resolved.stat()
    digest = sha256_file(resolved)

    try:
        if kind in ("markdown", "text", "code"):
            text, meta = extract_text_file(resolved)
        elif kind == "pdf":
            text, meta = extract_pdf(resolved)
        elif kind == "image":
            text, meta = extract_image_ocr(resolved, ocr_bin=ocr_bin)
        else:
            text, meta = "", {"extractor": "unknown"}

        return ExtractionResult(
            path=str(resolved),
            kind=kind,
            text=text,
            sha256=digest,
            mtime=stat.st_mtime,
            size=stat.st_size,
            metadata=meta,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        return ExtractionResult(
            path=str(resolved),
            kind=kind,
            text="",
            sha256=digest,
            mtime=stat.st_mtime,
            size=stat.st_size,
            metadata={},
            error=str(exc),
        )


def discover_files(
    paths: Sequence[Path],
    *,
    recursive: bool = True,
    include_hidden: bool = False,
) -> List[Path]:
    """Discover all supported files under the given files or directories."""
    discovered: List[Path] = []
    seen: set[str] = set()

    for raw_path in paths:
        target = Path(raw_path).expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {raw_path}")

        if target.is_file():
            if classify_kind(target) is not None and str(target) not in seen:
                discovered.append(target)
                seen.add(str(target))
            continue

        if target.is_dir():
            if recursive:
                for root, dirs, files in os.walk(target):
                    dirs[:] = sorted(
                        d
                        for d in dirs
                        if d not in IGNORED_DIRS
                        and (include_hidden or not d.startswith("."))
                    )
                    for fname in sorted(files):
                        if not include_hidden and fname.startswith("."):
                            continue
                        fpath = Path(root) / fname
                        if classify_kind(fpath) is not None and str(fpath) not in seen:
                            discovered.append(fpath)
                            seen.add(str(fpath))
            else:
                for entry in sorted(target.iterdir()):
                    if entry.is_file():
                        if not include_hidden and entry.name.startswith("."):
                            continue
                        if classify_kind(entry) is not None and str(entry) not in seen:
                            discovered.append(entry)
                            seen.add(str(entry))

    return discovered


def index_paths(
    db: MemoryDB,
    paths: Sequence[Path],
    *,
    tags: Optional[Iterable[str]] = None,
    force: bool = False,
    recursive: bool = True,
    include_hidden: bool = False,
    ocr_bin: Optional[str] = None,
    max_chars: int = 1000,
    overlap: int = 150,
) -> IndexSummary:
    """Discover, extract, and incrementally index files into MemoryDB."""
    summary = IndexSummary()
    files = discover_files(paths, recursive=recursive, include_hidden=include_hidden)
    tag_tuple = tuple(tags) if tags else ()

    for fpath in files:
        try:
            # Fast-path SHA-256 skip check BEFORE running expensive OCR/PDF extraction
            if not force:
                existing = db.get_document_by_path(str(fpath))
                if existing is not None:
                    norm_tags = db._normalize_tags(tag_tuple)
                    if existing.tags == norm_tags:
                        current_sha = sha256_file(fpath)
                        if existing.sha256 == current_sha:
                            summary.skipped += 1
                            continue

            extracted = extract_file(fpath, ocr_bin=ocr_bin)
            if extracted.error:
                summary.failed += 1
                summary.errors.append({"path": str(fpath), "error": extracted.error})
                continue

            outcome = db.upsert_document(
                path=extracted.path,
                kind=extracted.kind,
                sha256=extracted.sha256,
                mtime=extracted.mtime,
                size=extracted.size,
                text=extracted.text,
                tags=tag_tuple,
                metadata=extracted.metadata,
                max_chars=max_chars,
                overlap=overlap,
                force=force,
            )
            if outcome.status == "indexed":
                summary.indexed += 1
            elif outcome.status == "updated":
                summary.updated += 1
            else:
                summary.skipped += 1
            summary.total_chunks += outcome.chunk_count
        except Exception as exc:
            summary.failed += 1
            summary.errors.append({"path": str(fpath), "error": str(exc)})

    return summary
