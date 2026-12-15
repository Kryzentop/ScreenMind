"""SQLite + FTS5 storage layer for ScreenMind."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_DB_PATH = Path.home() / ".screenmind" / "memory.db"
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+", re.UNICODE)


def default_db_path() -> Path:
    """Resolve the default database path, respecting SCREENMIND_DB."""
    env_path = os.environ.get("SCREENMIND_DB")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_DB_PATH


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file without loading it all at once."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(65536)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class TextChunk:
    """A contiguous slice of extracted text ready for indexing."""

    chunk_index: int
    content: str
    char_start: int
    char_end: int
    token_count: int


@dataclass(frozen=True)
class DocumentRecord:
    """Stored document metadata."""

    id: int
    path: str
    kind: str
    sha256: str
    mtime: float
    size: int
    tags: Tuple[str, ...]
    metadata: Dict[str, Any]
    indexed_at: float


@dataclass(frozen=True)
class ChunkRecord:
    """Stored chunk joined with its parent document metadata."""

    id: int
    doc_id: int
    path: str
    kind: str
    tags: Tuple[str, ...]
    mtime: float
    chunk_index: int
    content: str
    char_start: int
    char_end: int
    token_count: int


@dataclass(frozen=True)
class UpsertOutcome:
    """Result of indexing a single document."""

    status: str  # "indexed" | "updated" | "skipped"
    doc_id: int
    chunk_count: int


@dataclass
class DBStats:
    """Summary statistics for a ScreenMind database."""

    db_path: str
    db_size_bytes: int
    document_count: int
    chunk_count: int
    total_source_bytes: int
    by_kind: Dict[str, int] = field(default_factory=dict)
    oldest_indexed_at: Optional[float] = None
    newest_indexed_at: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "db_path": self.db_path,
            "db_size_bytes": self.db_size_bytes,
            "document_count": self.document_count,
            "chunk_count": self.chunk_count,
            "total_source_bytes": self.total_source_bytes,
            "by_kind": dict(self.by_kind),
            "oldest_indexed_at": self.oldest_indexed_at,
            "newest_indexed_at": self.newest_indexed_at,
        }


def _find_split_point(text: str, start: int, hard_end: int) -> int:
    """Find a natural split boundary (paragraph, newline, sentence, or space)."""
    if hard_end >= len(text):
        return len(text)

    window = text[start:hard_end]
    min_offset = max(1, len(window) // 3)

    # Prefer paragraph break
    para = window.rfind("\n\n")
    if para >= min_offset:
        return start + para + 2

    # Then line break
    nl = window.rfind("\n")
    if nl >= min_offset:
        return start + nl + 1

    # Then sentence ending
    for sep in (". ", "! ", "? "):
        pos = window.rfind(sep)
        if pos >= min_offset:
            return start + pos + len(sep)

    # Then whitespace
    ws = window.rfind(" ")
    if ws >= min_offset:
        return start + ws + 1

    return hard_end


def chunk_text(
    text: str,
    max_chars: int = 1000,
    overlap: int = 150,
) -> List[TextChunk]:
    """Split text into overlapping, boundary-aware chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return []

    chunks: List[TextChunk] = []
    length = len(normalized)
    cursor = 0
    idx = 0

    while cursor < length:
        hard_end = min(cursor + max_chars, length)
        end = _find_split_point(normalized, cursor, hard_end)
        if end <= cursor:
            end = hard_end

        raw_slice = normalized[cursor:end]
        stripped = raw_slice.strip()
        if stripped:
            leading_ws = len(raw_slice) - len(raw_slice.lstrip())
            trailing_ws = len(raw_slice) - len(raw_slice.rstrip())
            char_start = cursor + leading_ws
            char_end = end - trailing_ws
            token_count = len(TOKEN_RE.findall(stripped))
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    content=stripped,
                    char_start=char_start,
                    char_end=char_end,
                    token_count=token_count,
                )
            )
            idx += 1

        if end >= length:
            break

        next_cursor = max(end - overlap, cursor + 1)
        # Advance next_cursor past partial word if possible
        if next_cursor > cursor and next_cursor < end:
            ws_pos = normalized.find(" ", next_cursor, end)
            if ws_pos != -1 and ws_pos + 1 < end:
                next_cursor = ws_pos + 1
        cursor = next_cursor

    return chunks


class MemoryDB:
    """SQLite database layer with FTS5 full-text index and SHA-256 deduplication."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        resolved = Path(db_path).expanduser().resolve() if db_path else default_db_path()
        self.db_path = resolved
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def __enter__(self) -> MemoryDB:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL,
                kind TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                mtime REAL NOT NULL,
                size INTEGER NOT NULL,
                tags TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                indexed_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_documents_kind ON documents(kind);
            CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);
            CREATE INDEX IF NOT EXISTS idx_documents_mtime ON documents(mtime);

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                token_count INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                content,
                path,
                kind,
                tags,
                tokenize='porter unicode61'
            );
            """
        )
        self._conn.commit()

    @staticmethod
    def _normalize_tags(tags: Optional[Iterable[str]]) -> Tuple[str, ...]:
        if not tags:
            return ()
        cleaned = sorted({t.strip().lower() for t in tags if t and t.strip()})
        return tuple(cleaned)

    def get_document_by_path(self, path: str) -> Optional[DocumentRecord]:
        """Look up a stored document by its normalized path."""
        row = self._conn.execute(
            "SELECT * FROM documents WHERE path = ?",
            (str(path),),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_document(row)

    def get_documents_by_sha256(self, digest: str) -> List[DocumentRecord]:
        """Return all stored documents sharing a SHA-256 digest."""
        rows = self._conn.execute(
            "SELECT * FROM documents WHERE sha256 = ? ORDER BY path",
            (digest,),
        ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def list_documents(self, kind: Optional[str] = None) -> List[DocumentRecord]:
        """List stored documents, optionally filtered by kind."""
        if kind:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE kind = ? ORDER BY mtime DESC",
                (kind,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY mtime DESC"
            ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def upsert_document(
        self,
        *,
        path: str,
        kind: str,
        sha256: str,
        mtime: float,
        size: int,
        text: str,
        tags: Optional[Iterable[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        max_chars: int = 1000,
        overlap: int = 150,
        force: bool = False,
    ) -> UpsertOutcome:
        """Insert or update a document and its FTS5-indexed chunks.

        If a document at ``path`` already exists with the same ``sha256`` and
        ``tags`` (and ``force`` is False), indexing is skipped cleanly.
        """
        norm_path = str(Path(path).expanduser().resolve())
        norm_tags = self._normalize_tags(tags)
        tags_json = json.dumps(list(norm_tags))
        tags_text = " ".join(norm_tags)
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        now = time.time()

        existing = self._conn.execute(
            "SELECT id, sha256, tags FROM documents WHERE path = ?",
            (norm_path,),
        ).fetchone()

        if existing is not None and not force:
            if existing["sha256"] == sha256 and existing["tags"] == tags_json:
                existing_chunks = self._conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE doc_id = ?",
                    (existing["id"],),
                ).fetchone()[0]
                return UpsertOutcome(
                    status="skipped",
                    doc_id=int(existing["id"]),
                    chunk_count=int(existing_chunks),
                )

        chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)

        with self._conn:
            if existing is not None:
                doc_id = int(existing["id"])
                self._conn.execute(
                    "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)",
                    (doc_id,),
                )
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self._conn.execute(
                    """
                    UPDATE documents
                    SET kind = ?, sha256 = ?, mtime = ?, size = ?, tags = ?, metadata = ?, indexed_at = ?
                    WHERE id = ?
                    """,
                    (kind, sha256, mtime, size, tags_json, meta_json, now, doc_id),
                )
                status = "updated"
            else:
                cur = self._conn.execute(
                    """
                    INSERT INTO documents (path, kind, sha256, mtime, size, tags, metadata, indexed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (norm_path, kind, sha256, mtime, size, tags_json, meta_json, now),
                )
                doc_id = int(cur.lastrowid)
                status = "indexed"

            for ch in chunks:
                cur = self._conn.execute(
                    """
                    INSERT INTO chunks (doc_id, chunk_index, content, char_start, char_end, token_count)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (doc_id, ch.chunk_index, ch.content, ch.char_start, ch.char_end, ch.token_count),
                )
                chunk_id = int(cur.lastrowid)
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (rowid, content, path, kind, tags)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (chunk_id, ch.content, norm_path, kind, tags_text),
                )

        return UpsertOutcome(status=status, doc_id=doc_id, chunk_count=len(chunks))

    def delete_document(self, path: str) -> bool:
        """Delete a document and its chunks/FTS entries by path."""
        norm_path = str(Path(path).expanduser().resolve())
        row = self._conn.execute(
            "SELECT id FROM documents WHERE path = ?",
            (norm_path,),
        ).fetchone()
        if row is None:
            return False
        doc_id = int(row["id"])
        with self._conn:
            self._conn.execute(
                "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return True

    def prune_missing(self) -> List[str]:
        """Remove documents whose source files no longer exist on disk."""
        rows = self._conn.execute("SELECT path FROM documents").fetchall()
        removed: List[str] = []
        for row in rows:
            path_str = str(row["path"])
            if not Path(path_str).exists():
                if self.delete_document(path_str):
                    removed.append(path_str)
        return removed

    def iter_chunks(
        self,
        kind: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> List[ChunkRecord]:
        """Return chunks with parent document metadata, optionally filtered."""
        sql = """
            SELECT
                c.id, c.doc_id, d.path, d.kind, d.tags, d.mtime,
                c.chunk_index, c.content, c.char_start, c.char_end, c.token_count
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
        """
        params: List[Any] = []
        if kind:
            sql += " WHERE d.kind = ?"
            params.append(kind)
        sql += " ORDER BY c.id"

        rows = self._conn.execute(sql, params).fetchall()
        required_tags = {t.strip().lower() for t in (tags or ()) if t.strip()}
        results: List[ChunkRecord] = []
        for r in rows:
            doc_tags = tuple(json.loads(r["tags"]))
            if required_tags and not required_tags.issubset(set(doc_tags)):
                continue
            results.append(
                ChunkRecord(
                    id=int(r["id"]),
                    doc_id=int(r["doc_id"]),
                    path=str(r["path"]),
                    kind=str(r["kind"]),
                    tags=doc_tags,
                    mtime=float(r["mtime"]),
                    chunk_index=int(r["chunk_index"]),
                    content=str(r["content"]),
                    char_start=int(r["char_start"]),
                    char_end=int(r["char_end"]),
                    token_count=int(r["token_count"]),
                )
            )
        return results

    def get_stats(self) -> DBStats:
        """Compute aggregate statistics about the database."""
        doc_row = self._conn.execute(
            """
            SELECT
                COUNT(*) AS doc_count,
                COALESCE(SUM(size), 0) AS total_bytes,
                MIN(indexed_at) AS oldest,
                MAX(indexed_at) AS newest
            FROM documents
            """
        ).fetchone()
        chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        kind_rows = self._conn.execute(
            "SELECT kind, COUNT(*) AS cnt FROM documents GROUP BY kind ORDER BY cnt DESC, kind ASC"
        ).fetchall()
        by_kind = {str(r["kind"]): int(r["cnt"]) for r in kind_rows}
        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0

        return DBStats(
            db_path=str(self.db_path),
            db_size_bytes=db_size,
            document_count=int(doc_row["doc_count"]),
            chunk_count=chunk_count,
            total_source_bytes=int(doc_row["total_bytes"]),
            by_kind=by_kind,
            oldest_indexed_at=float(doc_row["oldest"]) if doc_row["oldest"] is not None else None,
            newest_indexed_at=float(doc_row["newest"]) if doc_row["newest"] is not None else None,
        )

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=int(row["id"]),
            path=str(row["path"]),
            kind=str(row["kind"]),
            sha256=str(row["sha256"]),
            mtime=float(row["mtime"]),
            size=int(row["size"]),
            tags=tuple(json.loads(row["tags"])),
            metadata=json.loads(row["metadata"]),
            indexed_at=float(row["indexed_at"]),
        )
