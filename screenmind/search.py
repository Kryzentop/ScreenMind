"""Hybrid search engine combining SQLite FTS5 BM25, TF-IDF cosine similarity, and recency."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from screenmind.db import ChunkRecord, MemoryDB

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+", re.UNICODE)

STOPWORDS: Set[str] = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def tokenize(text: str, *, drop_stopwords: bool = False) -> List[str]:
    """Tokenize text into lowercase alphanumeric/underscore terms."""
    raw_tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    if not drop_stopwords:
        return raw_tokens
    filtered = [t for t in raw_tokens if t not in STOPWORDS and len(t) > 1]
    return filtered if filtered else raw_tokens


def _quote_fts_token(token: str) -> str:
    """Escape a single token for safe inclusion in an FTS5 MATCH expression."""
    cleaned = token.replace('"', '""')
    return f'"{cleaned}"'


def build_fts_queries(query: str) -> Tuple[str, str]:
    """Build strict (AND) and relaxed (OR) sanitized FTS5 MATCH expressions."""
    tokens = tokenize(query, drop_stopwords=True)
    if not tokens:
        tokens = tokenize(query, drop_stopwords=False)
    if not tokens:
        return "", ""

    unique_tokens: List[str] = []
    seen: Set[str] = set()
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            unique_tokens.append(tok)

    quoted = [_quote_fts_token(t) for t in unique_tokens]
    strict_q = " AND ".join(quoted)
    relaxed_q = " OR ".join(quoted)
    return strict_q, relaxed_q


def build_snippet(
    content: str,
    query_terms: Sequence[str],
    *,
    max_length: int = 240,
    highlight_start: str = "**",
    highlight_end: str = "**",
) -> str:
    """Extract a contextual snippet around matched query terms with highlighting."""
    collapsed = re.sub(r"\s+", " ", content).strip()
    if not collapsed:
        return ""

    terms = sorted(
        {t.lower() for t in query_terms if t and len(t) >= 2},
        key=len,
        reverse=True,
    )
    if not terms:
        terms = sorted({t.lower() for t in query_terms if t}, key=len, reverse=True)

    pattern: Optional[re.Pattern[str]] = None
    if terms:
        escaped = "|".join(re.escape(t) for t in terms)
        pattern = re.compile(rf"(?i)\b(?:{escaped})\w*")

    if len(collapsed) <= max_length:
        window = collapsed
        prefix = ""
        suffix = ""
    else:
        best_pos = 0
        if pattern is not None:
            matches = [m.start() for m in pattern.finditer(collapsed)]
            if matches:
                # Pick the window with the highest match density
                best_count = -1
                for pos in matches:
                    end_pos = pos + max_length
                    count = sum(1 for m in matches if pos <= m < end_pos)
                    if count > best_count:
                        best_count = count
                        best_pos = pos

        start = max(0, best_pos - max_length // 4)
        if start > 0:
            space = collapsed.find(" ", start)
            if space != -1 and space < start + 25:
                start = space + 1

        end = min(len(collapsed), start + max_length)
        if end < len(collapsed):
            space = collapsed.rfind(" ", start, end)
            if space > start + max_length // 2:
                end = space

        window = collapsed[start:end].strip()
        prefix = "…" if start > 0 else ""
        suffix = "…" if end < len(collapsed) else ""

    if pattern is not None and (highlight_start or highlight_end):
        window = pattern.sub(
            lambda m: f"{highlight_start}{m.group(0)}{highlight_end}",
            window,
        )

    return f"{prefix}{window}{suffix}"


@dataclass(frozen=True)
class SearchResult:
    """A single ranked search match."""

    chunk_id: int
    doc_id: int
    path: str
    kind: str
    tags: Tuple[str, ...]
    mtime: float
    chunk_index: int
    content: str
    snippet: str
    score: float
    bm25_score: float
    tfidf_score: float
    recency_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "path": self.path,
            "kind": self.kind,
            "tags": list(self.tags),
            "mtime": self.mtime,
            "chunk_index": self.chunk_index,
            "snippet": self.snippet,
            "content": self.content,
            "score": round(self.score, 6),
            "bm25_score": round(self.bm25_score, 6),
            "tfidf_score": round(self.tfidf_score, 6),
            "recency_score": round(self.recency_score, 6),
        }


class HybridSearchEngine:
    """Hybrid search combining SQLite FTS5 BM25 + TF-IDF cosine similarity + recency."""

    def __init__(
        self,
        db: MemoryDB,
        *,
        bm25_weight: float = 0.55,
        tfidf_weight: float = 0.35,
        recency_weight: float = 0.10,
        recency_half_life_days: float = 30.0,
    ) -> None:
        self.db = db
        self.bm25_weight = bm25_weight
        self.tfidf_weight = tfidf_weight
        self.recency_weight = recency_weight
        self.recency_half_life_days = max(1.0, recency_half_life_days)

    def _query_fts5(
        self,
        match_expr: str,
        *,
        kind: Optional[str],
        limit: int,
    ) -> List[Tuple[ChunkRecord, float]]:
        """Execute an FTS5 BM25 query and return (ChunkRecord, positive_bm25_score)."""
        if not match_expr:
            return []

        sql = """
            SELECT
                c.id, c.doc_id, d.path, d.kind, d.tags, d.mtime,
                c.chunk_index, c.content, c.char_start, c.char_end, c.token_count,
                bm25(chunks_fts, 10.0, 2.0, 1.0, 3.0) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            JOIN documents d ON d.id = c.doc_id
            WHERE chunks_fts MATCH ?
        """
        params: List[Any] = [match_expr]
        if kind:
            sql += " AND d.kind = ?"
            params.append(kind)
        sql += " ORDER BY rank ASC LIMIT ?"
        params.append(limit)

        try:
            rows = self.db.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

        results: List[Tuple[ChunkRecord, float]] = []
        for row in rows:
            # SQLite FTS5 bm25() returns negative scores where lower = better.
            raw_score = max(0.0, -float(row["rank"]))
            record = ChunkRecord(
                id=int(row["id"]),
                doc_id=int(row["doc_id"]),
                path=str(row["path"]),
                kind=str(row["kind"]),
                tags=tuple(json.loads(row["tags"])),
                mtime=float(row["mtime"]),
                chunk_index=int(row["chunk_index"]),
                content=str(row["content"]),
                char_start=int(row["char_start"]),
                char_end=int(row["char_end"]),
                token_count=int(row["token_count"]),
            )
            results.append((record, raw_score))
        return results

    @staticmethod
    def _compute_tfidf_scores(
        query_tokens: List[str],
        corpus_chunks: Sequence[ChunkRecord],
        candidate_ids: Set[int],
    ) -> Dict[int, float]:
        """Compute TF-IDF cosine similarity for candidate chunks against query_tokens."""
        if not query_tokens or not corpus_chunks:
            return {}

        n_docs = len(corpus_chunks)
        df: Counter[str] = Counter()
        chunk_term_counts: Dict[int, Counter[str]] = {}

        for ch in corpus_chunks:
            tokens = tokenize(f"{ch.content} {ch.path} {' '.join(ch.tags)}", drop_stopwords=True)
            counts = Counter(tokens)
            for term in counts.keys():
                df[term] += 1
            if ch.id in candidate_ids:
                chunk_term_counts[ch.id] = counts

        def idf(term: str) -> float:
            return math.log((n_docs + 1.0) / (df.get(term, 0) + 1.0)) + 1.0

        q_counts = Counter(query_tokens)
        q_vec: Dict[str, float] = {
            t: (1.0 + math.log(cnt)) * idf(t) for t, cnt in q_counts.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return {}

        scores: Dict[int, float] = {}
        for cid, counts in chunk_term_counts.items():
            if not counts:
                scores[cid] = 0.0
                continue
            d_vec_norm_sq = 0.0
            dot = 0.0
            for term, cnt in counts.items():
                weight = (1.0 + math.log(cnt)) * idf(term)
                d_vec_norm_sq += weight * weight
                q_w = q_vec.get(term)
                if q_w is not None:
                    dot += q_w * weight
            d_norm = math.sqrt(d_vec_norm_sq)
            scores[cid] = (dot / (q_norm * d_norm)) if d_norm > 0.0 else 0.0

        return scores

    def _recency_score(self, mtime: float, now: float) -> float:
        age_days = max(0.0, (now - mtime) / 86400.0)
        return math.exp(-age_days / self.recency_half_life_days)

    def search(
        self,
        query: str,
        *,
        kind: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        path_prefix: Optional[str] = None,
        limit: int = 10,
        highlight_start: str = "**",
        highlight_end: str = "**",
        now: Optional[float] = None,
    ) -> List[SearchResult]:
        """Run hybrid FTS5 BM25 + TF-IDF cosine + recency search."""
        query = query.strip()
        if not query or limit <= 0:
            return []

        now_ts = now if now is not None else time.time()
        required_tags = {t.strip().lower() for t in (tags or ()) if t and t.strip()}
        strict_fts, relaxed_fts = build_fts_queries(query)
        query_tokens = tokenize(query, drop_stopwords=True)
        candidate_cap = max(limit * 8, 50)

        # Stage 1: FTS5 BM25 candidate retrieval (strict AND first, then relaxed OR)
        bm25_raw: Dict[int, float] = {}
        candidates: Dict[int, ChunkRecord] = {}

        for record, score in self._query_fts5(strict_fts, kind=kind, limit=candidate_cap):
            candidates[record.id] = record
            # Give strict AND matches a slight boost over relaxed OR-only matches
            bm25_raw[record.id] = score * 1.25 + 0.25

        if len(candidates) < candidate_cap and relaxed_fts and relaxed_fts != strict_fts:
            for record, score in self._query_fts5(relaxed_fts, kind=kind, limit=candidate_cap):
                if record.id not in candidates:
                    candidates[record.id] = record
                    bm25_raw[record.id] = score

        # Load corpus chunks for IDF calculation (and fallback candidate recall if needed)
        corpus_chunks = self.db.iter_chunks(kind=kind)
        if not corpus_chunks:
            return []

        # Apply tag and path_prefix filters
        def _matches_filters(ch: ChunkRecord) -> bool:
            if required_tags and not required_tags.issubset(set(ch.tags)):
                return False
            if path_prefix and not ch.path.startswith(path_prefix):
                return False
            return True

        filtered_corpus = [ch for ch in corpus_chunks if _matches_filters(ch)]
        if not filtered_corpus:
            return []

        candidates = {cid: ch for cid, ch in candidates.items() if _matches_filters(ch)}

        # If FTS5 found fewer candidates than limit, include corpus chunks for TF-IDF recall
        if len(candidates) < limit:
            for ch in filtered_corpus:
                candidates.setdefault(ch.id, ch)

        # Stage 2: TF-IDF cosine similarity across candidates
        tfidf_scores = self._compute_tfidf_scores(
            query_tokens=query_tokens,
            corpus_chunks=corpus_chunks,
            candidate_ids=set(candidates.keys()),
        )

        # Normalize BM25 scores into [0, 1]
        max_bm25 = max((bm25_raw.get(cid, 0.0) for cid in candidates), default=0.0)

        ranked: List[SearchResult] = []
        for cid, ch in candidates.items():
            raw_b = bm25_raw.get(cid, 0.0)
            bm25_norm = (
                0.5 * (raw_b / max_bm25) + 0.5 * (raw_b / (raw_b + 2.0))
                if max_bm25 > 0.0 and raw_b > 0.0
                else 0.0
            )
            tfidf_val = tfidf_scores.get(cid, 0.0)

            # Ignore chunks with zero lexical match
            if bm25_norm == 0.0 and tfidf_val == 0.0:
                continue

            recency_val = self._recency_score(ch.mtime, now_ts)
            combined = (
                self.bm25_weight * bm25_norm
                + self.tfidf_weight * tfidf_val
                + self.recency_weight * recency_val
            )
            snippet = build_snippet(
                ch.content,
                query_tokens,
                highlight_start=highlight_start,
                highlight_end=highlight_end,
            )
            ranked.append(
                SearchResult(
                    chunk_id=ch.id,
                    doc_id=ch.doc_id,
                    path=ch.path,
                    kind=ch.kind,
                    tags=ch.tags,
                    mtime=ch.mtime,
                    chunk_index=ch.chunk_index,
                    content=ch.content,
                    snippet=snippet,
                    score=combined,
                    bm25_score=bm25_norm,
                    tfidf_score=tfidf_val,
                    recency_score=recency_val,
                )
            )

        ranked.sort(key=lambda r: (-r.score, -r.mtime, r.chunk_id))
        return ranked[:limit]
