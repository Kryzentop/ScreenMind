"""Local RAG pipeline using Ollama with graceful offline extractive fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from screenmind.search import HybridSearchEngine, SearchResult, tokenize

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class Citation:
    """A numbered source citation grounded in an indexed chunk."""

    index: int
    path: str
    kind: str
    chunk_index: int
    score: float
    snippet: str
    mtime: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "path": self.path,
            "kind": self.kind,
            "chunk_index": self.chunk_index,
            "score": round(self.score, 6),
            "snippet": self.snippet,
            "mtime": self.mtime,
        }


@dataclass
class RAGResponse:
    """Structured answer returned by RAGAssistant.ask()."""

    question: str
    answer: str
    mode: str  # "ollama" | "extractive"
    model: Optional[str]
    citations: List[Citation] = field(default_factory=list)
    ollama_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "mode": self.mode,
            "model": self.model,
            "citations": [c.to_dict() for c in self.citations],
            "ollama_error": self.ollama_error,
        }


def _resolve_ollama_endpoint(ollama_url: Optional[str] = None) -> str:
    base = (ollama_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).strip()
    if base.endswith("/api/generate"):
        return base
    return f"{base.rstrip('/')}/api/generate"


def _resolve_ollama_model(model: Optional[str] = None) -> str:
    return (model or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()


def _build_rag_prompt(question: str, results: Sequence[SearchResult]) -> str:
    """Construct a grounded prompt with numbered context snippets."""
    blocks: List[str] = []
    for idx, res in enumerate(results, start=1):
        name = Path(res.path).name
        blocks.append(
            f"[{idx}] Source: {name} ({res.path}, kind={res.kind}, chunk={res.chunk_index})\n"
            f"{res.content}"
        )
    context = "\n\n---\n\n".join(blocks)
    return (
        "You are ScreenMind, a private local personal memory assistant.\n"
        "Answer the user's question concisely using ONLY the retrieved local notes, code, "
        "PDFs, and OCR transcripts below. Cite sources inline using [1], [2], etc. "
        "If the context does not contain enough information, clearly state what is missing.\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def _synthesize_extractive(
    question: str,
    results: Sequence[SearchResult],
    citations: Sequence[Citation],
    *,
    max_sentences: int = 5,
) -> str:
    """Build a clean local extractive answer with inline citations when Ollama is offline."""
    query_terms = set(tokenize(question, drop_stopwords=True))
    scored_sentences: List[tuple[float, int, str]] = []
    seen_norm: set[str] = set()

    for citation, res in zip(citations, results):
        raw_parts = SENTENCE_SPLIT_RE.split(res.content.strip())
        for part in raw_parts:
            sentence = re.sub(r"\s+", " ", part).strip()
            if len(sentence) < 12:
                continue
            norm = sentence.lower()
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
            sent_terms = set(tokenize(sentence, drop_stopwords=True))
            overlap = len(query_terms & sent_terms)
            coverage = overlap / max(1, len(query_terms))
            rank_score = coverage * 0.65 + res.score * 0.35
            scored_sentences.append((rank_score, citation.index, sentence))

    scored_sentences.sort(key=lambda item: (-item[0], item[1]))
    chosen = scored_sentences[:max_sentences]

    if not chosen:
        lines = [
            f"- {c.snippet} [{c.index}]"
            for c in citations[:max_sentences]
        ]
        return "Relevant excerpts from your local memory:\n" + "\n".join(lines)

    bullets = [f"- {sentence} [{idx}]" for _, idx, sentence in chosen]
    return "Relevant findings from your local memory (extractive mode):\n" + "\n".join(bullets)


class RAGAssistant:
    """Retrieve local chunks via HybridSearchEngine and synthesize grounded answers."""

    def __init__(
        self,
        engine: HybridSearchEngine,
        *,
        ollama_url: Optional[str] = None,
        default_model: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.engine = engine
        self.ollama_url = _resolve_ollama_endpoint(ollama_url)
        self.default_model = _resolve_ollama_model(default_model)
        self.timeout = timeout

    def _call_ollama(self, prompt: str, model: str) -> str:
        payload = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            self.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        answer = str(data.get("response", "")).strip()
        if not answer:
            raise ValueError("Ollama returned an empty response")
        return answer

    def ask(
        self,
        question: str,
        *,
        model: Optional[str] = None,
        top_k: int = 5,
        kind: Optional[str] = None,
        tags: Optional[Iterable[str]] = None,
        offline: bool = False,
    ) -> RAGResponse:
        """Answer a question using local retrieval + optional local Ollama synthesis."""
        selected_model = _resolve_ollama_model(model or self.default_model)
        results = self.engine.search(
            question,
            kind=kind,
            tags=tags,
            limit=top_k,
        )

        if not results:
            return RAGResponse(
                question=question,
                answer="No matching memories were found in the local index for that question.",
                mode="extractive",
                model=None,
                citations=[],
            )

        citations = [
            Citation(
                index=idx,
                path=res.path,
                kind=res.kind,
                chunk_index=res.chunk_index,
                score=res.score,
                snippet=res.snippet,
                mtime=res.mtime,
            )
            for idx, res in enumerate(results, start=1)
        ]

        if not offline:
            prompt = _build_rag_prompt(question, results)
            try:
                answer = self._call_ollama(prompt, selected_model)
                return RAGResponse(
                    question=question,
                    answer=answer,
                    mode="ollama",
                    model=selected_model,
                    citations=citations,
                )
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                OSError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                ollama_error = str(exc)
        else:
            ollama_error = None

        extractive_answer = _synthesize_extractive(question, results, citations)
        return RAGResponse(
            question=question,
            answer=extractive_answer,
            mode="extractive",
            model=None,
            citations=citations,
            ollama_error=ollama_error,
        )
