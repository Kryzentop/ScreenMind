"""ScreenMind — Local-first AI & OCR Personal Memory engine."""

from __future__ import annotations

from screenmind.db import ChunkRecord, DocumentRecord, MemoryDB, TextChunk, chunk_text
from screenmind.extractors import (
    ExtractionResult,
    IndexSummary,
    discover_files,
    extract_file,
    index_paths,
)
from screenmind.rag import Citation, RAGAssistant, RAGResponse
from screenmind.search import HybridSearchEngine, SearchResult
from screenmind.watcher import FolderWatcher, WatchEvent

__all__ = [
    "__version__",
    "ChunkRecord",
    "Citation",
    "DocumentRecord",
    "ExtractionResult",
    "FolderWatcher",
    "HybridSearchEngine",
    "IndexSummary",
    "MemoryDB",
    "RAGAssistant",
    "RAGResponse",
    "SearchResult",
    "TextChunk",
    "WatchEvent",
    "chunk_text",
    "discover_files",
    "extract_file",
    "index_paths",
]

__version__ = "0.1.0"
