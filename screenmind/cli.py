"""Command-line interface for ScreenMind."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Sequence

from screenmind import __version__
from screenmind.db import MemoryDB
from screenmind.extractors import index_paths
from screenmind.rag import RAGAssistant
from screenmind.search import HybridSearchEngine
from screenmind.watcher import FolderWatcher, WatchEvent


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _format_ts(ts: Optional[float]) -> str:
    if ts is None:
        return "n/a"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _add_db_arg(parser: argparse.ArgumentParser, *, suppress_default: bool = False) -> None:
    kwargs: dict[str, Any] = {
        "help": "Path to SQLite memory database (default: ~/.screenmind/memory.db or $SCREENMIND_DB)",
    }
    if suppress_default:
        kwargs["default"] = argparse.SUPPRESS
    parser.add_argument("--db", **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="screenmind",
        description="ScreenMind — Local-first AI & OCR Personal Memory engine.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"screenmind {__version__}",
    )
    _add_db_arg(parser)

    subparsers = parser.add_subparsers(dest="command", required=True)

    # index
    p_index = subparsers.add_parser(
        "index",
        help="Index files or directories into local memory.",
    )
    _add_db_arg(p_index, suppress_default=True)
    p_index.add_argument(
        "paths",
        nargs="+",
        help="Files or directories to index.",
    )
    p_index.add_argument(
        "--tag",
        action="append",
        dest="tags",
        default=[],
        help="Attach a tag to indexed documents (repeatable).",
    )
    p_index.add_argument(
        "--force",
        action="store_true",
        help="Force re-indexing even when SHA-256 hash matches.",
    )
    p_index.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not recurse into subdirectories.",
    )
    p_index.add_argument(
        "--ocr-bin",
        default=None,
        help="Path to compiled Apple Vision OCR binary (vision-ocr).",
    )
    p_index.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    # search
    p_search = subparsers.add_parser(
        "search",
        help="Hybrid FTS5 BM25 + TF-IDF search over local memory.",
    )
    _add_db_arg(p_search, suppress_default=True)
    p_search.add_argument(
        "query",
        nargs="+",
        help="Search query terms.",
    )
    p_search.add_argument(
        "--kind",
        choices=("markdown", "text", "code", "pdf", "image"),
        default=None,
        help="Filter results by document kind.",
    )
    p_search.add_argument(
        "--tag",
        action="append",
        dest="tags",
        default=[],
        help="Filter results by tag (repeatable).",
    )
    p_search.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of results to return (default: 10).",
    )
    p_search.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    # ask
    p_ask = subparsers.add_parser(
        "ask",
        help="Ask a question over local memory (Ollama RAG with offline extractive fallback).",
    )
    _add_db_arg(p_ask, suppress_default=True)
    p_ask.add_argument(
        "question",
        nargs="+",
        help="Natural-language question.",
    )
    p_ask.add_argument(
        "--model",
        default=None,
        help="Ollama model name (default: $OLLAMA_MODEL or llama3.2).",
    )
    p_ask.add_argument(
        "--ollama-url",
        default=None,
        help="Ollama server URL (default: $OLLAMA_HOST or http://localhost:11434).",
    )
    p_ask.add_argument(
        "--kind",
        choices=("markdown", "text", "code", "pdf", "image"),
        default=None,
        help="Restrict retrieval to a specific document kind.",
    )
    p_ask.add_argument(
        "--tag",
        action="append",
        dest="tags",
        default=[],
        help="Restrict retrieval to documents matching tag (repeatable).",
    )
    p_ask.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve as context (default: 5).",
    )
    p_ask.add_argument(
        "--offline",
        action="store_true",
        help="Skip Ollama and use local extractive citations only.",
    )
    p_ask.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    # watch
    p_watch = subparsers.add_parser(
        "watch",
        help="Watch one or more directories and incrementally index changes.",
    )
    _add_db_arg(p_watch, suppress_default=True)
    p_watch.add_argument(
        "dirs",
        nargs="+",
        help="Directories to watch.",
    )
    p_watch.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Polling interval in seconds (default: 2.0).",
    )
    p_watch.add_argument(
        "--tag",
        action="append",
        dest="tags",
        default=[],
        help="Attach a tag to watched files (repeatable).",
    )
    p_watch.add_argument(
        "--prune-deleted",
        action="store_true",
        help="Remove deleted files from the index automatically.",
    )
    p_watch.add_argument(
        "--ocr-bin",
        default=None,
        help="Path to compiled Apple Vision OCR binary (vision-ocr).",
    )

    # stats
    p_stats = subparsers.add_parser(
        "stats",
        help="Show index statistics and database overview.",
    )
    _add_db_arg(p_stats, suppress_default=True)
    p_stats.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    return parser


def _cmd_index(args: argparse.Namespace, db: MemoryDB) -> int:
    started = time.perf_counter()
    paths = [Path(p) for p in args.paths]
    try:
        summary = index_paths(
            db,
            paths,
            tags=args.tags,
            force=args.force,
            recursive=not args.no_recursive,
            ocr_bin=args.ocr_bin,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - started
    if args.as_json:
        payload = summary.to_dict()
        payload["elapsed_seconds"] = round(elapsed, 4)
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Indexed: {summary.indexed} | Updated: {summary.updated} | "
            f"Skipped: {summary.skipped} | Failed: {summary.failed} "
            f"({summary.total_chunks} chunks in {elapsed:.2f}s)"
        )
        for err in summary.errors:
            print(f"  ! {err['path']}: {err['error']}", file=sys.stderr)
    return 0 if summary.failed == 0 else 2


def _cmd_search(args: argparse.Namespace, db: MemoryDB) -> int:
    query = " ".join(args.query).strip()
    engine = HybridSearchEngine(db)
    results = engine.search(
        query,
        kind=args.kind,
        tags=args.tags,
        limit=args.limit,
    )

    if args.as_json:
        print(
            json.dumps(
                {
                    "query": query,
                    "count": len(results),
                    "results": [r.to_dict() for r in results],
                },
                indent=2,
            )
        )
        return 0

    if not results:
        print(f'No matches found for "{query}".')
        return 0

    for idx, res in enumerate(results, start=1):
        tags_suffix = f" tags=[{', '.join(res.tags)}]" if res.tags else ""
        print(
            f"{idx}. [{res.kind}] {res.path} (chunk #{res.chunk_index}, "
            f"score={res.score:.3f}, bm25={res.bm25_score:.2f}, tfidf={res.tfidf_score:.2f})"
            f"{tags_suffix}"
        )
        print(f"   {res.snippet}")
    return 0


def _cmd_ask(args: argparse.Namespace, db: MemoryDB) -> int:
    question = " ".join(args.question).strip()
    engine = HybridSearchEngine(db)
    assistant = RAGAssistant(
        engine,
        ollama_url=args.ollama_url,
        default_model=args.model,
    )
    response = assistant.ask(
        question,
        model=args.model,
        top_k=args.top_k,
        kind=args.kind,
        tags=args.tags,
        offline=args.offline,
    )

    if args.as_json:
        print(json.dumps(response.to_dict(), indent=2))
        return 0

    mode_label = f"ollama:{response.model}" if response.mode == "ollama" else "offline-extractive"
    print(f"[{mode_label}]")
    print(response.answer)
    if response.citations:
        print("\nSources:")
        for cit in response.citations:
            print(f"  [{cit.index}] ({cit.kind}) {cit.path} [chunk #{cit.chunk_index}, score={cit.score:.3f}]")
    if response.ollama_error and not args.offline:
        print(f"\nNote: Ollama unavailable ({response.ollama_error}); used local extractive fallback.", file=sys.stderr)
    return 0


def _cmd_watch(args: argparse.Namespace, db: MemoryDB) -> int:
    dirs = [Path(d) for d in args.dirs]
    watcher = FolderWatcher(
        db,
        tags=args.tags,
        prune_deleted=args.prune_deleted,
        ocr_bin=args.ocr_bin,
    )

    def _on_event(ev: WatchEvent) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        if ev.status == "failed":
            print(f"[{ts}] {ev.event_type:<8} FAILED  {ev.path}: {ev.error}", file=sys.stderr)
        elif ev.status != "skipped":
            print(f"[{ts}] {ev.event_type:<8} {ev.status:<7} {ev.path} ({ev.chunk_count} chunks)")

    joined = ", ".join(str(Path(d).expanduser().resolve()) for d in dirs)
    print(f"Watching {joined} every {args.interval:.1f}s (Ctrl+C to stop)...")
    try:
        watcher.watch(dirs, interval=args.interval, on_event=_on_event)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_stats(args: argparse.Namespace, db: MemoryDB) -> int:
    stats = db.get_stats()
    if args.as_json:
        print(json.dumps(stats.to_dict(), indent=2))
        return 0

    print(f"Database:    {stats.db_path} ({_format_bytes(stats.db_size_bytes)})")
    print(f"Documents:   {stats.document_count}")
    print(f"Chunks:      {stats.chunk_count}")
    print(f"Source size: {_format_bytes(stats.total_source_bytes)}")
    print(f"First index: {_format_ts(stats.oldest_indexed_at)}")
    print(f"Last index:  {_format_ts(stats.newest_indexed_at)}")
    if stats.by_kind:
        print("By kind:")
        for kind, count in stats.by_kind.items():
            print(f"  - {kind:<10} {count}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    db_path = Path(args.db) if getattr(args, "db", None) else None

    with MemoryDB(db_path) as db:
        if args.command == "index":
            return _cmd_index(args, db)
        if args.command == "search":
            return _cmd_search(args, db)
        if args.command == "ask":
            return _cmd_ask(args, db)
        if args.command == "watch":
            return _cmd_watch(args, db)
        if args.command == "stats":
            return _cmd_stats(args, db)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
