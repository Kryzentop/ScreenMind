"""Lightweight polling folder watcher for incremental local indexing."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from screenmind.db import MemoryDB
from screenmind.extractors import discover_files, extract_file


@dataclass(frozen=True)
class WatchEvent:
    """Represents a filesystem change processed by FolderWatcher."""

    event_type: str  # "created" | "modified" | "deleted"
    path: str
    status: str  # "indexed" | "updated" | "skipped" | "deleted" | "failed"
    chunk_count: int = 0
    error: Optional[str] = None


class FolderWatcher:
    """Polls directories for new/modified screenshots and notes and indexes them incrementally."""

    def __init__(
        self,
        db: MemoryDB,
        *,
        tags: Optional[Iterable[str]] = None,
        recursive: bool = True,
        include_hidden: bool = False,
        prune_deleted: bool = False,
        ocr_bin: Optional[str] = None,
    ) -> None:
        self.db = db
        self.tags = tuple(tags) if tags else ()
        self.recursive = recursive
        self.include_hidden = include_hidden
        self.prune_deleted = prune_deleted
        self.ocr_bin = ocr_bin
        self._snapshot: Dict[str, Tuple[int, int]] = {}

    def _scan(self, directories: Sequence[Path]) -> Dict[str, Tuple[int, int]]:
        files = discover_files(
            directories,
            recursive=self.recursive,
            include_hidden=self.include_hidden,
        )
        state: Dict[str, Tuple[int, int]] = {}
        for fpath in files:
            try:
                st = fpath.stat()
                state[str(fpath)] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
        return state

    def _index_single(self, path_str: str, event_type: str) -> WatchEvent:
        fpath = Path(path_str)
        try:
            extracted = extract_file(fpath, ocr_bin=self.ocr_bin)
            if extracted.error:
                return WatchEvent(
                    event_type=event_type,
                    path=path_str,
                    status="failed",
                    error=extracted.error,
                )
            outcome = self.db.upsert_document(
                path=extracted.path,
                kind=extracted.kind,
                sha256=extracted.sha256,
                mtime=extracted.mtime,
                size=extracted.size,
                text=extracted.text,
                tags=self.tags,
                metadata=extracted.metadata,
            )
            return WatchEvent(
                event_type=event_type,
                path=path_str,
                status=outcome.status,
                chunk_count=outcome.chunk_count,
            )
        except Exception as exc:
            return WatchEvent(
                event_type=event_type,
                path=path_str,
                status="failed",
                error=str(exc),
            )

    def poll_once(self, directories: Sequence[Path]) -> List[WatchEvent]:
        """Run a single scan cycle and index any new or modified files."""
        current = self._scan(directories)
        events: List[WatchEvent] = []

        for path_str, sig in sorted(current.items()):
            prev_sig = self._snapshot.get(path_str)
            if prev_sig is None:
                events.append(self._index_single(path_str, "created"))
            elif prev_sig != sig:
                events.append(self._index_single(path_str, "modified"))

        if self.prune_deleted:
            removed_paths = sorted(set(self._snapshot.keys()) - set(current.keys()))
            for path_str in removed_paths:
                if self.db.delete_document(path_str):
                    events.append(
                        WatchEvent(
                            event_type="deleted",
                            path=path_str,
                            status="deleted",
                        )
                    )

        self._snapshot = current
        return events

    def watch(
        self,
        directories: Sequence[Path],
        *,
        interval: float = 2.0,
        max_cycles: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
        on_event: Optional[Callable[[WatchEvent], None]] = None,
    ) -> List[WatchEvent]:
        """Continuously watch directories until interrupted, stopped, or max_cycles reached."""
        if interval <= 0:
            raise ValueError("interval must be positive")

        resolved_dirs = [Path(d).expanduser().resolve() for d in directories]
        for d in resolved_dirs:
            if not d.exists():
                raise FileNotFoundError(f"Watch path does not exist: {d}")

        all_events: List[WatchEvent] = []
        cycles = 0

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                cycle_events = self.poll_once(resolved_dirs)
                for ev in cycle_events:
                    all_events.append(ev)
                    if on_event is not None:
                        on_event(ev)

                cycles += 1
                if max_cycles is not None and cycles >= max_cycles:
                    break

                if stop_event is not None:
                    if stop_event.wait(interval):
                        break
                else:
                    time.sleep(interval)
        except KeyboardInterrupt:
            pass

        return all_events
