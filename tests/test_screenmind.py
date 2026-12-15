"""Comprehensive unit and integration tests for ScreenMind."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import stat
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List

from screenmind import cli
from screenmind.db import MemoryDB, chunk_text
from screenmind.extractors import (
    extract_file,
    extract_pdf_pure_python,
    index_paths,
)
from screenmind.rag import RAGAssistant
from screenmind.search import HybridSearchEngine, build_snippet
from screenmind.watcher import FolderWatcher


def _make_minimal_pdf(text: str, compress: bool = True) -> bytes:
    """Construct a valid minimal single-page PDF containing ``text``."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content_stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    if compress:
        stream_body = zlib.compress(content_stream)
        stream_dict = f"<< /Length {len(stream_body)} /Filter /FlateDecode >>".encode("ascii")
    else:
        stream_body = content_stream
        stream_dict = f"<< /Length {len(stream_body)} >>".encode("ascii")

    objects: List[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n",
        b"4 0 obj " + stream_dict + b"\nstream\n" + stream_body + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    for obj in objects:
        out.extend(obj)
    out.extend(b"%%EOF\n")
    return bytes(out)


class _MockOllamaHandler(http.server.BaseHTTPRequestHandler):
    received_payloads: List[Dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        payload = json.loads(body)
        self.__class__.received_payloads.append(payload)

        resp = json.dumps(
            {
                "model": payload.get("model"),
                "response": "SQLite WAL mode allows concurrent readers alongside writers [1].",
                "done": True,
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class ScreenMindTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "test_memory.db"
        self.docs_dir = self.root / "docs"
        self.docs_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_doc(self, rel_path: str, content: str) -> Path:
        target = self.docs_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    # 1. Chunking
    def test_chunk_text_boundaries_and_overlap(self) -> None:
        paragraphs = [f"Paragraph {i}: " + ("alpha beta gamma " * 12) for i in range(6)]
        text = "\n\n".join(paragraphs)
        chunks = chunk_text(text, max_chars=350, overlap=60)

        self.assertGreater(len(chunks), 2)
        for i, ch in enumerate(chunks):
            self.assertEqual(ch.chunk_index, i)
            self.assertGreater(ch.token_count, 0)
            self.assertLessEqual(len(ch.content), 360)
            self.assertGreater(ch.char_end, ch.char_start)
        # Ensure empty/whitespace text produces no chunks
        self.assertEqual(chunk_text("   \n\t  "), [])

    # 2. Indexing & SHA-256 deduplication
    def test_index_and_sha256_deduplication(self) -> None:
        note = self._write_doc("notes/architecture.md", "# Architecture\nSQLite WAL mode rocks.")
        code = self._write_doc("src/cache.py", "def configure_redis():\n    return {'port': 6379}\n")

        with MemoryDB(self.db_path) as db:
            first = index_paths(db, [self.docs_dir], tags=["project"])
            self.assertEqual(first.indexed, 2)
            self.assertEqual(first.updated, 0)
            self.assertEqual(first.skipped, 0)
            self.assertEqual(first.failed, 0)

            # Re-indexing unchanged files should skip both via SHA-256 check
            second = index_paths(db, [self.docs_dir], tags=["project"])
            self.assertEqual(second.indexed, 0)
            self.assertEqual(second.updated, 0)
            self.assertEqual(second.skipped, 2)

            # Modify one file -> should update only that file and purge stale chunks
            note.write_text("# Architecture\nReplaced content with vectorless hybrid search.", encoding="utf-8")
            third = index_paths(db, [self.docs_dir], tags=["project"])
            self.assertEqual(third.indexed, 0)
            self.assertEqual(third.updated, 1)
            self.assertEqual(third.skipped, 1)

            engine = HybridSearchEngine(db)
            old_hits = engine.search("WAL mode rocks")
            new_hits = engine.search("vectorless hybrid search")
            self.assertEqual(old_hits, [])
            self.assertEqual(len(new_hits), 1)
            self.assertEqual(Path(new_hits[0].path).resolve(), note.resolve())
            self.assertEqual(db.get_document_by_path(str(code.resolve())).kind, "code")  # type: ignore[union-attr]

    # 3. Pure-Python PDF extraction
    def test_pdf_pure_python_extraction_and_indexing(self) -> None:
        pdf_path = self.docs_dir / "quarterly_report.pdf"
        pdf_path.write_bytes(
            _make_minimal_pdf("ScreenMind Quarterly Revenue hit 42M in Q4", compress=True)
        )

        extracted_text = extract_pdf_pure_python(pdf_path)
        self.assertIn("Quarterly Revenue hit 42M", extracted_text)

        with MemoryDB(self.db_path) as db:
            summary = index_paths(db, [pdf_path])
            self.assertEqual(summary.indexed, 1)
            engine = HybridSearchEngine(db)
            hits = engine.search("Quarterly Revenue 42M", kind="pdf")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].kind, "pdf")
            self.assertIn("42M", hits[0].content)

    # 4. Image OCR integration with mock OCR helper
    def test_image_ocr_with_mock_binary(self) -> None:
        img_path = self.docs_dir / "receipt_screenshot.png"
        img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-payload")

        mock_ocr = self.root / "mock-vision-ocr"
        mock_ocr.write_text(
            "#!/bin/sh\necho 'Invoice #9941 Total $128.50 Cloud GPU Rental'\n",
            encoding="utf-8",
        )
        mock_ocr.chmod(mock_ocr.stat().st_mode | stat.S_IXUSR)

        with MemoryDB(self.db_path) as db:
            summary = index_paths(db, [img_path], ocr_bin=str(mock_ocr))
            self.assertEqual(summary.indexed, 1)

            engine = HybridSearchEngine(db)
            hits = engine.search("Invoice 9941 GPU", kind="image")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].kind, "image")
            self.assertIn("$128.50", hits[0].content)

    # 5. Graceful fallback when OCR binary is missing
    def test_image_ocr_graceful_without_binary(self) -> None:
        img_path = self.docs_dir / "diagram.heic"
        img_path.write_bytes(b"fake-heic-bytes")

        # Point explicit binary to nonexistent path and clear env override
        prev = os.environ.pop("SCREENMIND_OCR_BIN", None)
        try:
            res = extract_file(img_path, ocr_bin=str(self.root / "does-not-exist"))
        finally:
            if prev is not None:
                os.environ["SCREENMIND_OCR_BIN"] = prev

        self.assertIsNone(res.error)
        self.assertEqual(res.kind, "image")
        # Even if repo-local vision-ocr wasn't built yet, extraction never crashes
        self.assertIn("extractor", res.metadata)

    # 6. FTS5 + Hybrid ranking accuracy
    def test_fts5_and_hybrid_ranking(self) -> None:
        high = self._write_doc(
            "sqlite_guide.md",
            "SQLite FTS5 BM25 ranking combined with TF-IDF cosine similarity powers ScreenMind hybrid search. "
            "FTS5 BM25 provides fast inverted-index retrieval.",
        )
        low = self._write_doc(
            "grocery_list.txt",
            "Buy apples, bananas, coffee, and read an article about sqlite sometime next month.",
        )
        unrelated = self._write_doc(
            "garden.md",
            "Plant tomatoes and basil in sunny soil with regular watering.",
        )

        with MemoryDB(self.db_path) as db:
            index_paths(db, [self.docs_dir])
            engine = HybridSearchEngine(db)
            results = engine.search("SQLite FTS5 BM25 hybrid search")

            self.assertGreaterEqual(len(results), 2)
            self.assertEqual(Path(results[0].path).resolve(), high.resolve())
            self.assertGreater(results[0].score, results[1].score)
            self.assertGreater(results[0].bm25_score, 0.0)
            self.assertGreater(results[0].tfidf_score, 0.0)
            result_paths = {Path(r.path).resolve() for r in results}
            self.assertNotIn(unrelated.resolve(), result_paths)
            self.assertIn(low.resolve(), result_paths)

    # 7. Recency boost
    def test_recency_boost_ranks_newer_document_higher(self) -> None:
        old_doc = self._write_doc("old_note.md", "Kubernetes ingress timeout configuration is 60 seconds.")
        new_doc = self._write_doc("new_note.md", "Kubernetes ingress timeout configuration is 60 seconds.")

        now = time.time()
        sixty_days_ago = now - 60 * 86400
        os.utime(old_doc, (sixty_days_ago, sixty_days_ago))
        os.utime(new_doc, (now, now))

        with MemoryDB(self.db_path) as db:
            index_paths(db, [old_doc, new_doc])
            engine = HybridSearchEngine(db)
            results = engine.search("Kubernetes ingress timeout", now=now)

            self.assertEqual(len(results), 2)
            self.assertEqual(Path(results[0].path).resolve(), new_doc.resolve())
            self.assertGreater(results[0].recency_score, results[1].recency_score)
            self.assertGreater(results[0].score, results[1].score)

    # 8. Kind & tag filtering
    def test_kind_and_tag_filtering(self) -> None:
        md_file = self._write_doc("deploy.md", "Deployment checklist for auth microservice.")
        py_file = self._write_doc("deploy.py", "# Deployment script for auth microservice\ndef deploy(): pass\n")

        with MemoryDB(self.db_path) as db:
            index_paths(db, [md_file], tags=["ops", "docs"])
            index_paths(db, [py_file], tags=["ops", "backend"])
            engine = HybridSearchEngine(db)

            code_only = engine.search("Deployment auth microservice", kind="code")
            self.assertEqual(len(code_only), 1)
            self.assertEqual(Path(code_only[0].path).resolve(), py_file.resolve())

            docs_tag = engine.search("Deployment auth microservice", tags=["docs"])
            self.assertEqual(len(docs_tag), 1)
            self.assertEqual(Path(docs_tag[0].path).resolve(), md_file.resolve())

    # 9. Snippet highlighting
    def test_snippet_highlighting_and_windowing(self) -> None:
        long_text = (
            ("Introductory filler text. " * 20)
            + "The Apple Vision framework runs accurate optical character recognition locally on macOS. "
            + ("Trailing filler text. " * 20)
        )
        snippet = build_snippet(long_text, ["vision", "optical", "macos"], max_length=160)
        self.assertIn("**Vision**", snippet)
        self.assertIn("**optical**", snippet)
        self.assertIn("**macOS**", snippet)
        self.assertTrue(snippet.startswith("…") or snippet.endswith("…"))

    # 10. Query sanitization
    def test_special_character_query_sanitization(self) -> None:
        self._write_doc("config.yaml", "proxy_host: 127.0.0.1\nproxy_port: 8080\n")
        with MemoryDB(self.db_path) as db:
            index_paths(db, [self.docs_dir])
            engine = HybridSearchEngine(db)
            # Characters that normally cause FTS5 syntax errors if unsanitized
            results = engine.search('proxy_host: "127.0.0.1" (8080) -nonexistent*')
            self.assertEqual(len(results), 1)

    # 11. Offline RAG fallback when Ollama is unreachable
    def test_offline_rag_fallback_when_ollama_unreachable(self) -> None:
        self._write_doc(
            "redis.md",
            "Our local Redis cache listens on port 6379 with an LRU eviction policy of 512MB.",
        )
        with MemoryDB(self.db_path) as db:
            index_paths(db, [self.docs_dir])
            engine = HybridSearchEngine(db)
            # Port 1 is unreachable -> should fall back gracefully without raising
            assistant = RAGAssistant(engine, ollama_url="http://127.0.0.1:1", timeout=0.5)
            response = assistant.ask("What port and eviction policy does Redis use?")

            self.assertEqual(response.mode, "extractive")
            self.assertIsNotNone(response.ollama_error)
            self.assertIn("6379", response.answer)
            self.assertIn("[1]", response.answer)
            self.assertEqual(len(response.citations), 1)

    # 12. Live Ollama RAG integration via local mock HTTP server
    def test_ollama_rag_with_mock_http_server(self) -> None:
        self._write_doc(
            "wal.md",
            "SQLite WAL mode lets readers continue reading concurrently while a writer appends frames.",
        )
        _MockOllamaHandler.received_payloads.clear()
        server = http.server.HTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with MemoryDB(self.db_path) as db:
                index_paths(db, [self.docs_dir])
                engine = HybridSearchEngine(db)
                assistant = RAGAssistant(
                    engine,
                    ollama_url=f"http://127.0.0.1:{port}",
                    default_model="qwen2.5:7b",
                    timeout=5.0,
                )
                response = assistant.ask("How does SQLite WAL mode handle concurrency?")
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(response.mode, "ollama")
        self.assertEqual(response.model, "qwen2.5:7b")
        self.assertIsNone(response.ollama_error)
        self.assertIn("concurrent readers", response.answer)
        self.assertEqual(len(response.citations), 1)
        self.assertEqual(len(_MockOllamaHandler.received_payloads), 1)
        self.assertEqual(_MockOllamaHandler.received_payloads[0]["model"], "qwen2.5:7b")

    # 13. Folder watcher lifecycle
    def test_folder_watcher_detects_create_modify_delete(self) -> None:
        watch_dir = self.root / "inbox"
        watch_dir.mkdir()
        first_note = watch_dir / "daily.md"
        first_note.write_text("Morning standup: ship ScreenMind release.", encoding="utf-8")

        with MemoryDB(self.db_path) as db:
            watcher = FolderWatcher(db, tags=["watched"], prune_deleted=True)

            ev1 = watcher.poll_once([watch_dir])
            self.assertEqual(len(ev1), 1)
            self.assertEqual(ev1[0].event_type, "created")
            self.assertEqual(ev1[0].status, "indexed")

            # No changes -> no events
            self.assertEqual(watcher.poll_once([watch_dir]), [])

            # Modify file (bump mtime/size explicitly)
            first_note.write_text("Morning standup: ship ScreenMind v1.0 release today!", encoding="utf-8")
            ev2 = watcher.poll_once([watch_dir])
            self.assertEqual(len(ev2), 1)
            self.assertEqual(ev2[0].event_type, "modified")
            self.assertEqual(ev2[0].status, "updated")

            # Delete file -> pruned from DB
            first_note.unlink()
            ev3 = watcher.poll_once([watch_dir])
            self.assertEqual(len(ev3), 1)
            self.assertEqual(ev3[0].event_type, "deleted")
            self.assertEqual(ev3[0].status, "deleted")
            self.assertEqual(db.get_stats().document_count, 0)

    # 14. Document deletion & missing file pruning
    def test_delete_document_and_prune_missing(self) -> None:
        a = self._write_doc("a.txt", "Alpha memory item.")
        b = self._write_doc("b.txt", "Beta memory item.")

        with MemoryDB(self.db_path) as db:
            index_paths(db, [a, b])
            self.assertEqual(db.get_stats().document_count, 2)

            b.unlink()
            pruned = db.prune_missing()
            self.assertEqual(len(pruned), 1)
            self.assertEqual(db.get_stats().document_count, 1)

            engine = HybridSearchEngine(db)
            self.assertEqual(engine.search("Beta"), [])
            self.assertEqual(len(engine.search("Alpha")), 1)

    # 15. CLI end-to-end JSON output & stats
    def test_cli_json_commands_and_stats(self) -> None:
        self._write_doc("meeting.md", "Action item: migrate auth service to passkeys by Friday.")
        self._write_doc("auth.swift", "struct PasskeyAuthenticator { let timeoutSeconds = 30 }")

        def run_cli(argv: List[str]) -> tuple[int, str, str]:
            out = io.StringIO()
            err = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(argv)
            return code, out.getvalue(), err.getvalue()

        # Test --db before subcommand
        code, stdout, _ = run_cli(
            ["--db", str(self.db_path), "index", str(self.docs_dir), "--tag", "work", "--json"]
        )
        self.assertEqual(code, 0)
        idx_data = json.loads(stdout)
        self.assertEqual(idx_data["indexed"], 2)
        self.assertEqual(idx_data["failed"], 0)

        # Test --db after subcommand for search --json
        code, stdout, _ = run_cli(
            ["search", "passkeys", "--db", str(self.db_path), "--kind", "markdown", "--json"]
        )
        self.assertEqual(code, 0)
        search_data = json.loads(stdout)
        self.assertEqual(search_data["count"], 1)
        self.assertIn("**passkeys**", search_data["results"][0]["snippet"])

        # Test ask --offline --json
        code, stdout, _ = run_cli(
            ["ask", "When should we migrate auth to passkeys?", "--db", str(self.db_path), "--offline", "--json"]
        )
        self.assertEqual(code, 0)
        ask_data = json.loads(stdout)
        self.assertEqual(ask_data["mode"], "extractive")
        self.assertIn("Friday", ask_data["answer"])
        self.assertGreaterEqual(len(ask_data["citations"]), 1)

        # Test stats --json
        code, stdout, _ = run_cli(["stats", "--db", str(self.db_path), "--json"])
        self.assertEqual(code, 0)
        stats_data = json.loads(stdout)
        self.assertEqual(stats_data["document_count"], 2)
        self.assertGreaterEqual(stats_data["chunk_count"], 2)
        self.assertEqual(stats_data["by_kind"], {"code": 1, "markdown": 1})
        self.assertGreater(stats_data["db_size_bytes"], 0)

        # Test missing path returns non-zero exit code
        code, _, stderr = run_cli(["index", str(self.root / "missing_dir"), "--db", str(self.db_path)])
        self.assertEqual(code, 1)
        self.assertIn("does not exist", stderr)


if __name__ == "__main__":
    unittest.main()
