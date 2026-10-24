"""A deliberately small vector store: SQLite for durability, numpy for
cosine search. Fine for thousands of chunks. Swap this file for a Qdrant /
pgvector client and nothing else in the app changes.

Every chunk has an owner: "" for the shared notes in data/notes, or the
session id that uploaded it. A search sees the shared notes plus the
searching session's own uploads, never another session's, and only those are
scored: the vectors are cached per owner, so a search costs the same however
many other sessions have uploaded notes."""

import sqlite3
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHARED = ""
# Owners whose vectors stay cached, besides the shared notes. Private notes are
# capped across every session (Settings.private_chunk_limit), so this bounds the
# number of cache entries rather than their total size.
MAX_CACHED_OWNERS = 64
# Bumped when the table layout changes. The store only holds derived data
# (re-ingestable from data/notes), so an older layout is dropped rather than
# migrated, and startup re-ingests the now-empty store.
SCHEMA_VERSION = 5


@dataclass
class StoredChunk:
    doc_id: str
    chunk_index: int
    text: str
    score: float = 0.0


class VectorStore:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        if self._conn.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            with self._conn:
                self._conn.execute("DROP TABLE IF EXISTS chunks")
                self._conn.execute("DROP TABLE IF EXISTS docs")
                self._conn.execute("DROP TABLE IF EXISTS chunks_fts")
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                   owner TEXT NOT NULL,
                   doc_id TEXT NOT NULL,
                   chunk_index INTEGER NOT NULL,
                   text TEXT NOT NULL,
                   embedding BLOB NOT NULL,
                   created_at REAL NOT NULL,
                   -- The embedding model and size that made `embedding`, so a
                   -- re-ingest can skip a note whose chunks are already current.
                   embedded_with TEXT NOT NULL,
                   PRIMARY KEY (owner, doc_id, chunk_index)
               )"""
        )
        # Each note's whole text, as chunked, for read_note. The chunks can't
        # rebuild it: each opens with its headings and repeats the previous
        # chunk's last words. A row only lives as long as its doc's chunks.
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS docs (
                   owner TEXT NOT NULL,
                   doc_id TEXT NOT NULL,
                   text TEXT NOT NULL,
                   PRIMARY KEY (owner, doc_id)
               )"""
        )
        self.keyword_search_enabled = self._create_keyword_index()
        self._conn.commit()
        self._cache: OrderedDict[str, tuple[np.ndarray, list[StoredChunk]]] = OrderedDict()

    def _create_keyword_index(self) -> bool:
        """A full-text index of the chunks, kept in step with them by triggers,
        for keyword_search. False if this SQLite was built without FTS5: then
        search works as before, by meaning only."""
        try:
            self._conn.executescript(
                """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
                       USING fts5(text, content='chunks', content_rowid='rowid');
                   CREATE TRIGGER IF NOT EXISTS chunks_fts_insert AFTER INSERT ON chunks BEGIN
                       INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
                   END;
                   CREATE TRIGGER IF NOT EXISTS chunks_fts_delete AFTER DELETE ON chunks BEGIN
                       INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
                   END;"""
            )
        except sqlite3.OperationalError:  # "no such module: fts5"
            return False
        return True

    def upsert_doc(
        self,
        doc_id: str,
        texts: list[str],
        embeddings: list[list[float]],
        owner: str | None = None,
        embedded_with: str = "",
        source: str | None = None,
    ) -> None:
        """Store a doc's chunks, replacing any it had. `source` is the whole
        note they were cut from, for note_text; without it the doc has none."""
        assert len(texts) == len(embeddings)
        owner = owner or SHARED
        now = time.time()
        with self._conn:
            self._conn.execute("DELETE FROM chunks WHERE owner = ? AND doc_id = ?", (owner, doc_id))
            self._conn.execute("DELETE FROM docs WHERE owner = ? AND doc_id = ?", (owner, doc_id))
            if source is not None:
                self._conn.execute("INSERT INTO docs VALUES (?, ?, ?)", (owner, doc_id, source))
            self._conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (owner, doc_id, i, text, np.asarray(vec, dtype=np.float32).tobytes(), now, embedded_with)
                    for i, (text, vec) in enumerate(zip(texts, embeddings))
                ],
            )
        self._forget(owner)

    def is_current(
        self, doc_id: str, texts: list[str], embedded_with: str, owner: str | None = None, source: str | None = None
    ) -> bool:
        """Whether `owner`'s doc is stored as exactly `texts`, embedded with
        `embedded_with`, and with `source` as its text: then storing it again
        would change nothing."""
        rows = self._conn.execute(
            "SELECT text, embedded_with FROM chunks WHERE owner = ? AND doc_id = ? ORDER BY chunk_index",
            (owner or SHARED, doc_id),
        ).fetchall()
        current = [t for t, _ in rows] == texts and all(e == embedded_with for _, e in rows)
        return current and self._text(owner or SHARED, doc_id) == source

    def note_text(self, doc_id: str, owner: str | None = None) -> str | None:
        """The whole text of a doc `owner` can see: its own private note of
        that id, else the shared one. None if there's neither, or the doc was
        stored without its text."""
        if owner:
            text = self._text(owner, doc_id)
            if text is not None:
                return text
        return self._text(SHARED, doc_id)

    def _text(self, owner: str, doc_id: str) -> str | None:
        row = self._conn.execute("SELECT text FROM docs WHERE owner = ? AND doc_id = ?", (owner, doc_id)).fetchone()
        return row[0] if row else None

    def delete_doc(self, doc_id: str, owner: str | None = None) -> bool:
        """Delete one doc of `owner` (the shared notes when None). Returns
        whether anything was deleted."""
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM chunks WHERE owner = ? AND doc_id = ?", (owner or SHARED, doc_id)
            )
            self._conn.execute("DELETE FROM docs WHERE owner = ? AND doc_id = ?", (owner or SHARED, doc_id))
        self._forget(owner or SHARED)
        return cur.rowcount > 0

    def delete_owner(self, owner: str) -> int:
        """Delete every upload of one session. Returns how many chunks went."""
        if not owner:
            raise ValueError("refusing to delete the shared notes")
        with self._conn:
            cur = self._conn.execute("DELETE FROM chunks WHERE owner = ?", (owner,))
            self._conn.execute("DELETE FROM docs WHERE owner = ?", (owner,))
        self._forget(owner)
        return cur.rowcount

    def purge_uploads(self, older_than_s: float) -> int:
        """Delete uploads (never shared notes) stored more than
        `older_than_s` seconds ago. Returns how many chunks went."""
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM chunks WHERE owner != ? AND created_at < ?",
                (SHARED, time.time() - older_than_s),
            )
            self._drop_texts_without_chunks()
        if cur.rowcount:  # runs before every search, so keep the cache when nothing expired
            self._forget_private()
        return cur.rowcount

    def first_line(self, doc_id: str, owner: str | None = None) -> str | None:
        """The first line of a doc's first chunk (a note's "# Title"), or
        None if `owner` has no such doc."""
        row = self._conn.execute(
            "SELECT text FROM chunks WHERE owner = ? AND doc_id = ? AND chunk_index = 0",
            (owner or SHARED, doc_id),
        ).fetchone()
        return row[0].split("\n", 1)[0] if row else None

    def list_docs(self, owner: str | None = None) -> list[dict]:
        """The shared notes, plus `owner`'s uploads when an owner is given."""
        rows = self._conn.execute(
            """SELECT doc_id, COUNT(*), owner != ? FROM chunks
               WHERE owner = ? OR owner = ?
               GROUP BY owner, doc_id ORDER BY owner != ?, doc_id""",
            (SHARED, SHARED, owner or SHARED, SHARED),
        ).fetchall()
        return [{"doc_id": d, "chunks": n, "uploaded": bool(u)} for d, n, u in rows]

    def count(self, owner: str | None = None) -> int:
        """Chunks visible to `owner`: the shared notes, plus its uploads."""
        return self._conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE owner = ? OR owner = ?", (SHARED, owner or SHARED)
        ).fetchone()[0]

    def purge_stale_private(self, embedded_with: str) -> int:
        """Delete private notes embedded with anything but `embedded_with`.
        Their vectors can't be searched alongside current ones (a different
        size broke every visitor's search), and unlike the shared notes they
        can't be embedded again. Returns how many chunks went."""
        with self._conn:
            cur = self._conn.execute(
                "DELETE FROM chunks WHERE owner != ? AND embedded_with != ?", (SHARED, embedded_with)
            )
            self._drop_texts_without_chunks()
        if cur.rowcount:
            self._forget_private()
        return cur.rowcount

    def private_count(self) -> int:
        """Chunks of private notes, across every session."""
        return self._conn.execute("SELECT COUNT(*) FROM chunks WHERE owner != ?", (SHARED,)).fetchone()[0]

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM docs")
        self._cache.clear()

    def _drop_texts_without_chunks(self) -> None:
        """Delete the text of any doc whose chunks are gone, so an expired
        note can't be read after it can no longer be found."""
        self._conn.execute(
            """DELETE FROM docs WHERE NOT EXISTS (
                   SELECT 1 FROM chunks WHERE chunks.owner = docs.owner AND chunks.doc_id = docs.doc_id
               )"""
        )

    def _forget(self, owner: str) -> None:
        self._cache.pop(owner, None)

    def _forget_private(self) -> None:
        shared = self._cache.get(SHARED)
        self._cache.clear()
        if shared is not None:
            self._cache[SHARED] = shared

    def _matrix(self, owner: str) -> tuple[np.ndarray, list[StoredChunk]]:
        """One owner's chunks and their unit-length vectors, cached until that
        owner's notes change. The least recently searched owner is dropped
        first once more than MAX_CACHED_OWNERS are cached."""
        cached = self._cache.get(owner)
        if cached is None:
            rows = self._conn.execute(
                "SELECT doc_id, chunk_index, text, embedding FROM chunks WHERE owner = ?", (owner,)
            ).fetchall()
            chunks = [StoredChunk(d, i, t) for d, i, t, _ in rows]
            if rows:
                matrix = np.stack([np.frombuffer(e, dtype=np.float32) for *_, e in rows])
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                matrix = matrix / np.where(norms == 0, 1, norms)
            else:
                matrix = np.zeros((0, 0), dtype=np.float32)
            cached = self._cache[owner] = (matrix, chunks)
            private = [o for o in self._cache if o != SHARED]
            for stale in private[: max(0, len(private) - MAX_CACHED_OWNERS)]:
                del self._cache[stale]
        self._cache.move_to_end(owner)
        return cached

    def keyword_search(
        self, terms: list[str], query_vec: list[float], owner: str | None = None, limit: int = 2, max_matches: int = 3
    ) -> list[StoredChunk]:
        """Chunks among the shared notes and `owner`'s uploads that contain one
        of `terms` as a word, best match first. A term found in more than
        `max_matches` of those chunks is ignored: it doesn't single a passage
        out. Each chunk is scored against `query_vec`, like search's results."""
        if not self.keyword_search_enabled:
            return []
        visible = "FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH ? AND c.owner IN (?, ?)"
        owners = (SHARED, owner or SHARED)
        rare = []
        for term in dict.fromkeys(terms):  # each once, in order
            phrase = '"' + term.replace('"', '""') + '"'
            if 1 <= self._conn.execute(f"SELECT COUNT(*) {visible}", (phrase, *owners)).fetchone()[0] <= max_matches:
                rare.append(phrase)
        if not rare:
            return []
        rows = self._conn.execute(
            f"SELECT c.doc_id, c.chunk_index, c.text, c.embedding {visible} ORDER BY bm25(chunks_fts) LIMIT ?",
            (" OR ".join(rare), *owners, limit),
        ).fetchall()
        q = np.asarray(query_vec, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1)
        chunks = []
        for doc_id, chunk_index, text, blob in rows:
            vec = np.frombuffer(blob, dtype=np.float32)
            chunks.append(StoredChunk(doc_id, chunk_index, text, float(vec @ q / (np.linalg.norm(vec) or 1))))
        return chunks

    def search(self, query_vec: list[float], k: int, owner: str | None = None) -> list[StoredChunk]:
        """Top-k chunks among the shared notes and `owner`'s uploads."""
        q = np.asarray(query_vec, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1)
        scores, chunks = [], []
        for who in dict.fromkeys((SHARED, owner or SHARED)):  # the shared notes once when there's no owner
            matrix, owned = self._matrix(who)
            if owned:
                scores.append(matrix @ q)
                chunks += owned
        if not chunks:
            return []
        scores = np.concatenate(scores)
        top = np.argsort(-scores)[:k]
        return [
            StoredChunk(chunks[i].doc_id, chunks[i].chunk_index, chunks[i].text, float(scores[i]))
            for i in top
        ]
