"""SQLite store for documents, chunks, embeddings and the graph, all in one file."""

import sqlite3
from array import array
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from graph_rag.extract import Graph, normalize

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,  -- float32 values in native byte order
    UNIQUE (document_id, position)
);
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,  -- normalized name
    name TEXT NOT NULL,
    type TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mentions (
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    PRIMARY KEY (entity_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS mentions_chunk ON mentions(chunk_id);
CREATE TABLE IF NOT EXISTS relations (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL REFERENCES entities(id),
    relation TEXT NOT NULL,
    target_id INTEGER NOT NULL REFERENCES entities(id),
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS relations_source ON relations(source_id);
CREATE INDEX IF NOT EXISTS relations_target ON relations(target_id);
CREATE INDEX IF NOT EXISTS relations_chunk ON relations(chunk_id);
"""


@dataclass(frozen=True)
class Chunk:
    text: str
    embedding: list[float]
    graph: Graph


class Store:
    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path)) as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Commit on success, roll back on any error.

        Each call opens its own connection, so a store can be shared between threads.
        """
        with closing(sqlite3.connect(self._path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db

    def add_document(self, filename: str, chunks: list[Chunk]) -> int:
        """Store a document with its chunks and graph, all or nothing. Returns its id.

        A document with the same filename is replaced and gets a new id.
        """
        with self._transaction() as db:
            db.execute("BEGIN IMMEDIATE")  # lock first, so the old id cannot change under us
            old = db.execute("SELECT id FROM documents WHERE filename = ?", (filename,)).fetchone()
            if old:
                _delete_document(db, old["id"])
            document_id = db.execute(
                "INSERT INTO documents (filename) VALUES (?)", (filename,)
            ).lastrowid
            for position, chunk in enumerate(chunks):
                chunk_id = db.execute(
                    "INSERT INTO chunks (document_id, position, text, embedding)"
                    " VALUES (?, ?, ?, ?)",
                    (document_id, position, chunk.text, array("f", chunk.embedding).tobytes()),
                ).lastrowid
                _add_graph(db, chunk_id, chunk.graph)
        return document_id

    def list_documents(self) -> list[dict]:
        """Every document with its chunk, distinct entity and relation counts."""
        with self._transaction() as db:
            rows = db.execute("""
                SELECT d.id, d.filename,
                    (SELECT count(*) FROM chunks WHERE document_id = d.id) AS chunks,
                    (SELECT count(DISTINCT m.entity_id) FROM mentions m
                        JOIN chunks c ON c.id = m.chunk_id WHERE c.document_id = d.id) AS entities,
                    (SELECT count(*) FROM relations r
                        JOIN chunks c ON c.id = r.chunk_id WHERE c.document_id = d.id) AS relations
                FROM documents d ORDER BY d.id
            """)
            return [dict(row) for row in rows]

    def delete_document(self, document_id: int) -> bool:
        """Delete a document and what only it supported. False if there is no such document."""
        with self._transaction() as db:
            return _delete_document(db, document_id)


def _add_graph(db: sqlite3.Connection, chunk_id: int, graph: Graph) -> None:
    ids = {}
    for entity in graph.entities:
        key = normalize(entity.name)
        # The first spelling and type seen for an entity are kept.
        db.execute(
            "INSERT INTO entities (key, name, type) VALUES (?, ?, ?) ON CONFLICT (key) DO NOTHING",
            (key, entity.name, entity.type),
        )
        ids[key] = db.execute("SELECT id FROM entities WHERE key = ?", (key,)).fetchone()["id"]
    db.executemany(
        "INSERT INTO mentions (entity_id, chunk_id) VALUES (?, ?)",
        [(entity_id, chunk_id) for entity_id in ids.values()],
    )
    db.executemany(
        "INSERT INTO relations (source_id, relation, target_id, chunk_id) VALUES (?, ?, ?, ?)",
        [
            (ids[normalize(r.source)], r.relation, ids[normalize(r.target)], chunk_id)
            for r in graph.relations
        ],
    )


def _delete_document(db: sqlite3.Connection, document_id: int) -> bool:
    # Chunks, mentions and relations go with the document through ON DELETE CASCADE.
    deleted = db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount > 0
    db.execute("DELETE FROM entities WHERE id NOT IN (SELECT entity_id FROM mentions)")
    return deleted
