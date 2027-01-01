import sqlite3
from array import array
from contextlib import closing

import pytest

from graph_rag.extract import Entity, Graph, Relation
from graph_rag.settings import Settings
from graph_rag.store import Chunk, Store


def chunk(text, entities=(), relations=()):
    return Chunk(
        text=text,
        embedding=[0.5, 1.0],
        graph=Graph(
            entities=[Entity(name=name, type="thing") for name in entities],
            relations=[Relation(source=s, relation=r, target=t) for s, r, t in relations],
        ),
    )


ADA = chunk("Ada runs ACME.", ["Ada", "ACME"], [("Ada", "runs", "ACME")])
BOB = chunk("Bob joined acme.", ["Bob", "acme"], [("Bob", "joined", "acme")])


@pytest.fixture
def path(tmp_path):
    return tmp_path / "graph.db"


@pytest.fixture
def store(path):
    return Store(path)


def query(path, sql):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


def counts(path):
    tables = ("documents", "chunks", "entities", "mentions", "relations")
    return tuple(query(path, f"SELECT count(*) FROM {table}")[0][0] for table in tables)


def test_shared_entity_is_one_row_with_two_mentions(store, path):
    store.add_document("a.md", [ADA])
    store.add_document("b.md", [BOB])
    rows = query(
        path,
        "SELECT e.name, count(*) FROM entities e JOIN mentions m ON m.entity_id = e.id"
        " WHERE e.key = 'acme' GROUP BY e.id",
    )
    assert rows == [("ACME", 2)]


def test_relations_point_at_their_source_chunk(store, path):
    store.add_document("a.md", [chunk("intro"), ADA])
    rows = query(
        path,
        "SELECT s.name, r.relation, t.name, c.text FROM relations r"
        " JOIN entities s ON s.id = r.source_id JOIN entities t ON t.id = r.target_id"
        " JOIN chunks c ON c.id = r.chunk_id",
    )
    assert rows == [("Ada", "runs", "ACME", "Ada runs ACME.")]


def test_delete_removes_only_what_the_document_supported(store, path):
    first = store.add_document("a.md", [ADA])
    second = store.add_document("b.md", [BOB])
    assert store.delete_document(first)
    assert counts(path) == (1, 1, 2, 2, 1)
    assert query(path, "SELECT key FROM entities ORDER BY key") == [("acme",), ("bob",)]
    assert store.delete_document(second)
    assert counts(path) == (0, 0, 0, 0, 0)
    assert not store.delete_document(second)


def test_failed_add_leaves_nothing_behind(store, path):
    broken = chunk("Ada knows Eve.", ["Ada"], [("Ada", "knows", "Eve")])
    with pytest.raises(KeyError):
        store.add_document("a.md", [ADA, broken])
    assert counts(path) == (0, 0, 0, 0, 0)


def test_data_survives_reopening(store, path):
    document_id = store.add_document("a.md", [ADA, chunk("more", ["Ada"])])
    assert Store(path).list_documents() == [
        {"id": document_id, "filename": "a.md", "chunks": 2, "entities": 2, "relations": 1}
    ]
    blob = query(path, "SELECT embedding FROM chunks")[0][0]
    assert array("f", blob).tolist() == [0.5, 1.0]


def test_db_path_setting_creates_the_parent_folder(tmp_path):
    path = tmp_path / "new" / "folder" / "graph.db"
    store = Store(Settings.from_env({"GRAPHRAG_DB_PATH": str(path)}).db_path)
    assert path.exists()
    assert store.list_documents() == []
