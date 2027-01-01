import json

import pytest
from fastapi.testclient import TestClient

from graph_rag import main
from graph_rag.ingest import chunk_text
from graph_rag.llm import FakeLLM, LLMError
from graph_rag.store import Store

GRAPH = json.dumps(
    {
        "entities": [{"name": "Ada", "type": "person"}, {"name": "ACME", "type": "org"}],
        "relations": [{"source": "Ada", "relation": "runs", "target": "ACME"}],
    }
)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "graph.db")


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(store, llm):
    main.app.dependency_overrides = {main.get_store: lambda: store, main.get_llm: lambda: llm}
    yield TestClient(main.app)
    main.app.dependency_overrides = {}


def upload(client, name="a.md", data=b"Ada runs ACME."):
    return client.post("/documents", files={"file": (name, data)})


def test_short_and_blank_text():
    assert chunk_text("  one\n\ntwo \n") == ["one\n\ntwo"]
    assert chunk_text(" \n ") == []


def test_chunks_end_at_paragraphs_when_possible():
    first, second = "a" * 60, "b" * 60
    assert chunk_text(f"{first}\n\n{second}", size=100, overlap=0) == [first, second]


def test_long_paragraph_is_split_at_words_with_overlap():
    words = [f"word{i}" for i in range(200)]
    chunks = chunk_text(" ".join(words), size=100, overlap=20)
    assert all(len(chunk) <= 100 for chunk in chunks)
    seen = []
    for chunk in chunks:
        part = chunk.split()
        shared = len(seen) - words.index(part[0])
        assert shared > 0 or not seen  # every chunk repeats the end of the one before it
        seen += part[shared:]
    assert seen == words


def test_text_without_any_break_is_cut_at_the_size():
    text = "".join(chr(0x4E00 + i) for i in range(250))
    chunks = chunk_text(text, size=100, overlap=10)
    assert [len(chunk) for chunk in chunks] == [100, 100, 70]
    assert chunks[0] + chunks[1][10:] + chunks[2][10:] == text


def test_overlap_must_leave_room_for_progress():
    with pytest.raises(ValueError):
        chunk_text("text", size=100, overlap=50)


def test_upload_list_and_delete(client, llm):
    llm.replies = [GRAPH]
    response = upload(client)
    assert response.status_code == 201
    counts = {"id": 1, "filename": "a.md", "chunks": 1, "entities": 2, "relations": 1}
    assert response.json() == {**counts, "failed_chunks": 0}
    assert client.get("/documents").json() == [counts]

    assert client.delete("/documents/1").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete("/documents/1").status_code == 404


def test_failed_extraction_still_stores_the_chunk(client, llm):
    llm.replies = ["bad", "bad"]
    body = upload(client).json()
    assert (body["chunks"], body["entities"], body["failed_chunks"]) == (1, 0, 1)
    assert client.get("/documents").json()[0]["chunks"] == 1


def test_same_name_replaces_the_old_version(client, llm):
    llm.replies = [GRAPH, '{"entities": [], "relations": []}']
    old = upload(client).json()["id"]
    new = upload(client, data=b"Nothing about anyone.").json()["id"]
    assert new != old
    documents = client.get("/documents").json()
    assert [(d["id"], d["entities"]) for d in documents] == [(new, 0)]


@pytest.mark.parametrize(
    ("name", "data", "status"),
    [
        ("a.pdf", b"text", 415),
        ("noextension", b"text", 415),
        ("a.md", b"", 422),
        ("a.txt", b" \n ", 422),
        ("a.txt", b"\xff\xfe\x00", 400),
        ("a.txt", b"x" * (main.MAX_UPLOAD_BYTES + 1), 413),
    ],
)
def test_bad_uploads_are_rejected(client, name, data, status):
    response = upload(client, name, data)
    assert response.status_code == status
    assert isinstance(response.json()["detail"], str)
    assert client.get("/documents").json() == []


def test_unreachable_llm_is_a_502_and_keeps_the_old_version(client, llm):
    llm.replies = [GRAPH, LLMError("http://llm/v1: refused")]
    first = upload(client).json()
    response = upload(client, data=b"New text.")
    assert response.status_code == 502
    assert "refused" in response.json()["detail"]
    assert [d["id"] for d in client.get("/documents").json()] == [first["id"]]
