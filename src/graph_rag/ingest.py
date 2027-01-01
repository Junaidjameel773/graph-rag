"""Turn a document into chunks with embeddings and a graph, and store them."""

import re

from graph_rag.extract import extract, normalize
from graph_rag.llm import LLM, FakeLLM
from graph_rag.store import Chunk, Store

# Where a chunk may end, best first: paragraph, sentence, word.
BREAKS = [re.compile(pattern) for pattern in (r"\n\s*\n", r"(?<=[.!?])\s", r"\s")]
EMBED_BATCH = 32


def chunk_text(text: str, size: int = 1500, overlap: int = 200) -> list[str]:
    """Split text into chunks of at most `size` characters.

    Neighbouring chunks share up to `overlap` characters, starting at a whole word if possible.
    """
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must be at least 0 and less than half of size")
    text = text.strip()
    chunks = []
    start = 0
    while len(text) - start > size:
        end = _break_before(text, start + size // 2, start + size)
        chunks.append(text[start:end].strip())
        start = end - overlap
        if not text[start - 1].isspace() and (word := BREAKS[-1].search(text, start, end)):
            start = word.end()
    if text:
        chunks.append(text[start:].strip())
    return chunks


def _break_before(text: str, low: int, high: int) -> int:
    for pattern in BREAKS:
        if matches := list(pattern.finditer(text, low, high)):
            return matches[-1].start()
    return high


def ingest(filename: str, text: str, store: Store, llm: LLM | FakeLLM) -> dict:
    """Store a document, replacing one with the same name, and return its counts.

    Nothing is stored until every model call is done, so an `LLMError` leaves the store as it was.
    """
    texts = chunk_text(text)
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        vectors += llm.embed(texts[i : i + EMBED_BATCH])
    graphs = [extract(chunk, llm) for chunk in texts]
    document_id = store.add_document(
        filename, [Chunk(*parts) for parts in zip(texts, vectors, graphs, strict=True)]
    )
    return {
        "id": document_id,
        "filename": filename,
        "chunks": len(texts),
        "entities": len({normalize(entity.name) for graph in graphs for entity in graph.entities}),
        "relations": sum(len(graph.relations) for graph in graphs),
        "failed_chunks": sum(graph.failed for graph in graphs),
    }
