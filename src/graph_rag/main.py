from functools import lru_cache
from importlib.metadata import version
from pathlib import PurePath
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from graph_rag.ingest import ingest
from graph_rag.llm import LLM, LLMError
from graph_rag.settings import Settings
from graph_rag.store import Store

VERSION = version("graph-rag")
MAX_UPLOAD_BYTES = 1024 * 1024  # every ~1500 characters cost one LLM call

app = FastAPI(title="graph-rag", version=VERSION)


@lru_cache
def get_store() -> Store:
    return Store(Settings.from_env().db_path)


@lru_cache
def get_llm() -> LLM:
    return LLM(Settings.from_env())


StoreDep = Annotated[Store, Depends(get_store)]
LLMDep = Annotated[LLM, Depends(get_llm)]


class DocumentInfo(BaseModel):
    id: int
    filename: str
    chunks: int
    entities: int
    relations: int


class UploadReport(DocumentInfo):
    failed_chunks: int  # stored without a graph because the model gave no valid reply


@app.exception_handler(LLMError)
def llm_error(request: Request, error: LLMError) -> JSONResponse:
    return JSONResponse({"detail": f"LLM server error: {error}"}, status_code=502)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": VERSION}


@app.post("/documents", status_code=201)
def upload_document(file: UploadFile, store: StoreDep, llm: LLMDep) -> UploadReport:
    """Chunk, embed and extract a `.md` or `.txt` file. Replaces a document of the same name."""
    filename = PurePath(file.filename or "").name
    if PurePath(filename).suffix.lower() not in {".md", ".txt"}:
        raise HTTPException(415, "Unsupported file type. Use .md or .txt")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // 1024} KB")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "File is not valid UTF-8") from None
    if not text.strip():
        raise HTTPException(422, "File is empty")
    return UploadReport(**ingest(filename, text, store, llm))


@app.get("/documents")
def list_documents(store: StoreDep) -> list[DocumentInfo]:
    return [DocumentInfo(**document) for document in store.list_documents()]


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, store: StoreDep) -> None:
    if not store.delete_document(document_id):
        raise HTTPException(404, "Document not found")
