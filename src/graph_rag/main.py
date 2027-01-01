from importlib.metadata import version

from fastapi import FastAPI

VERSION = version("graph-rag")

app = FastAPI(title="graph-rag", version=VERSION)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": VERSION}
