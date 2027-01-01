from fastapi.testclient import TestClient

from graph_rag.main import VERSION, app


def test_health():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": VERSION}
