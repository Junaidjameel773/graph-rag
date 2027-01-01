"""Client for OpenAI-compatible servers (Ollama, vLLM, llama.cpp), plus a fake for tests."""

import math
import re
import zlib
from collections.abc import Iterable

import httpx2

from graph_rag.settings import Settings


class LLMError(Exception):
    """The LLM server could not be reached or gave an unusable response."""


class LLM:
    def __init__(
        self,
        settings: Settings,
        timeout: float = 120,
        transport: httpx2.BaseTransport | None = None,
    ):
        self._settings = settings
        key = settings.llm_api_key
        self._http = httpx2.Client(
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=timeout,
            transport=transport,
        )

    def chat(self, messages: list[dict[str, str]], schema: dict | None = None) -> str:
        """Return the reply text. With `schema`, ask the server for JSON that matches it."""
        body = {"model": self._settings.llm_model, "messages": messages, "temperature": 0}
        if schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            }
        url, data = self._post("/chat/completions", body)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"{url}: response has no chat message") from None
        return content or ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        if not texts:
            return []
        url, data = self._post(
            "/embeddings", {"model": self._settings.embedding_model, "input": texts}
        )
        try:
            items = sorted(data["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in items]
        except (KeyError, TypeError):
            raise LLMError(f"{url}: response has no embeddings") from None
        if len(vectors) != len(texts):
            raise LLMError(f"{url}: expected {len(texts)} embeddings, got {len(vectors)}")
        return vectors

    def _post(self, path: str, body: dict) -> tuple[str, dict]:
        url = self._settings.llm_base_url.rstrip("/") + path
        try:
            response = self._http.post(url, json=body)
        except httpx2.TimeoutException as error:
            raise LLMError(f"{url}: timed out ({type(error).__name__})") from error
        except (httpx2.HTTPError, httpx2.InvalidURL) as error:
            raise LLMError(f"{url}: {str(error) or type(error).__name__}") from error
        if not response.is_success:
            detail = response.text
            if self._settings.llm_api_key:  # some servers echo the rejected key
                detail = detail.replace(self._settings.llm_api_key, "***")
            raise LLMError(f"{url}: HTTP {response.status_code}: {detail[:300]}")
        try:
            return url, response.json()
        except ValueError:
            raise LLMError(f"{url}: response is not JSON") from None


class FakeLLM:
    """Offline stand-in for `LLM`: scripted chat replies and hashed bag-of-words embeddings."""

    def __init__(self, replies: Iterable[str | Exception] = (), dimensions: int = 256):
        self.replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []
        self.dimensions = dimensions

    def chat(self, messages: list[dict[str, str]], schema: dict | None = None) -> str:
        self.calls.append(messages)
        if not self.replies:
            raise AssertionError("FakeLLM has no scripted reply left")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dimensions] += 1
        norm = math.hypot(*vector) or 1
        return [value / norm for value in vector]
