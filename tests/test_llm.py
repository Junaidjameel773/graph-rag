import json

import httpx2
import pytest

from graph_rag.llm import LLM, FakeLLM, LLMError
from graph_rag.settings import Settings

MESSAGES = [{"role": "user", "content": "hi"}]


def client(handler, **settings):
    return LLM(Settings(**settings), transport=httpx2.MockTransport(handler))


def test_settings_defaults_blanks_and_overrides():
    assert Settings.from_env({}) == Settings()
    env = {"GRAPHRAG_LLM_MODEL": "other", "GRAPHRAG_MODE": " ", "GRAPHRAG_LLM_API_KEY": "secret"}
    settings = Settings.from_env(env)
    assert settings == Settings(llm_model="other", llm_api_key="secret")
    assert "secret" not in repr(settings)


def test_chat_sends_model_messages_and_schema():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    llm = client(handler, llm_base_url="http://llm/v1/", llm_model="m")
    assert llm.chat(MESSAGES) == "hello"
    assert llm.chat(MESSAGES, schema={"type": "object"}) == "hello"

    plain, constrained = (json.loads(request.content) for request in seen)
    assert str(seen[0].url) == "http://llm/v1/chat/completions"
    assert (plain["model"], plain["messages"]) == ("m", MESSAGES)
    assert "response_format" not in plain
    assert constrained["response_format"]["json_schema"]["schema"] == {"type": "object"}


def test_embed_restores_input_order():
    def handler(request):
        assert request.url.path == "/v1/embeddings"
        assert json.loads(request.content)["input"] == ["a", "b"]
        data = [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]
        return httpx2.Response(200, json={"data": data})

    assert client(handler).embed(["a", "b"]) == [[1.0], [2.0]]


def test_embed_nothing_makes_no_request():
    def handler(request):
        raise AssertionError("unexpected request")

    assert client(handler).embed([]) == []


@pytest.mark.parametrize("key", ["", "secret"])
def test_api_key_is_sent_only_when_set_and_never_in_errors(key):
    def handler(request):
        assert request.headers.get("Authorization") == (f"Bearer {key}" if key else None)
        return httpx2.Response(401, text=f"bad key: {key}")

    with pytest.raises(LLMError) as error:
        client(handler, llm_api_key=key).chat(MESSAGES)
    assert "http://localhost:11434/v1/chat/completions: HTTP 401" in str(error.value)
    assert "secret" not in str(error.value)


@pytest.mark.parametrize(
    ("failure", "cause"),
    [(httpx2.ReadTimeout("slow"), "timed out"), (httpx2.ConnectError("refused"), "refused")],
)
def test_transport_failures_name_url_and_cause(failure, cause):
    def handler(request):
        raise failure

    with pytest.raises(LLMError, match=f"/v1/embeddings: .*{cause}"):
        client(handler).embed(["a"])


@pytest.mark.parametrize(
    "response",
    [{"text": "<html>"}, {"json": {}}, {"json": []}, {"json": {"choices": [], "data": []}}],
)
def test_unusable_success_responses(response):
    llm = client(lambda request: httpx2.Response(200, **response))
    with pytest.raises(LLMError):
        llm.chat(MESSAGES)
    with pytest.raises(LLMError):
        llm.embed(["a"])


def test_fake_llm_scripts_replies_and_embeds_similar_texts_closely():
    llm = FakeLLM(["one", LLMError("down")])
    assert llm.chat(MESSAGES) == "one"
    with pytest.raises(LLMError):
        llm.chat(MESSAGES)
    assert llm.calls == [MESSAGES, MESSAGES]

    query, near, far = llm.embed(["red apple pie", "apple pie recipe", "quantum field theory"])

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert dot(query, near) > dot(query, far)
    assert dot(query, query) == pytest.approx(1)
