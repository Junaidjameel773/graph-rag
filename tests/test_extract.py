import json
import sys

import pytest

from graph_rag import extract as module
from graph_rag.extract import Entity, Relation, extract, normalize
from graph_rag.llm import FakeLLM, LLMError

EMPTY = '{"entities": [], "relations": []}'


def reply(entities, relations=()):
    return json.dumps(
        {
            "entities": [{"name": name, "type": kind} for name, kind in entities],
            "relations": [
                dict(zip(("source", "relation", "target"), item, strict=True)) for item in relations
            ],
        }
    )


def test_normalize_ignores_case_and_whitespace():
    assert normalize("  Ada\n LOVELACE ") == normalize("ada lovelace")


def test_valid_reply_keeps_original_spelling():
    llm = FakeLLM(
        [reply([("Ada", "Person"), ("ACME Corp", "org")], [("ada", "runs", "acme corp")])]
    )
    result = extract("Ada runs ACME Corp.", llm)
    assert result.entities == [
        Entity(name="Ada", type="person"),
        Entity(name="ACME Corp", type="org"),
    ]
    assert result.relations == [Relation(source="Ada", relation="runs", target="ACME Corp")]
    assert (result.dropped_relations, result.failed) == (0, False)
    assert llm.calls[0][-1]["content"] == "Ada runs ACME Corp."


def test_duplicates_are_merged():
    entities = [("Ada", "person"), (" ADA ", "human"), ("ACME", "org")]
    relations = [("Ada", "works for", "ACME"), ("ada", "Works  For", "acme")]
    result = extract("text", FakeLLM([reply(entities, relations)]))
    assert [entity.name for entity in result.entities] == ["Ada", "ACME"]
    assert result.entities[0].type == "person"
    assert len(result.relations) == 1
    assert result.dropped_relations == 0


def test_unusable_relations_and_blank_entities_are_dropped():
    relations = [("Ada", "knows", "Bob"), ("Bob", "knows", "Ada"), ("Ada", " ", "Ada")]
    result = extract("text", FakeLLM([reply([("Ada", "person"), (" ", "person")], relations)]))
    assert [entity.name for entity in result.entities] == ["Ada"]
    assert result.relations == []
    assert result.dropped_relations == 3


def test_empty_lists_are_a_valid_reply():
    llm = FakeLLM([EMPTY])
    result = extract("nothing here", llm)
    assert (result.entities, result.relations, result.failed) == ([], [], False)
    assert len(llm.calls) == 1


@pytest.mark.parametrize("bad", ["", "not json", '{"entities": [{"name": "Ada"}]}', "[]"])
def test_invalid_reply_is_retried_once_then_reported(bad):
    llm = FakeLLM([bad, reply([("Ada", "person")])])
    result = extract("text", llm)
    assert not result.failed
    assert [entity.name for entity in result.entities] == ["Ada"]
    assert "Invalid reply" in llm.calls[1][-1]["content"]

    llm = FakeLLM([bad, bad])
    assert extract("text", llm).failed
    assert len(llm.calls) == 2


def test_server_errors_are_not_hidden_as_failed_chunks():
    with pytest.raises(LLMError):
        extract("text", FakeLLM([LLMError("down")]))


def test_command_line_prints_json(tmp_path, monkeypatch, capsys):
    path = tmp_path / "a.txt"
    path.write_text("Ada", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["extract", str(path)])
    monkeypatch.setattr(module, "LLM", lambda settings: FakeLLM([reply([("Ada", "person")])]))
    module.main()
    assert json.loads(capsys.readouterr().out)["entities"] == [{"name": "Ada", "type": "person"}]


def test_command_line_reports_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["extract", str(tmp_path / "missing.txt")])
    with pytest.raises(SystemExit, match="missing.txt"):
        module.main()
