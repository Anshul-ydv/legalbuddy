"""Tests for JSON parsing, clause normalization, and extractor logic.

Uses a fake LLM client so no API key or network is required.
"""
from src.config import settings
from src.extractor import (
    NOT_SPECIFIED,
    ContractExtractor,
    _normalize_clause_dict,
    _parse_json_object,
)


class FakeClient:
    """Returns a canned response; records the prompts it received."""

    def __init__(self, response: str):
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def complete(self, system, user, max_tokens=1024, temperature=0.0):
        self.calls.append((system, user))
        return self.response


def test_parse_plain_json():
    assert _parse_json_object('{"a": 1}') == {"a": 1}


def test_parse_json_with_code_fence():
    raw = '```json\n{"termination_clause": "x"}\n```'
    assert _parse_json_object(raw) == {"termination_clause": "x"}


def test_parse_json_with_surrounding_text():
    raw = 'Here is the result: {"a": "b"} hope that helps'
    assert _parse_json_object(raw) == {"a": "b"}


def test_parse_invalid_json_returns_empty():
    assert _parse_json_object("not json at all") == {}


def test_normalize_fills_missing_keys():
    out = _normalize_clause_dict({"termination_clause": "ends in 30 days"})
    assert out["termination_clause"] == "ends in 30 days"
    assert out["confidentiality_clause"] == NOT_SPECIFIED
    assert out["liability_clause"] == NOT_SPECIFIED


def test_normalize_blank_values_become_not_specified():
    out = _normalize_clause_dict({"termination_clause": "   "})
    assert out["termination_clause"] == NOT_SPECIFIED


def test_extract_clauses_single_chunk():
    response = (
        '{"termination_clause": "T", "confidentiality_clause": "C", '
        '"liability_clause": "L"}'
    )
    extractor = ContractExtractor(FakeClient(response), settings)
    out = extractor.extract_clauses("a short contract")
    assert out == {
        "termination_clause": "T",
        "confidentiality_clause": "C",
        "liability_clause": "L",
    }


def test_summarize_single_chunk():
    client = FakeClient("This is a summary.")
    extractor = ContractExtractor(client, settings)
    assert extractor.summarize("short contract") == "This is a summary."


def test_process_returns_all_columns():
    response = (
        '{"termination_clause": "T", "confidentiality_clause": "C", '
        '"liability_clause": "L"}'
    )
    extractor = ContractExtractor(FakeClient(response), settings)
    result = extractor.process("contract_1", "short contract text")
    d = result.to_dict()
    assert set(d.keys()) == {
        "contract_id", "summary", "termination_clause",
        "confidentiality_clause", "liability_clause",
    }
    assert d["contract_id"] == "contract_1"
