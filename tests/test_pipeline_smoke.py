"""Smoke test of the full pipeline wiring using a fake LLM client.

Confirms: data discovery -> text load -> normalize -> extract/summarize -> save,
without needing the real CUAD dataset or an API key.
"""
import json

from src import pipeline
from src.config import settings
from src.extractor import ContractExtractor


class FakeClient:
    def complete(self, system, user, max_tokens=1024, temperature=0.0):
        if "JSON object" in user or "Target clauses" in user:
            return (
                '{"termination_clause": "Terminable on 30 days notice.", '
                '"confidentiality_clause": "Keep info secret.", '
                '"liability_clause": "Not specified"}'
            )
        return "This agreement covers services between two parties."


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    # Create a fake dataset dir with two .txt contracts.
    data_dir = tmp_path / "CUAD_v1"
    data_dir.mkdir()
    (data_dir / "contract_a.txt").write_text(
        "This Agreement may be terminated on 30 days notice. "
        "Confidential Information must be kept secret.",
        encoding="utf-8",
    )
    (data_dir / "contract_b.txt").write_text(
        "The parties agree to the following terms and obligations.",
        encoding="utf-8",
    )

    # Patch the LLM client factory to return the fake.
    monkeypatch.setattr(pipeline, "get_llm_client", lambda s: FakeClient())

    results = pipeline.run_pipeline(
        subset_size=10, settings=settings, data_dir=data_dir
    )
    assert len(results) == 2
    assert results[0]["contract_id"] in {"contract_a", "contract_b"}
    assert results[0]["termination_clause"]

    # Verify save produces both files with correct columns.
    csv_path, json_path = pipeline.save_results(results, output_dir=tmp_path)
    assert csv_path.exists() and json_path.exists()
    saved = json.loads(json_path.read_text())
    assert set(saved[0].keys()) == {
        "contract_id", "summary", "termination_clause",
        "confidentiality_clause", "liability_clause",
    }
