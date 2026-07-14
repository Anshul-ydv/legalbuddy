"""End-to-end orchestration of the contract-processing pipeline.

Flow:
    load contracts -> extract PDF text -> normalize -> LLM extract + summarize
    -> write CSV/JSON.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .config import OUTPUT_DIR, Settings, settings as default_settings
from .data_loader import Contract, load_contract_paths
from .extractor import ContractExtractor, ContractResult
from .llm_client import get_llm_client
from .pdf_extractor import extract_text_from_pdf
from .preprocess import normalize_text

logger = logging.getLogger(__name__)


def _load_contract_text(contract: Contract) -> str:
    if contract.is_pdf:
        raw = extract_text_from_pdf(contract.source_path)
    else:
        raw = Path(contract.source_path).read_text(encoding="utf-8", errors="ignore")
    return normalize_text(raw)


def run_pipeline(
    subset_size: int | None = None,
    settings: Settings = default_settings,
    use_few_shot: bool = True,
    data_dir: Path | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Process a subset of contracts and return the structured results.

    Args:
        subset_size: how many contracts to select from the dataset.
        settings: resolved configuration.
        use_few_shot: whether to include few-shot examples in extraction prompts.
        data_dir: override the CUAD directory (useful for tests).
        limit: hard cap on contracts actually processed (for quick smoke tests).
    """
    subset_size = subset_size or settings.subset_size
    contracts = load_contract_paths(subset_size, data_dir=data_dir)
    if limit:
        contracts = contracts[:limit]

    client = get_llm_client(settings)
    extractor = ContractExtractor(client, settings, use_few_shot=use_few_shot)

    results: list[dict] = []
    for contract in tqdm(contracts, desc="Processing contracts"):
        try:
            text = _load_contract_text(contract)
            if not text.strip():
                logger.warning("No text extracted from %s; skipping.", contract.contract_id)
                continue
            result: ContractResult = extractor.process(contract.contract_id, text)
            results.append(result.to_dict())
        except Exception as exc:  # noqa: BLE001 - keep processing remaining contracts
            logger.error("Failed on %s: %s", contract.contract_id, exc)

    return results


def save_results(results: list[dict], output_dir: Path = OUTPUT_DIR,
                 basename: str = "results") -> tuple[Path, Path]:
    """Write results to both CSV and JSON. Returns (csv_path, json_path)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{basename}.csv"
    json_path = output_dir / f"{basename}.json"

    columns = ["contract_id", "summary", "termination_clause",
               "confidentiality_clause", "liability_clause"]
    df = pd.DataFrame(results, columns=columns)
    df.to_csv(csv_path, index=False)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info("Saved %d results to %s and %s", len(results), csv_path, json_path)
    return csv_path, json_path
