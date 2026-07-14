"""Clause extraction (Part A) and contract summarization (Part B).

Handles arbitrarily long contracts via chunking:
  - Extraction: run per chunk, then merge results.
  - Summarization: map-reduce (summarize each chunk, then combine).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass

from . import prompts
from .config import Settings
from .llm_client import LLMClient
from .preprocess import chunk_text

logger = logging.getLogger(__name__)

CLAUSE_KEYS = ("termination_clause", "confidentiality_clause", "liability_clause")
NOT_SPECIFIED = "Not specified"


@dataclass
class ContractResult:
    contract_id: str
    summary: str
    termination_clause: str
    confidentiality_clause: str
    liability_clause: str

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_json_object(raw: str) -> dict:
    """Best-effort extraction of a JSON object from an LLM response."""
    raw = raw.strip()
    # Strip markdown code fences if present.
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    # Grab the outermost {...} block.
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        raw = match.group(0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Failed to parse JSON from LLM output.")
        return {}


def _normalize_clause_dict(data: dict) -> dict[str, str]:
    """Ensure all clause keys exist and values are strings."""
    result = {}
    for key in CLAUSE_KEYS:
        value = data.get(key, NOT_SPECIFIED)
        if not isinstance(value, str) or not value.strip():
            value = NOT_SPECIFIED
        result[key] = value.strip()
    return result


class ContractExtractor:
    """Runs Part A (clauses) and Part B (summary) for a contract."""

    def __init__(self, client: LLMClient, settings: Settings, use_few_shot: bool = True):
        self.client = client
        self.settings = settings
        self.use_few_shot = use_few_shot

    # --- Part A: clause extraction ------------------------------------------
    def extract_clauses(self, text: str) -> dict[str, str]:
        chunks = chunk_text(
            text,
            max_chars=self.settings.max_chars_per_chunk,
            overlap=self.settings.chunk_overlap_chars,
        )
        if not chunks:
            return {k: NOT_SPECIFIED for k in CLAUSE_KEYS}

        if len(chunks) == 1:
            raw = self.client.complete(
                prompts.EXTRACTION_SYSTEM,
                prompts.build_extraction_prompt(chunks[0], self.use_few_shot),
            )
            return _normalize_clause_dict(_parse_json_object(raw))

        # Multiple chunks: extract per chunk, then merge.
        partials: list[dict] = []
        for i, chunk in enumerate(chunks):
            raw = self.client.complete(
                prompts.EXTRACTION_SYSTEM,
                prompts.build_extraction_prompt(chunk, self.use_few_shot),
            )
            partials.append(_normalize_clause_dict(_parse_json_object(raw)))
            logger.debug("Extracted clauses from chunk %d/%d", i + 1, len(chunks))

        return self._merge_clause_results(partials)

    def _merge_clause_results(self, partials: list[dict]) -> dict[str, str]:
        # Fast path: if only one chunk found each clause, avoid an extra LLM call.
        merged: dict[str, str] = {}
        needs_llm_merge = False
        for key in CLAUSE_KEYS:
            found = [p[key] for p in partials if p[key] != NOT_SPECIFIED]
            if not found:
                merged[key] = NOT_SPECIFIED
            elif len(found) == 1:
                merged[key] = found[0]
            else:
                needs_llm_merge = True
                break

        if not needs_llm_merge:
            return merged

        raw = self.client.complete(
            prompts.EXTRACTION_SYSTEM,
            prompts.build_merge_prompt(json.dumps(partials, ensure_ascii=False, indent=2)),
        )
        return _normalize_clause_dict(_parse_json_object(raw))

    # --- Part B: summarization ----------------------------------------------
    def summarize(self, text: str) -> str:
        chunks = chunk_text(
            text,
            max_chars=self.settings.max_chars_per_chunk,
            overlap=self.settings.chunk_overlap_chars,
        )
        if not chunks:
            return ""

        if len(chunks) == 1:
            return self.client.complete(
                prompts.SUMMARY_SYSTEM,
                prompts.build_summary_prompt(chunks[0]),
                max_tokens=400,
            )

        # Map-reduce for long contracts.
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            s = self.client.complete(
                prompts.SUMMARY_SYSTEM,
                prompts.build_map_summary_prompt(chunk),
                max_tokens=200,
            )
            chunk_summaries.append(f"Section {i + 1}: {s}")

        return self.client.complete(
            prompts.SUMMARY_SYSTEM,
            prompts.build_reduce_summary_prompt("\n".join(chunk_summaries)),
            max_tokens=400,
        )

    def process(self, contract_id: str, text: str) -> ContractResult:
        clauses = self.extract_clauses(text)
        summary = self.summarize(text)
        return ContractResult(
            contract_id=contract_id,
            summary=summary,
            **clauses,
        )
