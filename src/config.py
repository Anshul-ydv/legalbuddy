"""Central configuration for the contract-processing pipeline.

All tunable knobs (paths, model names, chunk sizes) live here so the rest of
the code stays free of magic values.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Project paths -----------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CUAD_DIR = DATA_DIR / "CUAD_v1"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    """Runtime settings resolved from environment variables (with defaults)."""

    # LLM provider: "openai" or "local"
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openai"))

    # OpenAI / OpenAI-compatible
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str | None = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL") or None)
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    # Local open-source model
    local_model: str = field(default_factory=lambda: os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct"))

    # Embeddings (bonus semantic search)
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))

    # Text handling
    # Approx characters per chunk when a contract is too long for one prompt.
    # ~4 chars/token, so 12000 chars ~= 3000 tokens, leaving room for prompt + output.
    max_chars_per_chunk: int = 12000
    chunk_overlap_chars: int = 500

    # Number of contracts to process for the assignment subset.
    subset_size: int = 50


settings = Settings()
