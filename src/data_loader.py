from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .config import CUAD_DIR

logger = logging.getLogger(__name__)


@dataclass
class Contract:
    contract_id: str
    source_path: Path
    is_pdf: bool


def _find_files(root: Path, suffix: str) -> list[Path]:
    return sorted(p for p in root.rglob(f"*{suffix}") if p.is_file())


def load_contract_paths(subset_size: int, data_dir: Path | None = None) -> list[Contract]:
    root = data_dir or CUAD_DIR
    if not root.exists():
        raise FileNotFoundError(
            f"CUAD data not found at {root}. "
            "Run `python download_data.py` or place the dataset there. "
            "See the README for details."
        )

    pdf_files = _find_files(root, ".pdf")
    if pdf_files:
        chosen = pdf_files[:subset_size]
        logger.info("Found %d PDFs; selecting %d.", len(pdf_files), len(chosen))
        return [Contract(p.stem, p, is_pdf=True) for p in chosen]

    txt_files = _find_files(root, ".txt")
    if txt_files:
        chosen = txt_files[:subset_size]
        logger.warning("No PDFs found; falling back to %d .txt files.", len(chosen))
        return [Contract(p.stem, p, is_pdf=False) for p in chosen]

    raise FileNotFoundError(f"No .pdf or .txt contracts found under {root}.")
