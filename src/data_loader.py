"""Load a subset of contracts from the CUAD dataset.

CUAD ships as a zip containing (among other things):
    CUAD_v1/full_contract_pdf/Part_I|II|III/<Category>/<Contract>.pdf
    CUAD_v1/full_contract_txt/<Contract>.txt
    CUAD_v1/CUAD_v1.json               (clause annotations)

This module discovers the PDF files and returns a deterministic subset so runs
are reproducible. If PDFs are missing but the pre-extracted .txt files exist,
it can fall back to those.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .config import CUAD_DIR

logger = logging.getLogger(__name__)


@dataclass
class Contract:
    """A single contract to process."""

    contract_id: str
    source_path: Path
    is_pdf: bool


def _find_files(root: Path, suffix: str) -> list[Path]:
    return sorted(p for p in root.rglob(f"*{suffix}") if p.is_file())


def load_contract_paths(subset_size: int, data_dir: Path | None = None) -> list[Contract]:
    """Discover contract files and return a deterministic subset.

    Prefers PDFs (the assignment asks for PDF extraction). Falls back to the
    dataset's pre-extracted .txt files if no PDFs are present.
    """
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
