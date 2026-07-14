"""Extract full text from contract PDF files.

Uses pdfplumber as the primary extractor (better layout handling) and falls
back to pypdf if pdfplumber fails on a given file.
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _extract_with_pdfplumber(path: Path) -> str:
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            parts.append(text)
    return "\n".join(parts)


def _extract_with_pypdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(parts)


def extract_text_from_pdf(path: str | Path) -> str:
    """Return the full text of a PDF, trying pdfplumber then pypdf.

    Returns an empty string if both extractors fail.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    try:
        text = _extract_with_pdfplumber(path)
        if text.strip():
            return text
        logger.warning("pdfplumber returned empty text for %s; trying pypdf", path.name)
    except Exception as exc:  # noqa: BLE001 - want to fall back on any failure
        logger.warning("pdfplumber failed on %s (%s); trying pypdf", path.name, exc)

    try:
        return _extract_with_pypdf(path)
    except Exception as exc:  # noqa: BLE001
        logger.error("Both extractors failed on %s: %s", path.name, exc)
        return ""
