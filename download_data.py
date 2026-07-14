"""Download and extract the CUAD dataset into ./data."""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

from src.config import DATA_DIR

CUAD_URL = "https://zenodo.org/record/4595826/files/CUAD_v1.zip"
ZIP_PATH = DATA_DIR / "CUAD_v1.zip"
EXTRACT_DIR = DATA_DIR / "CUAD_v1"


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 / total_size)
        mb = downloaded / 1e6
        sys.stdout.write(f"\r  {pct:5.1f}%  ({mb:.1f} MB)")
        sys.stdout.flush()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if EXTRACT_DIR.exists() and any(EXTRACT_DIR.rglob("*.pdf")):
        print(f"CUAD already extracted at {EXTRACT_DIR}. Nothing to do.")
        return

    if not ZIP_PATH.exists():
        print(f"Downloading CUAD from {CUAD_URL}")
        urllib.request.urlretrieve(CUAD_URL, ZIP_PATH, _progress)
        print("\nDownload complete.")
    else:
        print(f"Using existing archive {ZIP_PATH}.")

    print(f"Extracting to {EXTRACT_DIR} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DATA_DIR)
    print("Done. You can now run: python main.py")


if __name__ == "__main__":
    main()
