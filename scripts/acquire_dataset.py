"""Download and preserve the official UCI Electrical Grid Stability dataset.

The script verifies both the official archive and the extracted CSV against
SHA-256 checksums recorded in the project. TLS verification is never disabled.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gridsense.config import (  # noqa: E402
    DATASET_DOWNLOAD_URL,
    DATASET_LICENSE,
    DATASET_SOURCE_URL,
    EXPECTED_RAW_CSV_SHA256,
    EXPECTED_RAW_CSV_SIZE_BYTES,
    EXPECTED_RAW_ZIP_SHA256,
    EXPECTED_RAW_ZIP_SIZE_BYTES,
    RAW_CSV_PATH,
    RAW_DIR,
    RAW_ZIP_PATH,
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def download_archive(destination: Path) -> None:
    """Download the official archive with default TLS verification."""
    request = urllib.request.Request(
        DATASET_DOWNLOAD_URL,
        headers={"User-Agent": "GridSenseAI-dataset-acquisition/0.1"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    if sha256_bytes(payload) != EXPECTED_RAW_ZIP_SHA256:
        raise ValueError(
            "Downloaded archive checksum mismatch. The official file may have "
            "changed; refusing to continue with unverified data."
        )
    destination.write_bytes(payload)


def verify_archive(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Archive not found: {path}")
    if path.stat().st_size != EXPECTED_RAW_ZIP_SIZE_BYTES:
        raise ValueError(f"Unexpected archive size: {path.stat().st_size} bytes")
    if sha256_bytes(path.read_bytes()) != EXPECTED_RAW_ZIP_SHA256:
        raise ValueError("Raw archive checksum mismatch.")


def extract_csv(archive_path: Path, csv_path: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if "Data_for_UCI_named.csv" not in names:
            raise ValueError(
                f"Expected Data_for_UCI_named.csv in archive; found {names}."
            )
        payload = archive.read("Data_for_UCI_named.csv")
    if len(payload) != EXPECTED_RAW_CSV_SIZE_BYTES:
        raise ValueError(f"Unexpected extracted CSV size: {len(payload)} bytes")
    if sha256_bytes(payload) != EXPECTED_RAW_CSV_SHA256:
        raise ValueError("Extracted CSV checksum mismatch.")
    csv_path.write_bytes(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Re-download and re-extract the raw files."
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.force or not RAW_ZIP_PATH.exists():
        print(f"Downloading {DATASET_DOWNLOAD_URL}")
        download_archive(RAW_ZIP_PATH)
    else:
        print("Using existing raw archive.")
    verify_archive(RAW_ZIP_PATH)

    if args.force or not RAW_CSV_PATH.exists():
        extract_csv(RAW_ZIP_PATH, RAW_CSV_PATH)
    elif sha256_bytes(RAW_CSV_PATH.read_bytes()) != EXPECTED_RAW_CSV_SHA256:
        raise ValueError(
            "Existing raw CSV checksum mismatch. Re-run with --force to restore "
            "the verified official dataset."
        )

    print("Dataset verified.")
    print(f"  Source:  {DATASET_SOURCE_URL}")
    print(f"  License: {DATASET_LICENSE}")
    print(f"  Archive: {RAW_ZIP_PATH} ({RAW_ZIP_PATH.stat().st_size} bytes)")
    print(f"  CSV:     {RAW_CSV_PATH} ({RAW_CSV_PATH.stat().st_size} bytes)")
    print(f"  SHA-256 (archive): {EXPECTED_RAW_ZIP_SHA256}")
    print(f"  SHA-256 (CSV):     {EXPECTED_RAW_CSV_SHA256}")


if __name__ == "__main__":
    main()
