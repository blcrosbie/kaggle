"""Download the name-that-llm competition files into ./data.

Safe to re-run: skips the download when the files are already there.
Pass --force to replace them (e.g. if the hosts update the data).
"""
import argparse
from pathlib import Path

import kagglehub

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EXPECTED = ["train.csv", "test.csv", "sample_submission.parquet"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download and replace data/")
    args = ap.parse_args()

    if not args.force and all((DATA_DIR / f).exists() for f in EXPECTED):
        print(f"Data already present in {DATA_DIR} (use --force to re-download).")
        return

    path = kagglehub.competition_download(
        "name-that-llm", output_dir=str(DATA_DIR), force_download=args.force
    )
    print("Path to competition files:", path)


if __name__ == "__main__":
    main()
