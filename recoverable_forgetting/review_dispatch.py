"""Dispatch one immutable, explicit source/output pair from a review manifest."""
import argparse
import json
import logging
from pathlib import Path
from .review_followup import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    row = json.loads(args.manifest.read_text())[args.index]
    run(Path(row["source"]), Path(row["output"]), [2, 4, 8, 16, 32])
