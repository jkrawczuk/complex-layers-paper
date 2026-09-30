#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from edu.but.experiments.learned_voting import compute_learned_margin_voting


def main():
    parser = argparse.ArgumentParser(
        description="Learn nonnegative simplex voting weights from saved train scores."
    )
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--regularization", type=float, default=0.01)
    args = parser.parse_args()
    compute_learned_margin_voting(args.bundle_dir, args.regularization)


if __name__ == "__main__":
    main()
