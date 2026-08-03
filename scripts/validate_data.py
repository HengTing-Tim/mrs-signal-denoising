#!/usr/bin/env python3
"""Validate dataset contracts without training a model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mrs_denoising.data import load_fid_pair  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off-path", required=True, help="Path to OFF .npy array.")
    parser.add_argument("--on-path", required=True, help="Path to ON .npy array.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    off, on = load_fid_pair(args.off_path, args.on_path)
    n_subjects, n_transients, n_time_points = off.shape
    print("Data validation passed")
    print(f"OFF canonical shape: {off.shape}, dtype: {off.dtype}")
    print(f"ON canonical shape:  {on.shape}, dtype: {on.dtype}")
    print(
        f"Axes: n_subjects={n_subjects}, n_transients={n_transients}, "
        f"n_time_points={n_time_points}"
    )


if __name__ == "__main__":
    main()
