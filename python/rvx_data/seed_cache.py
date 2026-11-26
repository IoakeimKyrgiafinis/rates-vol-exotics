#!/usr/bin/env python3
"""Seed this repo's gitignored raw-data cache from another checkout's cache (for example the companion
counterparty-credit-risk project, which downloads the same Eris / DTCC files), so no download is needed.

Copies the Eris EOD discount factor files (data/eris/Eris_<yyyymmdd>_EOD_DiscountFactors_SOFR.csv) and the
DTCC CFTC cumulative RATES files (data/dtcc/CFTC_CUMULATIVE_RATES_<yyyy_mm_dd>.csv and .zip) from the
source data folder into this repo's data/eris and data/dtcc. The source is only read, never written;
a destination file that already exists is skipped (never overwritten); only files whose names match the
two patterns are copied. Each copy goes through a temp file and a rename, so an interrupted run leaves no
half-written cache entry. Nothing is downloaded. The data/ folder is gitignored: raw files are never
committed (only the derived files in market/real/ are).

Usage
  python python/rvx_data/seed_cache.py --source <other-checkout>/data             copy into this repo's data/
  python python/rvx_data/seed_cache.py --source <other-checkout>/data --dry-run   list what would be copied

--source is required (there is no default location).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rvx_download as dl  # noqa: E402

# (sub folder, file name pattern); the names are fully anchored, nothing else is ever copied
PATTERNS = (
    ("eris", re.compile(r"^Eris_\d{8}_EOD_DiscountFactors_SOFR\.csv$")),
    ("dtcc", re.compile(r"^CFTC_CUMULATIVE_RATES_\d{4}_\d{2}_\d{2}\.(csv|zip)$")),
)


def seed(source: Path, dest: Path, dry_run: bool = False, log=print):
    """Copy the matching files of source/<sub> into dest/<sub>. Returns (copied, skipped, missing_dirs)."""
    source, dest = Path(source), Path(dest)
    copied, skipped, missing = [], [], []
    for sub, pattern in PATTERNS:
        src_dir = source / sub
        if not src_dir.is_dir():
            missing.append(str(src_dir))
            continue
        for src in sorted(src_dir.iterdir()):
            if not (src.is_file() and pattern.match(src.name)):
                continue
            target = dest / sub / src.name
            if target.exists():
                skipped.append(target)
                continue
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".tmp")
                shutil.copyfile(src, tmp)
                os.replace(tmp, target)
            copied.append(target)
    log(f"{'would copy' if dry_run else 'copied'} {len(copied)} files, skipped {len(skipped)} existing, "
        f"from {source} to {dest}")
    for m in missing:
        log(f"source folder missing: {m}")
    return copied, skipped, missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", type=Path, required=True,
                    help="source data folder holding eris/ and dtcc/ sub folders (required)")
    ap.add_argument("--dest", type=Path, default=dl.DATA_DIR, help="destination data folder (default: this repo's data/)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.source.is_dir():
        print(f"source data folder not found: {args.source}", file=sys.stderr)
        return 1
    if args.source.resolve() == args.dest.resolve():
        print("source and destination are the same folder", file=sys.stderr)
        return 1
    _, _, missing = seed(args.source, args.dest, dry_run=args.dry_run)
    return 1 if len(missing) == len(PATTERNS) else 0


if __name__ == "__main__":
    sys.exit(main())
