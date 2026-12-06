"""Seal every vertical's trained artifacts with a SHA-256 manifest.

Run this once after pulling a repo whose artifacts you trained before
`core.integrity` existed, or any time you retrain outside `train.py`.
`train.py` seals automatically as its final step, so in normal use this
script is a backfill tool rather than part of the workflow.

    python -m worksync.tools.seal_artifacts          # seal all verticals
    python -m worksync.tools.seal_artifacts --check  # verify only, exit 1 on drift

`--check` is the form worth knowing: it is the tripwire. It re-hashes
every artifact against the committed manifests and fails loudly if any
byte moved, without touching anything.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from worksync.core.integrity import (
    IntegrityError,
    manifest_path_for,
    verify_directory,
    write_manifest,
)

VERTICALS_DIR = Path("worksync/verticals")


def artifact_dirs() -> list[Path]:
    return sorted(p for p in VERTICALS_DIR.glob("*/model/artifacts") if p.is_dir())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify against the existing manifests instead of rewriting them",
    )
    args = parser.parse_args()

    directories = artifact_dirs()
    if not directories:
        print(f"no artifact directories under {VERTICALS_DIR} — nothing to do")
        return 0

    failures = 0
    for directory in directories:
        vertical = directory.parts[-3]
        if args.check:
            try:
                digest = verify_directory(directory)
            except IntegrityError as exc:
                failures += 1
                print(f"FAIL  {vertical}\n{exc}\n")
            else:
                print(f"ok    {vertical}  manifest {digest[:16]}…")
        else:
            manifest = write_manifest(directory)
            digest = verify_directory(directory)
            count = len(manifest.read_text().splitlines())
            print(f"sealed {vertical}: {count} artifact(s) -> {manifest.name}  ({digest[:16]}…)")

    if failures:
        print(f"{failures} vertical(s) failed integrity verification", file=sys.stderr)
        return 1
    if not args.check:
        print(f"\nCommit the {len(directories)} *.sha256 manifest(s): they are the trust anchor.")
        print("Verify with: python -m worksync.tools.seal_artifacts --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
