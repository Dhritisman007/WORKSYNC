"""Build the small, committed data slices the deployed app runs on.

    python -m worksync.tools.make_demo_slices

## Why slices exist

The six verticals read 2.7 GB of source data, 2.5 GB of it the Home Credit
loan file. That is gitignored and cannot go to a hosted free tier, but the
app's Case Submission page needs *something* to pick rows from: without it
the main demo path is dead and only manual file upload works.

So each vertical gets a few thousand rows committed to
`worksync/data/samples/`. Together they are a few MB rather than gigabytes.
The app prefers the full dataset when it is present (local development) and
falls back to the slice when it is not (deployment), so neither environment
needs a different code path.

## Why the rows come from the held-out split

Same reason the demos do (see `tools/holdout.py`): a slice drawn from the
whole file would be ~80% training rows, and the deployed app is the version
most people will actually see. The numbers on the screen at a viva should
come from data the model was never fitted on.

## Why the original row index is preserved

Several adapters build case ids from the row's position
(`bnpl-txn-<index>`), and the app reads that position from `row.name`. If a
slice were renumbered 0..N, then `bnpl-txn-5` in the deployed app would be a
*different transaction* from the `bnpl-txn-5` already in the committed audit
log — the log would appear to hold two contradictory records for one case id,
and `replay()` would report a mismatch that is really an id collision.

So slices are written with the source row index in a `_source_row` column,
and `app/pipeline.load_data` restores it as the index. The cost is one
documented branch in the loader; the alternative is a demo whose audit trail
quietly contradicts itself, which is the one thing this project cannot afford
to show.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from worksync.tools.holdout import VERTICALS, holdout_split

OUTPUT_DIR = Path("worksync/data/samples")

#: Rows per vertical. Large enough to browse and to hit a variety of rules,
#: small enough that six of them stay a few MB in git.
DEFAULT_ROWS = 2_000

#: The column carrying the source row index. Read back by
#: `app/pipeline.load_data`; see the module docstring for why.
INDEX_COLUMN = "_source_row"

#: Positives are rarer than the demo needs — BNPL's base rate is 0.17%, so a
#: uniform 2,000-row slice would hold ~3 frauds and a reviewer browsing it
#: would see nothing interesting. Forcing a floor of known-bad rows makes the
#: hard-flag and escalation paths reachable by hand. The slice is therefore
#: *not* representative, which is why the page always shows the ground-truth
#: label beside each case.
MIN_POSITIVES = 40


def build_slice(vertical: str, rows: int) -> pd.DataFrame:
    holdout = holdout_split(vertical)
    available = holdout.rows
    rows = min(rows, len(available))

    labels = available[holdout.label].astype(int)
    positives = available[labels == 1]
    wanted = min(MIN_POSITIVES, len(positives), rows)

    forced = positives.sample(n=wanted, random_state=42) if wanted else available.iloc[:0]
    rest = available.drop(forced.index).sample(n=rows - len(forced), random_state=42)
    # Sorted by source row so the slice reads like an ordered extract of the
    # original file rather than a shuffle, and so "row index 0" is stable.
    return pd.concat([forced, rest]).sort_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verticals", nargs="*", default=None)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = args.verticals or VERTICALS

    total = 0
    for vertical in targets:
        frame = build_slice(vertical, args.rows)
        path = OUTPUT_DIR / f"{vertical}.csv"
        frame.to_csv(path, index=True, index_label=INDEX_COLUMN)
        size = path.stat().st_size
        total += size
        label = holdout_split(vertical).label
        positives = int(frame[label].astype(int).sum())
        print(
            f"{vertical:14s} {len(frame):5d} rows  {positives:4d} positive  "
            f"{size / 1_000_000:5.2f} MB  -> {path}"
        )

    print(f"\n{len(targets)} slices, {total / 1_000_000:.2f} MB total (committed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
