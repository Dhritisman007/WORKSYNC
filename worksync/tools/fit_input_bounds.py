"""Fit the out-of-distribution bounds used by `core.input_guard`.

    python -m worksync.tools.fit_input_bounds            # all verticals
    python -m worksync.tools.fit_input_bounds loan bnpl  # named verticals

For each vertical this samples rows from the same file its `train.py` reads,
pushes them through the vertical's own `row_to_case` adapter, and takes
percentiles of the resulting `CaseRecord.features`.

Going through `row_to_case` rather than the raw CSV columns is the point.
The guard runs at inference on engineered features — ratios, bureau
aggregates, derived ages — not raw columns, and a bound fitted on a raw
column would not describe the value the guard actually sees. Using the
production adapter means the bounds and the checks are in the same units by
construction rather than by hope.

Categorical vocabularies are read from the fitted `OneHotEncoder` inside the
sealed preprocessor instead of being recomputed here, so they cannot drift
out of step with the model: they are literally the categories the model was
fitted with.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from worksync.core.input_guard import BOUNDS_FILENAME, InputBounds, NumericBound
from worksync.core.integrity import SealedArtifacts, write_manifest

VERTICALS = ["loan", "kyc_aml", "bnpl", "insurance", "collections", "credit_limit"]

#: Wide enough that the gate catches impossible values rather than rare ones.
#: See InputGuard's docstring for why the gate is then widened further by
#: `slack` at check time.
LOWER_PERCENTILE = 0.1
UPPER_PERCENTILE = 99.9

#: Sampling cap. Percentile estimates at p0.1/p99.9 are stable well below
#: this, and the engineered-feature path (bureau lookups in particular) is
#: slow enough per row that reading 300k rows would make this a chore nobody
#: re-runs.
MAX_ROWS = 25_000
SEED = 42


def fit_one(vertical: str) -> Path:
    adapter = importlib.import_module(f"worksync.verticals.{vertical}.adapter")
    train = importlib.import_module(f"worksync.verticals.{vertical}.model.train")

    data_path = Path(train.DATA_PATH)
    if not data_path.exists():
        raise FileNotFoundError(f"{vertical}: {data_path} not found — build/train it first")

    df = pd.read_csv(data_path)
    if len(df) > MAX_ROWS:
        df = df.sample(n=MAX_ROWS, random_state=SEED)
    df = df.reset_index(drop=True)

    # `row_to_case` is not uniform across verticals: those whose dataset has
    # a natural entity id take `(row)`, while those that synthesise a case id
    # from position take `(row, index)`. Branching on the signature rather
    # than hardcoding either, so this tool keeps working if a vertical
    # changes which style it uses.
    takes_index = "index" in inspect.signature(adapter.row_to_case).parameters
    rows = [
        (adapter.row_to_case(row, i) if takes_index else adapter.row_to_case(row)).features
        for i, row in enumerate(df.to_dict("records"))
    ]
    frame = pd.DataFrame(rows)

    numeric: dict[str, NumericBound] = {}
    for name in adapter.NUMERIC_FEATURES:
        if name not in frame.columns:
            continue
        series = pd.to_numeric(frame[name], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if series.empty:
            # A feature that is null for every sampled row cannot be bounded.
            # Skipping it means the guard never checks it, which is the
            # correct outcome: an unbounded feature is honest about having no
            # training evidence, whereas inventing a bound would not be.
            continue
        numeric[name] = NumericBound(
            lo=float(np.percentile(series, LOWER_PERCENTILE)),
            hi=float(np.percentile(series, UPPER_PERCENTILE)),
            observed_min=float(series.min()),
            observed_max=float(series.max()),
            n_present=int(series.size),
        )

    # Categorical vocabularies straight from the model's own encoder.
    categorical: dict[str, list[str]] = {}
    categorical_features = list(getattr(adapter, "CATEGORICAL_FEATURES", []))
    if categorical_features:
        artifacts = SealedArtifacts(train.ARTIFACT_DIR)
        preprocessor = artifacts.load("preprocessor.joblib")
        encoder = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
        for name, categories in zip(categorical_features, encoder.categories_):
            categorical[name] = [str(c) for c in categories]

    bounds = InputBounds(
        vertical=vertical,
        fitted_on=date.today().isoformat(),
        n_rows=len(frame),
        lower_percentile=LOWER_PERCENTILE,
        upper_percentile=UPPER_PERCENTILE,
        numeric=numeric,
        categorical=categorical,
    )

    target = Path(train.ARTIFACT_DIR) / BOUNDS_FILENAME
    target.write_text(json.dumps(bounds.model_dump(), indent=2) + "\n", encoding="utf-8")

    # The bounds file decides when the guard fires, so it must be sealed or
    # it is a control an attacker can edit.
    write_manifest(Path(train.ARTIFACT_DIR))

    print(
        f"{vertical:14} {len(frame):>6} rows  "
        f"{len(numeric):>2} numeric bounds  "
        f"{len(categorical):>2} categorical vocabularies -> {target.name} (re-sealed)"
    )
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verticals", nargs="*", default=None, help="default: all")
    args = parser.parse_args()

    targets = args.verticals or VERTICALS
    unknown = [v for v in targets if v not in VERTICALS]
    if unknown:
        print(f"unknown vertical(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    failures = 0
    for vertical in targets:
        try:
            fit_one(vertical)
        except Exception as exc:  # noqa: BLE001 - report and continue to the next
            failures += 1
            print(f"{vertical:14} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)

    if failures:
        print(f"\n{failures} vertical(s) failed", file=sys.stderr)
        return 1
    print("\nCommit the updated artifacts.sha256 manifests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
