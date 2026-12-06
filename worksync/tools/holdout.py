"""The held-out test rows for a vertical, reproduced from `train.py`'s split.

## Why this exists

Every demo and every evaluation in this project wants the same thing: *rows
the model has never been fitted on*. Before this module each caller
re-derived them, and `run_samples.py` did not derive them at all — it drew
its demo cases with `df.sample(...)` over the **whole** dataset, so roughly
four cases in five were training rows.

That is not a cosmetic problem. A demo that scores training rows shows a
model that looks sharper than it is, and the scores it prints are the ones
that end up in screenshots, in the write-up and in a viva answer. The
single most common way a student project overstates its results is to
report numbers measured on data the model memorised, and the second most
common is to do it by accident in one script while the real evaluation was
honest. `docs/*_model_report.md` AUCs were always computed on the proper
test split; the *demo* was the leak.

## Why reproducing the split is sound

`train.py` calls

    train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

and scikit-learn's stratified shuffle derives the partition from `y`,
`test_size` and `random_state` **only** — `X` is sliced by the resulting
indices and never consulted in choosing them. So the same partition can be
recovered from the label column alone, without building the feature matrix.
That matters practically: the loan vertical has 308k rows, and a demo of 20
cases should not pay for a full feature build to find out which rows it may
use.

That equivalence is not taken on faith. `tests/test_holdout.py` asserts, for
every vertical, that the cheap label-only split returns exactly the indices
the full `train_test_split(X, y, idx, ...)` call returns.

## The invariant that makes this trustworthy

Reproducing a split is only as good as the assumption that nothing has
drifted since training. So `holdout_split` **checks** it: the number of rows
it computes must equal the `n_test_rows` recorded in the sealed
`metadata.json` at training time, and the seed must match. If someone
retrains with a different seed, a different `test_size`, or against a
re-built feature file with a different row count, this raises instead of
quietly handing back a split that no longer corresponds to the model's
training. A silent mismatch here would reintroduce exactly the leak the
module exists to prevent.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

VERTICALS = ["loan", "kyc_aml", "bnpl", "insurance", "collections", "credit_limit"]

#: Label column per vertical, for the four whose adapter does not export a
#: `TARGET_COLUMN`. These four read a raw vendor CSV whose label column name
#: comes from the dataset publisher; collections and credit_limit read a
#: feature file this project builds, so their adapters name the column.
LABEL_COLUMN = {
    "loan": "TARGET",
    "kyc_aml": "high_risk_label",
    "bnpl": "Class",
    "insurance": "FraudFound_P",
}

#: Must match `train.py` in every vertical. Asserted against the recorded
#: metadata rather than trusted.
TEST_SIZE = 0.2


class HoldoutMismatch(RuntimeError):
    """The reproduced split does not match the one the model was trained on.

    Raised rather than warned: a caller that continues past this is scoring
    rows the model may have been fitted on, which is the failure this module
    exists to make impossible.
    """


@dataclass(frozen=True)
class Holdout:
    """A vertical's held-out test rows, plus what is needed to label them."""

    vertical: str
    #: Every row of the source data, index untouched. Callers that build
    #: case ids from a row index need the original positions, not a
    #: re-numbered sample.
    frame: pd.DataFrame
    #: Name of the label column in `frame`.
    label: str
    #: Positions (into `frame`) of the rows held out of training.
    test_index: np.ndarray

    @property
    def rows(self) -> pd.DataFrame:
        """The held-out rows, keeping their original index labels."""
        return self.frame.iloc[self.test_index]

    @property
    def y(self) -> np.ndarray:
        """Labels for the held-out rows, aligned with `rows`."""
        return self.frame[self.label].astype(int).to_numpy()[self.test_index]

    def sample(self, n: int, seed: int = 42, force_positive: int = 0) -> pd.DataFrame:
        """`n` held-out rows, optionally forcing in some positive-label ones.

        The demos force a couple of known-bad cases in so the printed output
        actually exercises the hard rules — a 0.17% base rate otherwise means
        a 20-case BNPL demo shows twenty approvals and demonstrates nothing.
        That is presentation, not measurement, and it is why every demo
        prints the true label beside each decision: the sample is deliberately
        not representative, and the reader can see that it is not.

        Forced rows are drawn from the held-out set like all the others, which
        is the whole point of this method existing rather than each demo
        calling `df.sample` itself.
        """
        available = self.rows
        if n > len(available):
            raise ValueError(
                f"{self.vertical}: asked for {n} demo rows but only "
                f"{len(available)} are held out of training"
            )

        positives = available[available[self.label].astype(int) == 1]
        wanted = min(force_positive, len(positives), n)
        forced = positives.sample(n=wanted, random_state=seed) if wanted else available.iloc[:0]
        rest = available.drop(forced.index).sample(n=n - len(forced), random_state=seed)
        return pd.concat([forced, rest])


def holdout_split(vertical: str) -> Holdout:
    """Reproduce `train.py`'s test split for `vertical` from the labels alone.

    Raises `HoldoutMismatch` if the result disagrees with the split recorded
    in the sealed `metadata.json` — see the module docstring.
    """
    train = importlib.import_module(f"worksync.verticals.{vertical}.model.train")
    adapter = importlib.import_module(f"worksync.verticals.{vertical}.adapter")

    label = LABEL_COLUMN.get(vertical) or adapter.TARGET_COLUMN
    frame = pd.read_csv(train.DATA_PATH)
    y = frame[label].astype(int).to_numpy()

    _train_index, test_index = train_test_split(
        np.arange(len(frame)), test_size=TEST_SIZE, stratify=y, random_state=train.SEED
    )

    metadata = json.loads((Path(train.ARTIFACT_DIR) / "metadata.json").read_text())
    if metadata["seed"] != train.SEED:
        raise HoldoutMismatch(
            f"{vertical}: model was trained with seed {metadata['seed']} but "
            f"train.py now says {train.SEED} — retrain, or the split below is not "
            f"the one the model was held out from"
        )
    if len(test_index) != metadata["n_test_rows"]:
        raise HoldoutMismatch(
            f"{vertical}: reproduced a {len(test_index)}-row test split but the "
            f"model was trained against {metadata['n_test_rows']} rows. The source "
            f"data or the split parameters changed since training; retrain before "
            f"treating these rows as held out."
        )

    return Holdout(vertical=vertical, frame=frame, label=label, test_index=test_index)
