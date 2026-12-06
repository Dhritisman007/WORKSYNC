"""Out-of-distribution input guard: refusing to vouch for a score the model
has no basis for.

## The attack this answers

`CaseRecord.model_validate` checks *types*, not *plausibility*. Before this
module, `income_total = 1e20` was a perfectly valid case: a float where a
float was expected. The model would score it and return a confident
probability, because a gradient-boosted tree does not extrapolate — it
routes the value down whichever split path it falls on and reports the leaf
as if it had seen a thousand such applicants. The output looks identical to
a real prediction. There is no uncertainty signal in it at all.

That is the actual shape of "an attacker weakens the model" for tabular
BFSI, and it is much more mundane than adversarial-example literature
suggests. You do not need gradient access or an imperceptible perturbation.
You need one absurd number in a field nobody bounded, and a system that
treats a confident-looking float as a trustworthy one.

Two silent failures are covered here:

1. **Numeric values outside the training range.** The gate is the range
   the model was actually fitted on, widened a little. The claim is
   therefore narrow and checkable: *a flagged value is one the model was
   never shown anything close to, so its score is an extrapolation.*

2. **Unseen categorical values.** This one is worth dwelling on, because it
   is invisible. The preprocessors are built with
   `OneHotEncoder(handle_unknown="ignore")`, which maps an unrecognised
   category to an all-zeros row rather than raising. So
   `occupation_type = "Astronaut"` does not error — it silently becomes
   "no occupation information", and the model scores it against whatever
   that implies. The guard compares against the encoder's own fitted
   `categories_`, which means the check cannot drift out of step with the
   model.

## How it changes the decision, and why that way

A finding does not reject the case and does not override the Manager. It
sets the risk output's confidence band to `UNRELIABLE_INPUT_BAND`, which no
vertical lists in its `high_confidence_bands`, so the Manager's *existing*
rule — anything not high-confidence escalates — sends the case to a human.

This was a deliberate choice over adding a branch to the Manager. The
Manager's precedence order is fixed in code precisely so that the authority
model stays auditable, and "out-of-distribution input" is not really a new
kind of authority question: it is a statement that the score is not
trustworthy, which is exactly what a confidence band is for. Expressing it
as low confidence reuses a reviewed decision path instead of adding an
unreviewed one, and it means this guard required no change at all to the
decision logic.

The honest limitation: bounds are univariate. Each feature is checked on
its own, so a case whose every individual value is ordinary but whose
*combination* never occurs in the data (a 22-year-old with 30 years of
employment) passes. Catching that needs a joint density estimate or at
minimum cross-feature rules, and this module does not attempt it. Say so
when asked rather than implying the guard covers all OOD input.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: The confidence band assigned when the guard finds something. Deliberately
#: not one of the normal "low"/"medium"/"high" values: it is not a statement
#: about the model's calibrated uncertainty but about the input being outside
#: what the model can speak to, and conflating the two would hide the reason
#: from whoever reviews the escalation.
UNRELIABLE_INPUT_BAND = "unreliable_input"

BOUNDS_FILENAME = "feature_bounds.json"

FindingKind = Literal["below_range", "above_range", "non_finite", "unseen_category"]

#: Strings that mean "no value" once a missing cell has been through pandas
#: and str(). `str(float("nan"))` is "nan", so a NaN categorical arrives here
#: looking like a legitimate category nobody has ever heard of.
_MISSING_STRINGS = frozenset({"", "nan", "none", "null", "na", "<na>", "nat"})


def _is_missing(value: Any) -> bool:
    """True for any of the several ways "no value" reaches us.

    This predicate is load-bearing and was the single costliest bug in this
    module. The first version checked only `value is None`, which is correct
    for hand-built dicts and wrong for everything that has been through
    pandas: a missing numeric cell arrives as float `nan`, not `None`.

    The consequences were specific and silent. `math.isfinite(nan)` is
    False, so every applicant with no credit-bureau record was reported as
    having injected a non-finite value; and `str(nan)` is `"nan"`, which is
    in no encoder's vocabulary, so every applicant who left occupation blank
    was reported as having submitted an unseen category. Measured false
    positive rate on the loan vertical's own training data: 48.6%. The guard
    would have escalated roughly half of all genuine applications, which in
    practice means it gets switched off within a week.

    The lesson generalises past this function: a safety control whose false
    positive rate is not measured on real data is not known to be a safety
    control. Missingness is pervasive and legitimate in BFSI data — every
    preprocessor here imputes it deliberately — so treating absence as
    adversarial is the opposite of correct.
    """
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in _MISSING_STRINGS:
        return True
    return False


class NumericBound(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lo: float
    hi: float
    observed_min: float
    observed_max: float
    n_present: int


class InputBounds(BaseModel):
    """What the training data looked like, as a sealed artifact.

    Lives in the model's artifact directory and is covered by the integrity
    manifest, because bounds that an attacker can widen are not a control.
    """

    model_config = ConfigDict(extra="forbid")

    vertical: str
    fitted_on: str
    n_rows: int
    #: The percentile pair used for lo/hi, recorded so a reviewer can tell
    #: how tight the gate is without reading the fitting script.
    lower_percentile: float
    upper_percentile: float
    numeric: dict[str, NumericBound] = Field(default_factory=dict)
    categorical: dict[str, list[str]] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> InputBounds:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class InputFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    kind: FindingKind
    detail: str


class InputGuard:
    """Checks a case's features against sealed training-data bounds.

    The gate is `[observed_min - margin, observed_max + margin]`, where
    `margin = slack * (p_upper - p_lower)`.

    That split of roles is deliberate and was arrived at by being wrong
    first. The obvious design — gate on the percentiles themselves — flags
    values that are *in the training data*: insurance's `deductible` has
    300 as its observed minimum, which sits below p0.1=400 because the 300
    tier is rare, and the guard duly flagged the very first real row of the
    dataset. A guard that rejects values the model provably saw is
    miscalibrated, and no amount of slack tuning fixes the category error.

    So the **boundary** comes from the observed range: we only flag what
    falls outside everything the model was ever shown, which makes false
    positives on in-distribution data impossible by construction rather
    than by tuning. The **percentiles** supply the *scale* — a robust span
    that is not itself inflated by the outliers we are trying to measure
    against, which `observed_max - observed_min` would be.

    What this trades away, stated plainly: a value that is rare but inside
    the observed range is not flagged. An income of 1.17e8 passes because
    one training row had it, even though the model has almost no support
    there. This guard answers "is this input impossible?", not "is this
    input well-supported?" — the latter needs a density estimate, and
    claiming this covers it would be overselling.
    """

    def __init__(self, bounds: InputBounds, slack: float = 0.25):
        if slack < 0:
            raise ValueError("slack must be non-negative")
        self.bounds = bounds
        self.slack = slack

    def check(self, features: dict[str, Any]) -> list[InputFinding]:
        findings: list[InputFinding] = []

        for name, bound in self.bounds.numeric.items():
            raw = features.get(name)
            if _is_missing(raw):
                # A missing value is not a finding: every vertical's
                # preprocessor imputes, and real BFSI data is full of
                # legitimate gaps. Treating absence as an attack would make
                # the guard fire on most genuine cases — measurably so.
                continue
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            value = float(raw)

            # NaN is already excluded above as missing, so reaching here
            # non-finite means ±inf: not a missing-data marker any of these
            # pipelines produce, and so worth reporting.
            if not math.isfinite(value):
                findings.append(
                    InputFinding(
                        feature=name,
                        kind="non_finite",
                        detail=f"{value} is not a finite number",
                    )
                )
                continue

            # Robust scale from the percentile span; boundary from the
            # observed range. See the class docstring for why these come
            # from different places.
            span = bound.hi - bound.lo
            margin = abs(span) * self.slack if span else abs(bound.hi) * self.slack
            low_gate = bound.observed_min - margin
            high_gate = bound.observed_max + margin

            if value < low_gate:
                findings.append(
                    InputFinding(
                        feature=name,
                        kind="below_range",
                        detail=(
                            f"{value:,.4g} is below every value seen in training "
                            f"(min={bound.observed_min:,.4g}, "
                            f"p{self.bounds.lower_percentile:g}={bound.lo:,.4g})"
                        ),
                    )
                )
            elif value > high_gate:
                findings.append(
                    InputFinding(
                        feature=name,
                        kind="above_range",
                        detail=(
                            f"{value:,.4g} is above every value seen in training "
                            f"(max={bound.observed_max:,.4g}, "
                            f"p{self.bounds.upper_percentile:g}={bound.hi:,.4g})"
                        ),
                    )
                )

        for name, categories in self.bounds.categorical.items():
            raw = features.get(name)
            if _is_missing(raw):
                continue
            value = str(raw)
            if value not in categories:
                findings.append(
                    InputFinding(
                        feature=name,
                        kind="unseen_category",
                        detail=(
                            f"{value!r} was never seen in training; the one-hot "
                            f"encoder would silently treat it as no-information "
                            f"rather than raising ({len(categories)} known categories)"
                        ),
                    )
                )

        return findings


def load_guard(artifact_dir: Path, slack: float = 0.25) -> InputGuard | None:
    """Build a guard from an artifact directory, or None if it has no bounds.

    Returns None rather than raising so a vertical trained before this module
    existed still runs — but note what that means: *no bounds file means no
    guard*, silently. The tripwire for that is
    `test_every_vertical_has_fitted_input_bounds`, which fails if any
    vertical's artifacts are missing the file. The check belongs in a test
    rather than here, because failing closed at import time would make a
    half-migrated checkout impossible to work in, while a failing test is
    impossible to ignore for long.
    """
    path = Path(artifact_dir) / BOUNDS_FILENAME
    if not path.exists():
        return None
    return InputGuard(InputBounds.load(path), slack=slack)
