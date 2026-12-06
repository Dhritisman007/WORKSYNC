"""The RiskModel used by the Analyst Agent at inference time for the credit
card/BNPL vertical. Same shape as the loan/KYC-AML risk models, minus the
categorical-column aggregation step (this vertical has no categoricals)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap

from worksync.core.input_guard import UNRELIABLE_INPUT_BAND, load_guard
from worksync.core.integrity import SealedArtifacts
from worksync.core.schemas.models import CaseRecord, RiskOutput, ShapAttribution
from worksync.verticals.bnpl.adapter import NUMERIC_FEATURES
from worksync.verticals.bnpl.model.train import ARTIFACT_DIR, MODEL_VERSION, confidence_band


class BnplRiskModel:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        # Verify-then-load. `SealedArtifacts.__init__` checks every artifact
        # against the version-controlled manifest and raises IntegrityError
        # *before* anything is unpickled. Unpickling executes code, so the
        # check is worthless unless it happens first.
        artifacts = SealedArtifacts(artifact_dir)
        self.artifacts_digest = artifacts.manifest_digest
        # Out-of-distribution guard, fitted by
        # `python -m worksync.tools.fit_input_bounds`. None if this vertical's
        # artifacts predate the bounds file; a test asserts that never happens.
        self._guard = load_guard(artifact_dir)
        self.preprocessor = artifacts.load("preprocessor.joblib")
        self.base_model = artifacts.load("lgbm_base.joblib")
        self.calibrated_model = artifacts.load("lgbm_calibrated.joblib")
        self._explainer = shap.TreeExplainer(self.base_model)

    def predict(self, case: CaseRecord) -> RiskOutput:
        row = {k: case.features.get(k) for k in NUMERIC_FEATURES}
        X = pd.DataFrame([row])

        Xt = self.preprocessor.transform(X)
        Xt_dense = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)

        probability = float(self.calibrated_model.predict_proba(Xt_dense)[0, 1])
        band = confidence_band(probability)

        # Check the input the model was just handed against the range it was
        # trained on. A finding does not change the probability — the number
        # is what the model says — it changes what we claim to know about it.
        # `UNRELIABLE_INPUT_BAND` is listed in every vertical's
        # `escalate_on_confidence_bands`, so the Manager escalates the case
        # without needing to know this guard exists. Note this band means
        # "the score is uninterpretable", not "the score is weak" — the
        # grey band handles the latter.
        findings = self._guard.check(case.features) if self._guard else []
        if findings:
            band = UNRELIABLE_INPUT_BAND

        shap_values = self._explainer.shap_values(Xt_dense)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        contributions = np.asarray(shap_values).reshape(-1)

        pairs = list(zip(NUMERIC_FEATURES, contributions))
        top = sorted(pairs, key=lambda kv: abs(kv[1]), reverse=True)[:5]
        attributions = [
            ShapAttribution(
                feature=name,
                value=float(case.features.get(name)) if case.features.get(name) is not None else 0.0,
                contribution=round(float(contribution), 5),
            )
            for name, contribution in top
        ]

        return RiskOutput(
            case_id=case.case_id,
            model_name="lightgbm_calibrated",
            model_version=MODEL_VERSION,
            risk_probability=round(probability, 6),
            confidence_band=band,
            top_attributions=attributions,
            input_findings=[f.model_dump() for f in findings],
        )
