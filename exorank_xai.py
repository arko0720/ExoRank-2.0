"""ExoRank 2.0 — post-hoc explanations for the frozen XGBoost model.

SHAP values explain the classifier's raw log-odds output.
They are not causal effects or calibrated confirmation probabilities.
"""

from functools import lru_cache
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import shap

from exorank_unified_catalogue import prepare_model_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models/exorank_xgboost_pipeline.joblib"
SCHEMA_PATH = ROOT / "models/feature_schema.json"

EXPECTED_MODEL_SHA256 = (
    "31ae2a843366ca3e0b9745ba3b0f3455d91dcb81a446658751c95c2938ae8a6f"
)
EXPECTED_SCHEMA_SHA256 = (
    "585b7edb74cd74b6bde6ad00f5a0b859a4750bb244488d9c3346598659f4d2dc"
)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _load_resources():
    if _sha256(MODEL_PATH) != EXPECTED_MODEL_SHA256:
        raise RuntimeError("Frozen model SHA-256 mismatch.")

    if _sha256(SCHEMA_PATH) != EXPECTED_SCHEMA_SHA256:
        raise RuntimeError("Feature schema SHA-256 mismatch.")

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    features = list(schema["feature_order"])

    pipeline = joblib.load(MODEL_PATH)
    imputer = pipeline.named_steps["imputer"]
    classifier = pipeline.named_steps["classifier"]

    if len(features) != 14:
        raise RuntimeError("Unexpected feature count.")

    if list(classifier.classes_) != [0, 1]:
        raise RuntimeError("Unexpected classifier class ordering.")

    explainer = shap.TreeExplainer(
        classifier,
        model_output="raw",
    )

    return pipeline, imputer, classifier, explainer, features


def _prepare(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if data.empty:
        raise ValueError("Cannot explain an empty dataset.")

    _, imputer, _, _, features = _load_resources()
    _, X = prepare_model_features(data)

    if X.columns.tolist() != features:
        raise RuntimeError("Model feature ordering mismatch.")

    missing_counts = X.isna().sum(axis=1).astype(int)
    X_numeric = X.to_numpy(dtype=float)
    X_imputed = imputer.transform(X_numeric)

    if X_imputed.shape != (len(X), len(features)):
        raise RuntimeError("Unexpected imputed feature shape.")

    if not np.isfinite(X_imputed).all():
        raise RuntimeError("Imputation produced non-finite values.")

    return X, X_numeric, X_imputed, missing_counts, features


def explain_candidate(record):
    """Explain one NASA KOI record using raw-log-odds TreeSHAP."""
    if not isinstance(record, pd.DataFrame) or len(record) != 1:
        raise ValueError("Provide exactly one candidate as a DataFrame.")

    pipeline, _, classifier, explainer, _ = _load_resources()

    X, X_numeric, X_imputed, missing_counts, features = _prepare(record)

    score = float(pipeline.predict_proba(X_numeric)[0, 1])
    classifier_score = float(
        classifier.predict_proba(X_imputed)[0, 1]
    )

    if not np.isclose(score, classifier_score, atol=1e-7):
        raise RuntimeError("Pipeline/classifier score mismatch.")

    explanation = explainer(X_imputed)
    values = np.asarray(explanation.values)

    if values.shape != (1, len(features)):
        raise RuntimeError("Unexpected SHAP output shape.")

    baseline = float(
        np.asarray(explanation.base_values).reshape(-1)[0]
    )

    raw_margin = float(
        np.asarray(
            classifier.predict(X_imputed, output_margin=True)
        ).reshape(-1)[0]
    )

    reconstructed = baseline + float(values[0].sum())
    error = abs(raw_margin - reconstructed)

    if not np.isclose(
        raw_margin, reconstructed, atol=1e-4, rtol=1e-4
    ):
        raise RuntimeError("SHAP additivity verification failed.")

    contributions = pd.DataFrame({
        "Feature": features,
        "Observed value": X.iloc[0].to_numpy(),
        "Model input after imputation": X_imputed[0],
        "SHAP log-odds": values[0],
    })

    contributions["Absolute SHAP"] = (
        contributions["SHAP log-odds"].abs()
    )

    contributions = contributions.sort_values(
        "Absolute SHAP", ascending=False
    ).reset_index(drop=True)

    plot_explanation = shap.Explanation(
        values=values[0],
        base_values=baseline,
        data=X_imputed[0],
        feature_names=features,
    )

    return {
        "score": score,
        "baseline_log_odds": baseline,
        "raw_margin": raw_margin,
        "reconstructed_margin": reconstructed,
        "additivity_error": error,
        "missing_feature_count": int(missing_counts.iloc[0]),
        "feature_contributions": contributions,
        "plot_explanation": plot_explanation,
        "model_sha256": EXPECTED_MODEL_SHA256,
    }


def explain_catalogue_sample(
    catalogue,
    sample_size=200,
    random_state=42,
):
    """Descriptive global SHAP analysis of complete-feature records.

    This is not an independent held-out validation analysis.
    """
    if not isinstance(sample_size, int) or not 1 <= sample_size <= 500:
        raise ValueError("sample_size must be an integer from 1 to 500.")

    pipeline, _, classifier, explainer, features = _load_resources()

    X, _, _, missing_counts, _ = _prepare(catalogue)

    complete = X.loc[missing_counts == 0].copy()

    if complete.empty:
        raise ValueError("No complete-feature records available.")

    sample = complete.sample(
        n=min(sample_size, len(complete)),
        random_state=random_state,
    )

    _, numeric, imputed, _, _ = _prepare(sample)

    explanation = explainer(imputed)
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values).reshape(-1)

    if values.shape != (len(sample), len(features)):
        raise RuntimeError("Unexpected global SHAP shape.")

    margins = np.asarray(
        classifier.predict(imputed, output_margin=True)
    ).reshape(-1)

    reconstructed = base_values + values.sum(axis=1)
    errors = np.abs(margins - reconstructed)

    if not np.allclose(
        margins, reconstructed, atol=1e-4, rtol=1e-4
    ):
        raise RuntimeError("Global SHAP additivity failed.")

    importance = pd.DataFrame({
        "Feature": features,
        "Mean absolute SHAP": np.abs(values).mean(axis=0),
        "Mean signed SHAP": values.mean(axis=0),
    }).sort_values(
        "Mean absolute SHAP", ascending=False
    ).reset_index(drop=True)

    plot_explanation = shap.Explanation(
        values=values,
        base_values=base_values,
        data=imputed,
        feature_names=features,
    )

    return {
        "sample_size": len(sample),
        "complete_record_count": len(complete),
        "random_state": random_state,
        "importance": importance,
        "plot_explanation": plot_explanation,
        "max_additivity_error": float(errors.max()),
        "mean_model_score": float(
            pipeline.predict_proba(numeric)[:, 1].mean()
        ),
        "model_sha256": EXPECTED_MODEL_SHA256,
    }
