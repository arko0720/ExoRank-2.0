"""Verified, in-memory enrichment of the research leaderboard."""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from exorank_shap_ui import FEATURES

ROOT = Path(__file__).resolve().parent

@st.cache_data(show_spinner=False)
def _reference():
    path = ROOT / "models/inference_reference.csv"
    return pd.read_csv(path)

def enrich_leaderboard(leaderboard):
    """
    Join original research records to original inference inputs.

    Does not change scores, ranks or source CSV files.
    Raises on missing, duplicated or inconsistent records.
    """
    keys = ["kepoi_name", "kepid"]
    original = leaderboard.copy()
    reference = _reference().copy()

    for frame in (original, reference):
        frame["kepoi_name"] = (
            frame["kepoi_name"].astype("string").str.strip()
        )
        frame["kepid"] = pd.to_numeric(
            frame["kepid"], errors="raise"
        ).astype("Int64")

    assert not original.duplicated(keys).any()
    assert not reference.duplicated(keys).any()

    assert set(FEATURES).issubset(reference.columns)

    missing = [
        feature for feature in FEATURES
        if feature not in original.columns
    ]

    enriched = original.merge(
        reference[keys + FEATURES],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
        suffixes=("_leaderboard", "_reference"),
        sort=False,
    )

    assert len(enriched) == len(original)
    assert enriched["_merge"].eq("both").all()

    result = original.copy()

    # Verify all pre-existing model inputs before enrichment.
    for feature in FEATURES:
        reference_column = (
            feature + "_reference"
            if feature + "_reference" in enriched.columns
            else feature
        )

        reference_values = pd.to_numeric(
            enriched[reference_column],
            errors="coerce",
        ).to_numpy(dtype=float)

        if feature in original.columns:
            original_values = pd.to_numeric(
                original[feature], errors="coerce"
            ).to_numpy(dtype=float)

            assert np.isclose(
                original_values,
                reference_values,
                rtol=1e-6,
                atol=1e-8,
                equal_nan=True,
            ).all(), f"Feature mismatch: {feature}"

        else:
            result[feature] = reference_values

    feature_matrix = result[FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    assert np.isfinite(
        feature_matrix.to_numpy(dtype=float)
    ).all(), "Incomplete or nonfinite recovered features."

    assert result["kepoi_name"].astype(str).tolist() == (
        original["kepoi_name"].astype(str).tolist()
    )

    for column in [
        "Rank", "Confirmed_Class_Score",
        "Predicted_Class", "Score_Margin_From_Threshold",
        "Score_Percentile",
    ]:
        if column in original.columns:
            assert result[column].equals(original[column])

    return result
