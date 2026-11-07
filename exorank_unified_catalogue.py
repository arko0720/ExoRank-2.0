from pathlib import Path
from io import StringIO
import json
import numpy as np
import pandas as pd
import requests
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models/exorank_xgboost_pipeline.joblib"
SCHEMA_PATH = ROOT / "models/feature_schema.json"

NASA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

def _load_schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

def _load_model():
    return joblib.load(MODEL_PATH)

def fetch_nasa_catalogue(limit=10000, disposition="CANDIDATE", timeout=120):
    limit = int(limit)
    if not 1 <= limit <= 100000:
        raise ValueError("Catalogue limit must be between 1 and 100000.")

    query = f"SELECT TOP {limit} * FROM cumulative"

    if disposition is not None:
        allowed = {"CANDIDATE", "CONFIRMED", "FALSE POSITIVE"}
        if disposition not in allowed:
            raise ValueError("Unsupported NASA disposition.")
        query += f" WHERE koi_disposition = '{disposition}'"

    response = requests.get(
        NASA_TAP,
        params={"query": query, "format": "csv"},
        timeout=timeout,
    )
    response.raise_for_status()

    return pd.read_csv(StringIO(response.text))

def prepare_model_features(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    result = data.copy()
    features = list(_load_schema()["feature_order"])

    if {"koi_steff_err1", "koi_steff_err2"}.issubset(result.columns):
        upper = pd.to_numeric(
            result["koi_steff_err1"], errors="coerce"
        ).abs()
        lower = pd.to_numeric(
            result["koi_steff_err2"], errors="coerce"
        ).abs()
        mean_error = (upper + lower) / 2

        with np.errstate(divide="ignore", invalid="ignore"):
            result["Log_Teff_Error"] = np.where(
                mean_error > 0,
                np.log10(mean_error),
                np.nan,
            )

    for feature in features:
        if feature not in result.columns:
            result[feature] = np.nan
        result[feature] = pd.to_numeric(
            result[feature], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    return result, result[features].copy()

def rank_candidates_with_quality(data, candidates_only=True):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    selected = data.copy()

    if candidates_only:
        if "koi_disposition" not in selected.columns:
            raise ValueError("NASA disposition column missing.")
        selected = selected.loc[
            selected["koi_disposition"].eq("CANDIDATE")
        ].copy()

    if selected.empty:
        result, _ = prepare_model_features(selected)
        result["ExoRank_Score"] = pd.Series(dtype=float)
        result["ExoRank_Rank"] = pd.Series(dtype=int)
        result["ExoRank_Quality"] = pd.Series(dtype=str)
        return result

    result, X = prepare_model_features(selected)

    missing_count = X.isna().sum(axis=1)

    result["ExoRank_Missing_Features"] = missing_count
    result["ExoRank_Input_Complete"] = missing_count.eq(0)
    result["ExoRank_Imputation_Used"] = missing_count.gt(0)

    result["ExoRank_Quality"] = np.select(
        [
            missing_count.eq(0),
            missing_count.between(1, 3),
            missing_count.ge(4),
        ],
        [
            "Complete",
            "Partial",
            "Severely incomplete",
        ],
        default="Severely incomplete",
    )

    model = _load_model()
    scores = np.asarray(
        model.predict_proba(X.to_numpy(dtype=float))[:, 1]
    )

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model scores.")

    result["ExoRank_Score"] = scores
    result = result.sort_values(
        "ExoRank_Score", ascending=False, kind="stable"
    ).reset_index(drop=True)

    result["ExoRank_Rank"] = np.arange(1, len(result) + 1)
    return result

def export_rankings_csv(ranked_data):
    if not isinstance(ranked_data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    return ranked_data.to_csv(
        index=False, float_format="%.17g"
    ).encode("utf-8")
