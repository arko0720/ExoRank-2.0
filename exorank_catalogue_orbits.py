
"""ExoRank catalogue-to-orbit connector.

Uses the existing ExoRank candidate leaderboard.

Scientific limitations:
- KOI records are not necessarily confirmed planets.
- Eccentricity is unavailable in this leaderboard.
- Orbital sizes are relative rendering coordinates, not measured AU.
- Initial orbital phases are illustrative.
- Deployment-model scores are not independent validation results.
"""

import math
import pandas as pd
import streamlit as st

from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEADERBOARD = (
    ROOT / "ranking_results" / "exorank_candidate_leaderboard.csv"
)

COLORS = [
    "#67d9ff",
    "#ffbd59",
    "#a99aff",
    "#79e3ae",
    "#ff7896",
    "#f3d46b",
    "#83b6ff"
]

REQUIRED_COLUMNS = [
    "kepoi_name",
    "kepid",
    "koi_period",
    "koi_time0bk",
    "koi_prad",
    "koi_srad",
    "Confirmed_Class_Score",
    "Predicted_Class",
    "Rank"
]


@st.cache_data(show_spinner=False)
def load_catalogue():
    df = pd.read_csv(LEADERBOARD)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required catalogue columns: {missing}"
        )

    df = df.copy()

    df["kepid"] = pd.to_numeric(
        df["kepid"], errors="raise"
    ).astype("int64")

    df["koi_period"] = pd.to_numeric(
        df["koi_period"], errors="coerce"
    )

    df["koi_prad"] = pd.to_numeric(
        df["koi_prad"], errors="coerce"
    )

    df["Confirmed_Class_Score"] = pd.to_numeric(
        df["Confirmed_Class_Score"], errors="coerce"
    )

    if df["kepoi_name"].duplicated().any():
        raise ValueError("Duplicate KOI identifiers detected.")

    return df


def host_summary(df):
    grouped = (
        df.groupby("kepid", as_index=False)
        .agg(
            koi_count=("kepoi_name", "count"),
            best_rank=("Rank", "min"),
            max_model_score=("Confirmed_Class_Score", "max")
        )
    )

    return grouped.sort_values(
        ["koi_count", "best_rank"],
        ascending=[False, True]
    ).reset_index(drop=True)


def find_koi(identifier, df=None):
    if df is None:
        df = load_catalogue()

    identifier = str(identifier).strip().upper()

    matches = df[
        df["kepoi_name"].astype(str).str.upper() == identifier
    ]

    if matches.empty:
        raise LookupError(
            f"KOI {identifier} is not in the ExoRank leaderboard."
        )

    return matches.iloc[0].to_dict()


def find_host(kepid, df=None):
    if df is None:
        df = load_catalogue()

    host_id = int(kepid)

    records = df[df["kepid"] == host_id].copy()

    if records.empty:
        raise LookupError(
            f"Host {host_id} is not in the ExoRank leaderboard."
        )

    return records.sort_values(
        ["koi_period", "kepoi_name"]
    ).reset_index(drop=True)


def build_orbital_system(kepid, df=None):
    """Prepare a host's KOIs for illustrative Keplerian animation."""

    records = find_host(kepid, df=df)

    valid = records[
        records["koi_period"].notna()
        & (records["koi_period"] > 0)
    ].copy()

    if valid.empty:
        raise ValueError(
            "No valid orbital periods for the selected host."
        )

    # Relative Keplerian scale:
    # For a shared stellar host, a is proportional to P^(2/3).
    # The common multiplicative constant is omitted.
    relative_a = valid["koi_period"].to_numpy(
        dtype=float
    ) ** (2.0 / 3.0)

    # Normalise to fit the existing canvas.
    max_a = float(relative_a.max())

    planets = []

    for i, (_, row) in enumerate(valid.iterrows()):

        period = float(row["koi_period"])
        radius_earth = float(row["koi_prad"])

        planets.append({
            "name": str(row["kepoi_name"]),
            "period": period,
            "a": float(
                0.28 * relative_a[i] / max_a
            ),
            "e": 0.0,
            "radius": float(
                max(4.0, min(10.0, 4.0 + radius_earth * 0.65))
            ),
            "color": COLORS[i % len(COLORS)]
        })

    metadata = valid[
        [
            "kepoi_name",
            "kepid",
            "Rank",
            "koi_period",
            "koi_time0bk",
            "koi_prad",
            "koi_srad",
            "Confirmed_Class_Score",
            "Predicted_Class"
        ]
    ].copy()

    return {
        "name": f"Kepler host {int(kepid)}",
        "kepid": int(kepid),
        "planets": planets,
        "metadata": metadata,
        "source": "ExoRank 5,206-KOI candidate leaderboard",
        "note": (
            "This is a catalogue-driven Keplerian illustration of "
            "KOI transit signals, not a reconstruction of observed "
            "planetary positions. Orbital eccentricities are assumed "
            "zero and orbital distances are relative display scales. "
            "Catalogue KOIs are not necessarily confirmed planets."
        ),
        "assumptions": [
            "All eccentricities are assumed zero for visualisation.",
            "Orbital sizes are relative P^(2/3) display scales, not AU.",
            "Initial orbital phases are illustrative.",
            "Planet marker sizes are not physically to scale.",
            "KOIs may be false positives; animated objects are "
            "catalogue signals, not necessarily confirmed planets.",
            "Model scores come from the full-cohort deployment pipeline "
            "and are not out-of-fold validation predictions."
        ]
    }
