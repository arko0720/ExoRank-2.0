# EXORANK_STAGE_6C3B
# Candidate Ranking & Validation

from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent

LEADERBOARD = (
    ROOT / "ranking_results"
    / "exorank_candidate_leaderboard.csv"
)

METADATA = ROOT / "models" / "model_metadata.json"


@st.cache_data(show_spinner=False)
def load_ranking():
    df = pd.read_csv(LEADERBOARD)

    with METADATA.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    required = [
        "Rank",
        "kepoi_name",
        "Confirmed_Class_Score",
        "Predicted_Class"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing ranking fields: {missing}"
        )

    if df["kepoi_name"].duplicated().any():
        raise ValueError("Duplicate KOI identifiers.")

    if not df["Confirmed_Class_Score"].between(0, 1).all():
        raise ValueError("Invalid model scores.")

    return df.sort_values("Rank"), metadata


def render():

    st.title("Candidate Ranking & Validation")

    st.caption(
        "ExoRank | XGBoost confirmed-class ranking "
        "| NASA Kepler DR25 research cohort"
    )

    df, metadata = load_ranking()

    metrics = metadata.get("research_oof_metrics", {})

    st.markdown("### Research model performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("KOIs ranked", f"{len(df):,}")

    roc = metrics.get("roc_auc")
    ap = metrics.get("average_precision")
    brier = metrics.get("brier_score")

    c2.metric(
        "OOF ROC-AUC",
        f"{roc:.4f}" if roc is not None else "N/A"
    )

    c3.metric(
        "OOF average precision",
        f"{ap:.4f}" if ap is not None else "N/A"
    )

    c4.metric(
        "OOF Brier score",
        f"{brier:.4f}" if brier is not None else "N/A"
    )

    st.caption(
        "Research metrics are from host-disjoint "
        "out-of-fold evaluation. The ranking below "
        "uses the final full-cohort deployment model."
    )

    st.divider()

    # --------------------------------------------------------
    # RANKING CONTROLS
    # --------------------------------------------------------

    st.markdown("### Exoplanet candidate leaderboard")

    search_col, threshold_col, count_col = st.columns(
        [2.0, 1.2, 1.0]
    )

    with search_col:
        query = st.text_input(
            "Search KOI identifier",
            placeholder="e.g. K00752.01",
            key="ranking_search"
        ).strip().upper()

    with threshold_col:
        minimum_score = st.slider(
            "Minimum model score",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.01,
            key="ranking_minimum_score"
        )

    with count_col:
        display_count = st.selectbox(
            "Rows to display",
            [25, 50, 100, 250, 500],
            index=2,
            key="ranking_display_count"
        )

    filtered = df[
        df["Confirmed_Class_Score"] >= minimum_score
    ].copy()

    if query:
        filtered = filtered[
            filtered["kepoi_name"]
            .astype(str)
            .str.upper()
            .str.contains(query, regex=False)
        ]

    st.caption(
        f"{len(filtered):,} matching objects "
        f"out of {len(df):,} ranked KOIs"
    )

    display_columns = [
        "Rank",
        "kepoi_name",
        "Confirmed_Class_Score",
        "Predicted_Class",
        "koi_period",
        "koi_prad",
        "koi_depth"
    ]

    display_columns = [
        c for c in display_columns
        if c in filtered.columns
    ]

    st.dataframe(
        filtered[display_columns].head(display_count),
        hide_index=True,
        width="stretch",
        column_config={
            "kepoi_name": st.column_config.TextColumn(
                "KOI ID", width="small"
            ),
            "Predicted_Class": st.column_config.TextColumn(
                "Predicted class", width="medium"
            ),
            "Rank": st.column_config.NumberColumn(
                "Rank",
                format="%d"
            ),
            "Confirmed_Class_Score":
                st.column_config.NumberColumn(
                    "Model score",
                    format="%.6f"
                ),
            "koi_period":
                st.column_config.NumberColumn(
                    "Period (days)",
                    format="%.4f"
                ),
            "koi_prad":
                st.column_config.NumberColumn(
                    "Radius (R⊕)",
                    format="%.3f"
                ),
            "koi_depth":
                st.column_config.NumberColumn(
                    "Transit depth (ppm)",
                    format="%.2f"
                )
        }
    )

    st.download_button(
        "Download filtered leaderboard",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="exorank_filtered_leaderboard.csv",
        mime="text/csv",
        key="ranking_download"
    )

    st.divider()

    # --------------------------------------------------------
    # MODEL SCORE DISTRIBUTION
    # --------------------------------------------------------

    st.markdown("### Model score distribution")

    histogram, edges = np.histogram(
        df["Confirmed_Class_Score"].to_numpy(),
        bins=np.linspace(0.0, 1.0, 21)
    )

    histogram_df = pd.DataFrame({
        "Score interval": [
            f"{edges[i]:.2f}–{edges[i+1]:.2f}"
            for i in range(len(histogram))
        ],
        "Number of KOIs": histogram
    })

    st.bar_chart(
        histogram_df.set_index("Score interval"),
        y="Number of KOIs",
        width="stretch"
    )

    st.caption(
        "Distribution of deployed confirmed-class scores "
        "on the 5,206-row training cohort. "
        "This is not a held-out calibration curve."
    )

    st.divider()

    # --------------------------------------------------------
    # INDIVIDUAL CANDIDATE ANALYSIS
    # --------------------------------------------------------

    st.markdown("### Individual KOI analysis")

    koi_options = df["kepoi_name"].astype(str).tolist()

    default_index = (
        koi_options.index("K00752.01")
        if "K00752.01" in koi_options
        else 0
    )

    selected_koi = st.selectbox(
        "Select a Kepler Object of Interest",
        options=koi_options,
        index=default_index,
        key="ranking_selected_koi"
    )

    record = df.loc[
        df["kepoi_name"] == selected_koi
    ].iloc[0]

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Global rank",
        f"{int(record['Rank']):,} / {len(df):,}"
    )

    r2.metric(
        "Confirmed-class score",
        f"{record['Confirmed_Class_Score']:.6f}"
    )

    predicted_class = str(record["Predicted_Class"])

    if predicted_class.startswith("CONFIRMED"):
        short_class = "CONFIRMED"
    elif predicted_class.startswith("FALSE POSITIVE"):
        short_class = "FALSE POSITIVE"
    else:
        short_class = predicted_class

    r3.metric(
        "Model classification",
        short_class,
        help=f"Full model classification: {predicted_class}"
    )

    st.progress(
        float(
            np.clip(
                record["Confirmed_Class_Score"],
                0.0,
                1.0
            )
        )
    )

    st.caption(
        "Score reflects the model's learned "
        "CONFIRMED-versus-FALSE POSITIVE classification. "
        "It is not an independent confirmation or "
        "a habitability probability."
    )


    # EXORANK_STAGE_14E93I_VERIFIED_RANKING_SHAP
    st.markdown("### Explain this KOI with SHAP")

    from exorank_ranking_features import enrich_leaderboard
    from exorank_shap_ui import (
        render_local_shap,
        render_experimental_ranking,
    )

    try:
        shap_leaderboard = enrich_leaderboard(df)

        st.caption(
            "SHAP inputs are recovered from the original "
            "inference reference using both KOI and Kepler IDs. "
            "Original model scores and ranks remain unchanged."
        )

        selected_rows = shap_leaderboard.loc[
            shap_leaderboard["kepoi_name"].astype(str).eq(
                str(selected_koi)
            )
        ].copy()

        if len(selected_rows) == 1:
            render_local_shap(
                selected_rows.reset_index(drop=True),
                0,
                "exorank_research_ranking",
            )
        else:
            st.warning(
                "The selected KOI could not be identified uniquely."
            )

        with st.expander(
            "Experimental SHAP-aware leaderboard comparison",
            expanded=False,
        ):
            render_experimental_ranking(
                shap_leaderboard,
                "exorank_research_ranking",
                max_records=25,
            )

    except Exception as exc:
        st.error(
            "Verified research SHAP feature recovery "
            f"is unavailable: {exc}"
        )

    physical = {
        "Orbital period (days)": "koi_period",
        "Transit epoch (BKJD)": "koi_time0bk",
        "Impact parameter": "koi_impact",
        "Transit duration (hours)": "koi_duration",
        "Transit depth (ppm)": "koi_depth",
        "Planet radius (Earth radii)": "koi_prad",
        "Equilibrium temperature (K)": "koi_teq",
        "Insolation (Earth units)": "koi_insol",
        "Transit signal-to-noise": "koi_model_snr",
        "Stellar temperature (K)": "koi_steff",
        "Stellar radius (solar radii)": "koi_srad"
    }

    rows = []

    for label, column in physical.items():
        if column in record.index:
            value = record[column]
            if pd.notna(value):
                rows.append({
                    "Physical parameter": label,
                    "Catalogue value": value
                })

    if rows:
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch"
        )

    st.info(
        f"To investigate {selected_koi} geometrically, "
        "open Orbital Observatory in the sidebar and "
        f"load {selected_koi} from the NASA catalogue."
    )

    st.divider()

    # --------------------------------------------------------
    # SCIENTIFIC VALIDATION AND LIMITATIONS
    # --------------------------------------------------------

    st.markdown("### Scientific validation")

    with st.expander(
        "Research evaluation and deployment limitations",
        expanded=True
    ):

        st.markdown(
            """
            **Research validation**

            - Host-disjoint out-of-fold evaluation
            - ROC-AUC and average precision from the
              original research notebook
            - Brier score and log loss from the
              original evaluation

            **Deployment consistency**

            - Saved XGBoost pipeline
            - Identical 14-feature schema
            - Predictions checked against the
              saved inference reference

            **Important limitations**

            - Rankings use the final model fitted
              on the full research cohort.
            - These rankings do not constitute
              independent test-set validation.
            - NASA disposition is not inferred
              from the model score.
            - Ranking is not a measure of habitability.
            - Astronomical consistency must be
              evaluated separately.
            """
        )

    # Research evaluation follows the deployment limitations.
    from exorank_validation import render_validation
    render_validation()

    st.caption(
        "ExoRank — Scientific candidate ranking "
        "and model transparency."
    )

# EXORANK_STAGE_6C4L_UI_REFINEMENT
