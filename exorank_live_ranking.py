from datetime import datetime, timezone
from pathlib import Path
import hashlib

import pandas as pd
import streamlit as st

from exorank_unified_catalogue import (
    fetch_nasa_catalogue,
    rank_candidates_with_quality,
    export_rankings_csv,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models/exorank_xgboost_pipeline.joblib"

@st.cache_data(ttl=3600, show_spinner=False)
def load_live_nasa_ranking():
    catalogue = fetch_nasa_catalogue(
        limit=10000,
        disposition="CANDIDATE",
        timeout=120,
    )
    ranked = rank_candidates_with_quality(
        catalogue,
        candidates_only=True,
    )
    retrieved_at = datetime.now(timezone.utc).isoformat()
    return ranked, retrieved_at

def render_live_nasa():
    st.title("Live NASA Catalogue")

    st.caption(
        "NASA Kepler candidate retrieval and ExoRank "
        "confirmed-class ranking using the frozen XGBoost model."
    )

    st.warning(
        "ExoRank scores are model-generated class similarity "
        "scores, not independent exoplanet confirmations or "
        "verified calibrated probabilities."
    )

    if st.button(
        "Refresh NASA catalogue",
        key="exorank_live_refresh",
    ):
        load_live_nasa_ranking.clear()
        st.rerun()

    try:
        with st.spinner("Retrieving and ranking NASA candidates..."):
            ranked, retrieved_at = load_live_nasa_ranking()
    except Exception as exc:
        st.error(f"NASA catalogue retrieval failed: {exc}")
        return

    if ranked.empty:
        st.info("No NASA candidate records were returned.")
        return

    quality_counts = ranked["ExoRank_Quality"].value_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("NASA candidates", f"{len(ranked):,}")
    c2.metric(
        "Complete",
        f"{quality_counts.get('Complete', 0):,}",
    )
    c3.metric(
        "Partial",
        f"{quality_counts.get('Partial', 0):,}",
    )
    c4.metric(
        "Severely incomplete",
        f"{quality_counts.get('Severely incomplete', 0):,}",
    )

    st.caption(f"NASA retrieval UTC: {retrieved_at}")

    st.divider()
    st.subheader("Candidate ranking explorer")

    quality_options = [
        "Complete",
        "Partial",
        "Severely incomplete",
    ]

    selected_quality = st.multiselect(
        "Data quality",
        options=quality_options,
        default=["Complete"],
        key="exorank_live_quality",
    )

    min_score = st.slider(
        "Minimum confirmed-class score",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
        key="exorank_live_min_score",
    )

    search = st.text_input(
        "Search KOI identifier",
        key="exorank_live_search",
    ).strip().upper()

    filtered = ranked.loc[
        ranked["ExoRank_Quality"].isin(selected_quality)
        & ranked["ExoRank_Score"].ge(min_score)
    ].copy()

    if search:
        filtered = filtered.loc[
            filtered["kepoi_name"].astype(str)
            .str.upper().str.contains(
                search, regex=False, na=False
            )
        ]

    st.caption(
        f"Showing {len(filtered):,} of "
        f"{len(ranked):,} NASA candidates after filtering."
    )

    rows = st.selectbox(
        "Rows to display",
        options=[25, 50, 100, 250, 500, 2000],
        index=2,
        key="exorank_live_rows",
    )

    columns = [
        "ExoRank_Rank",
        "kepoi_name",
        "koi_disposition",
        "ExoRank_Score",
        "ExoRank_Quality",
        "ExoRank_Missing_Features",
    ]

    st.dataframe(
        filtered[columns].head(rows),
        hide_index=True,
        width="stretch",
    )

    st.divider()
    st.subheader("Inspect a candidate")

    if filtered.empty:
        st.info("No candidates match the current filters.")
    else:
        selected = st.selectbox(
            "Select NASA KOI",
            options=filtered["kepoi_name"].astype(str).tolist(),
            key="exorank_live_selected_koi",
        )

        record = filtered.loc[
            filtered["kepoi_name"].astype(str).eq(selected)
        ].iloc[0]

        a, b, c = st.columns(3)

        a.metric("Selected KOI", selected)
        b.metric(
            "Confirmed-class score",
            f"{record['ExoRank_Score']:.6f}",
        )
        c.metric(
            "Global candidate rank",
            int(record["ExoRank_Rank"]),
        )

        st.caption(
            "NASA disposition: "
            f"{record.get('koi_disposition', 'Unknown')}"
        )


        # EXORANK_STAGE_14E92G_LOCAL_SHAP
        st.markdown("#### Explain this candidate with SHAP")
        st.caption(
            "SHAP explains the frozen XGBoost classifier's "
            "raw log-odds output. It does not establish "
            "planetary confirmation or causal relationships."
        )

        if st.button(
            "Explain selected KOI with SHAP",
            key="exorank_live_explain_shap",
        ):
            try:
                import matplotlib.pyplot as plt
                import shap
                from exorank_xai import explain_candidate

                selected_rows = filtered.loc[
                    filtered["kepoi_name"].astype(str) == str(selected)
                ].head(1).copy()

                if len(selected_rows) != 1:
                    raise ValueError(
                        "Unable to identify one selected KOI record."
                    )

                with st.spinner("Calculating SHAP contributions..."):
                    xai_result = explain_candidate(selected_rows)

                st.metric(
                    "Confirmed-class model score",
                    f"{xai_result['score']:.6f}",
                )

                st.caption(
                    "This is an uncalibrated model class score, "
                    "not an independent probability of planetary "
                    "confirmation."
                )

                missing = xai_result["missing_feature_count"]

                if missing:
                    st.warning(
                        f"{missing} of 14 model features were missing "
                        "and imputed using the frozen preprocessing "
                        "pipeline. Interpret these attributions cautiously."
                    )
                else:
                    st.success(
                        "All 14 model features are available."
                    )

                st.caption(
                    "SHAP values are additive in raw log-odds, "
                    "not percentage-point contributions."
                )

                fig = None
                try:
                    shap.plots.waterfall(
                        xai_result["plot_explanation"],
                        max_display=14,
                        show=False,
                    )
                    fig = plt.gcf()
                    fig.set_size_inches(10, 7)
                    st.pyplot(fig, clear_figure=False)
                finally:
                    if fig is not None:
                        plt.close(fig)

                with st.expander(
                    "View numerical SHAP contributions",
                    expanded=False,
                ):
                    st.dataframe(
                        xai_result["feature_contributions"],
                        width="stretch",
                        hide_index=True,
                    )
                    st.caption(
                        "Maximum local reconstruction error: "
                        f"{xai_result['additivity_error']:.3e}"
                    )

            except Exception as exc:
                st.error(
                    "Unable to calculate the SHAP explanation: "
                    f"{exc}"
                )

        if st.button(
            "Open in NASA KOI Search",
            key="exorank_live_open_koi",
        ):
            st.session_state["exorank_selected_koi"] = selected
            st.session_state["exorank_pending_navigation"] = (
                "NASA KOI Search"
            )
            st.rerun()

    st.divider()

    export = filtered.assign(
        NASA_Retrieved_UTC=retrieved_at,
        ExoRank_Model_Version="1.0.0",
        ExoRank_Model_SHA256=hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest(),
    )

    st.download_button(
        "Download filtered NASA ranking",
        data=export_rankings_csv(export),
        file_name="exorank_live_nasa_ranking.csv",
        mime="text/csv",
        key="exorank_live_download",
    )

    st.caption(
        "Data-quality flags describe missing model inputs. "
        "The frozen model imputes missing features; "
        "interpret incomplete-record rankings cautiously."
    )
