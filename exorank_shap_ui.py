
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from exorank_unified_catalogue import prepare_model_features


FEATURES = [
    "koi_period",
    "koi_time0bk",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
    "koi_kepmag",
    "Log_Teff_Error",
]


def _eligible(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    _, X = prepare_model_features(data)

    if X.columns.tolist() != FEATURES:
        raise RuntimeError("Unexpected model feature ordering.")

    return X.notna().all(axis=1).to_numpy(dtype=bool)


def render_local_shap(data, selected_index, namespace):
    """Explain one original record, preserving its exact row identity."""
    import matplotlib.pyplot as plt
    import shap

    from exorank_xai import explain_candidate

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a DataFrame.")

    if not 0 <= selected_index < len(data):
        raise IndexError("Invalid selected record position.")

    record = data.iloc[[selected_index]].copy()

    st.markdown("#### Local SHAP explanation")
    st.caption(
        "Frozen XGBoost model; raw-log-odds TreeSHAP. "
        "Attributions describe the classifier, not causal "
        "effects or independent planetary confirmation."
    )

    if st.button(
        "Explain selected object with SHAP",
        key=f"{namespace}_local_shap",
    ):
        try:
            with st.spinner("Calculating local SHAP..."):
                result = explain_candidate(record)

            st.metric(
                "Frozen model confirmed-class score",
                f"{result['score']:.6f}",
            )

            missing = result["missing_feature_count"]

            if missing:
                st.warning(
                    f"{missing} of 14 features were missing "
                    "and imputed by the frozen pipeline."
                )
            else:
                st.success("All 14 model features are available.")

            st.caption(
                "SHAP contributions are in raw log-odds, "
                "not percentage points. The classifier score "
                "is uncalibrated."
            )

            fig = None
            try:
                shap.plots.waterfall(
                    result["plot_explanation"],
                    max_display=14,
                    show=False,
                )
                fig = plt.gcf()
                fig.set_size_inches(10, 7)
                st.pyplot(fig, clear_figure=False)
            finally:
                if fig is not None:
                    plt.close(fig)

            with st.expander("Numerical SHAP contributions"):
                st.dataframe(
                    result["feature_contributions"],
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Additivity error: "
                    f"{result['additivity_error']:.3e}"
                )

        except Exception as exc:
            st.error(f"SHAP explanation unavailable: {exc}")


def render_experimental_ranking(
    data,
    namespace,
    max_records=25,
):
    """Persistent, exploratory attribution ranking."""
    import hashlib
    from exorank_xai import explain_candidate

    st.markdown("#### Experimental SHAP-aware ranking")
    st.caption(
        "Exploratory model-attribution comparison, not an "
        "independently validated exoplanet discovery ranking. "
        "SHAP values are in raw log-odds."
    )

    if not isinstance(data, pd.DataFrame) or data.empty:
        st.info("No records available.")
        return

    eligible = _eligible(data)
    positions = np.flatnonzero(eligible)

    st.caption(
        f"{len(positions):,} / {len(data):,} records "
        "have all 14 required model features."
    )

    if len(positions) < 2:
        st.info("At least two complete records are required.")
        return

    positions = positions[:max_records]

    st.caption(
        f"Analysis scope: first {len(positions)} eligible "
        "records in the current dataset order."
    )

    sample = data.iloc[positions].copy()
    _, feature_matrix = prepare_model_features(sample)

    # Tie session-state results to the actual input sample.
    fingerprints = pd.util.hash_pandas_object(
        feature_matrix,
        index=False,
    ).to_numpy(dtype="uint64")

    identifiers = (
        sample["kepoi_name"].astype(str).tolist()
        if "kepoi_name" in sample.columns
        else [str(x) for x in positions]
    )

    signature = hashlib.sha256(
        fingerprints.tobytes()
        + "|".join(identifiers).encode("utf-8")
    ).hexdigest()

    state_key = f"{namespace}_shap_comparison"
    signature_key = f"{namespace}_shap_signature"

    if st.session_state.get(signature_key) != signature:
        st.session_state.pop(state_key, None)
        st.session_state[signature_key] = signature

    if st.button(
        "Generate experimental SHAP ranking",
        key=f"{namespace}_shap_rank",
    ):
        records = []

        try:
            with st.spinner(
                "Computing frozen-model SHAP attributions..."
            ):
                for position in positions:
                    row = data.iloc[[int(position)]].copy()
                    explanation = explain_candidate(row)

                    values = np.asarray(
                        explanation["plot_explanation"].values,
                        dtype=float,
                    ).reshape(-1)

                    if len(values) != len(FEATURES):
                        raise ValueError(
                            "Unexpected SHAP feature count."
                        )

                    if not np.isfinite(values).all():
                        raise ValueError(
                            "Nonfinite SHAP contributions."
                        )

                    if explanation["additivity_error"] > 1e-3:
                        raise ValueError(
                            "SHAP additivity validation failed."
                        )

                    identifier = (
                        str(row.iloc[0]["kepoi_name"])
                        if "kepoi_name" in row.columns
                        else f"Record {int(position)+1}"
                    )

                    records.append({
                        "Object": identifier,
                        "Source row": int(position) + 1,
                        "Model score": float(
                            explanation["score"]
                        ),
                        "Positive SHAP total": float(
                            np.maximum(values, 0).sum()
                        ),
                        "Negative SHAP magnitude": float(
                            np.maximum(-values, 0).sum()
                        ),
                        "Net SHAP": float(values.sum()),
                    })

            comparison = pd.DataFrame(records)

            comparison["Model rank"] = (
                comparison["Model score"]
                .rank(method="min", ascending=False)
                .astype(int)
            )
            comparison["Positive attribution rank"] = (
                comparison["Positive SHAP total"]
                .rank(method="min", ascending=False)
                .astype(int)
            )
            comparison["Negative attribution rank"] = (
                comparison["Negative SHAP magnitude"]
                .rank(method="min", ascending=False)
                .astype(int)
            )

            st.session_state[state_key] = comparison

        except Exception as exc:
            st.session_state.pop(state_key, None)
            st.error(
                f"Experimental ranking unavailable: {exc}"
            )
            return

    comparison = st.session_state.get(state_key)

    if comparison is None:
        st.info(
            "Generate the attribution comparison to inspect "
            "alternative descriptive rankings."
        )
        return

    mode = st.selectbox(
        "Experimental ranking view",
        [
            "Model score",
            "Positive SHAP total",
            "Negative SHAP magnitude",
        ],
        key=f"{namespace}_shap_rank_mode",
    )

    st.dataframe(
        comparison.sort_values(
            mode,
            ascending=False,
            kind="stable",
        ),
        hide_index=True,
        width="stretch",
    )

    st.download_button(
        "Download SHAP ranking comparison",
        comparison.to_csv(index=False),
        file_name="exorank_shap_ranking.csv",
        mime="text/csv",
        key=f"{namespace}_shap_rank_download",
    )

    st.caption(
        "These ranks apply only to the displayed sample. "
        "Signed SHAP totals reproduce model-margin ordering "
        "for a shared baseline; separate positive and "
        "negative totals are descriptive attribution views."
    )
