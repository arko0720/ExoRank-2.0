
from pathlib import Path
from io import StringIO
import json
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import joblib

st.set_page_config(
    page_title="ExoRank | Exoplanet Intelligence",
    page_icon="🪐",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"

NASA_TAP = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
)

@st.cache_resource
def load_model():

    model = joblib.load(
        MODEL_DIR / "exorank_xgboost_pipeline.joblib"
    )

    schema = json.loads(
        (MODEL_DIR / "feature_schema.json").read_text()
    )

    metadata = json.loads(
        (MODEL_DIR / "model_metadata.json").read_text()
    )

    return model, schema, metadata


model, schema, metadata = load_model()

FEATURES = schema["feature_order"]

st.markdown("""
<style>

/* ==========================================================
   EXORANK 2.0 — ASTRONOMICAL RESEARCH INTERFACE
   ========================================================== */

:root {
    --exo-background: #050a19;
    --exo-panel: rgba(12, 23, 48, 0.88);
    --exo-panel-light: rgba(19, 35, 67, 0.86);
    --exo-border: rgba(111, 167, 255, 0.20);
    --exo-text: #edf5ff;
    --exo-muted: #a6b9d6;
    --exo-blue: #71caff;
    --exo-purple: #9c88ff;
}

/* ==========================================================
   1. STARFIELD AND NEBULA BACKGROUND
   ========================================================== */

[data-testid="stAppViewContainer"] {

    background-color: #050a19 !important;

    background-image:

        /* Violet nebula */
        radial-gradient(
            ellipse at 82% 14%,
            rgba(103, 70, 185, 0.25) 0%,
            rgba(50, 42, 113, 0.10) 32%,
            transparent 60%
        ),

        /* Blue nebula */
        radial-gradient(
            ellipse at 18% 76%,
            rgba(26, 99, 174, 0.20) 0%,
            rgba(16, 59, 111, 0.08) 36%,
            transparent 65%
        ),

        /* Large stars */
        radial-gradient(
            circle at 12% 18%,
            rgba(255,255,255,0.90) 0 1px,
            transparent 1.7px
        ),

        radial-gradient(
            circle at 68% 34%,
            rgba(200,225,255,0.85) 0 1px,
            transparent 1.7px
        ),

        /* Medium stars */
        radial-gradient(
            circle at 34% 62%,
            rgba(255,255,255,0.72) 0 0.8px,
            transparent 1.4px
        ),

        radial-gradient(
            circle at 84% 81%,
            rgba(190,215,255,0.72) 0 0.8px,
            transparent 1.4px
        ),

        /* Small stars */
        radial-gradient(
            circle at 52% 24%,
            rgba(255,255,255,0.60) 0 0.6px,
            transparent 1.2px
        ),

        radial-gradient(
            circle at 25% 86%,
            rgba(210,225,255,0.55) 0 0.6px,
            transparent 1.2px
        );

    background-size:
        cover,
        cover,
        260px 260px,
        350px 350px,
        190px 190px,
        290px 290px,
        170px 170px,
        240px 240px;

    background-repeat: repeat;

    background-attachment: fixed;

    color: var(--exo-text);
}

/* Ensure Streamlit's main content does not hide stars */

[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: transparent !important;
}

/* ==========================================================
   2. SIDEBAR
   ========================================================== */

[data-testid="stSidebar"] {

    background:
        linear-gradient(
            165deg,
            rgba(7, 16, 37, 0.98),
            rgba(12, 22, 49, 0.98)
        ) !important;

    border-right: 1px solid var(--exo-border);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--exo-text) !important;
}

/* Sidebar radio navigation */

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 5px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 7px 9px;
    border-radius: 9px;
    transition: background 0.2s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(82, 132, 218, 0.12);
}

/* ==========================================================
   3. TYPOGRAPHY
   ========================================================== */

h1, h2, h3 {
    color: var(--exo-text) !important;
    letter-spacing: -0.025em;
}

h1 {
    font-weight: 750 !important;
}

h2 {
    font-weight: 700 !important;
}

p, li {
    line-height: 1.65;
}

/* ==========================================================
   4. METRIC CARDS
   ========================================================== */

[data-testid="stMetric"] {

    background: var(--exo-panel);

    border: 1px solid var(--exo-border);

    border-radius: 14px;

    padding: 17px 20px;

    box-shadow:
        0 8px 28px rgba(0,0,0,0.18),
        inset 0 1px 0 rgba(255,255,255,0.04);
}

[data-testid="stMetricValue"] {
    color: var(--exo-text) !important;
}

[data-testid="stMetricLabel"] {
    color: var(--exo-muted) !important;
}

/* ==========================================================
   5. SCIENTIFIC DATA TABLES
   ========================================================== */

[data-testid="stDataFrame"] {

    border: 1px solid var(--exo-border);

    border-radius: 12px;

    overflow: hidden;

    box-shadow: 0 6px 20px rgba(0,0,0,0.12);
}

/* ==========================================================
   6. INPUT FIELDS
   ========================================================== */

[data-baseweb="select"] > div,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {

    background: rgba(16, 29, 57, 0.95) !important;

    border-color: var(--exo-border) !important;

    border-radius: 10px !important;

    color: var(--exo-text) !important;
}

/* ==========================================================
   7. BUTTONS
   ========================================================== */

.stButton > button[kind="primary"] {

    background:
        linear-gradient(
            110deg,
            #258cdb,
            #6859df
        ) !important;

    color: #ffffff !important;

    border: 1px solid rgba(175,210,255,0.30);

    border-radius: 10px;

    box-shadow:
        0 4px 18px rgba(65,102,235,0.20);
}

.stButton > button:hover {
    border-color: rgba(135,205,255,0.65);
}

/* ==========================================================
   8. EXPANDERS
   ========================================================== */

[data-testid="stExpander"] {

    background: rgba(12, 22, 45, 0.85);

    border: 1px solid var(--exo-border);

    border-radius: 12px;
}

/* ==========================================================
   9. CAPTIONS
   ========================================================== */

[data-testid="stCaptionContainer"] {
    color: var(--exo-muted) !important;
}

/* ==========================================================
   10. MOBILE RESPONSIVENESS
   ========================================================== */

@media (max-width: 768px) {

    [data-testid="stMetric"] {
        padding: 12px;
    }

    h1 {
        font-size: 1.9rem !important;
    }

    [data-testid="stSidebar"] {
        border-right: none;
    }
}

</style>
""", unsafe_allow_html=True)


# ======================================================================
# IDENTIFIER NORMALISATION
# ======================================================================

def normalise_koi(value):

    value = str(value).strip().upper()

    match = re.fullmatch(
        r"K?(\d{1,5})\.(\d{2})",
        value
    )

    if not match:
        raise ValueError(
            "Use a valid KOI identifier, e.g. K00752.01"
        )

    return f"K{int(match.group(1)):05d}.{match.group(2)}"


# ======================================================================
# NASA DATA RETRIEVAL
# ======================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_koi(identifier):

    identifier = normalise_koi(identifier)

    query = (
        "select * from cumulative "
        f"where kepoi_name='{identifier}'"
    )

    response = requests.get(
        NASA_TAP,
        params={"query": query, "format": "csv"},
        timeout=60
    )

    response.raise_for_status()

    data = pd.read_csv(StringIO(response.text))

    if data.empty:
        raise LookupError(
            f"No NASA KOI record found for {identifier}"
        )

    return data


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_catalogue(limit):

    limit = int(limit)

    if not 1 <= limit <= 3000:
        raise ValueError("Invalid catalogue limit")

    query = (
        f"select top {limit} * from cumulative "
        "order by kepoi_name"
    )

    response = requests.get(
        NASA_TAP,
        params={"query": query, "format": "csv"},
        timeout=90
    )

    response.raise_for_status()

    return pd.read_csv(StringIO(response.text))


# ======================================================================
# PREPROCESSING + MODEL INFERENCE
# ======================================================================

def prepare_features(data):

    result = data.copy()

    if {
        "koi_steff_err1",
        "koi_steff_err2"
    }.issubset(result.columns):

        upper = pd.to_numeric(
            result["koi_steff_err1"],
            errors="coerce"
        ).abs()

        lower = pd.to_numeric(
            result["koi_steff_err2"],
            errors="coerce"
        ).abs()

        average_error = (upper + lower) / 2

        with np.errstate(divide="ignore", invalid="ignore"):
            result["Log_Teff_Error"] = np.where(
                average_error > 0,
                np.log10(average_error),
                np.nan
            )

    missing = [
        feature for feature in FEATURES
        if feature not in result.columns
    ]

    for feature in missing:
        result[feature] = np.nan

    for feature in FEATURES:
        result[feature] = pd.to_numeric(
            result[feature],
            errors="coerce"
        )

    feature_values = result[FEATURES].to_numpy(dtype=float)

    valid = np.isfinite(feature_values).all(axis=1)

    result["ExoRank_Input_Complete"] = valid

    return result, valid, missing


def run_exorank(data):

    result, valid, missing = prepare_features(data)

    result["ExoRank_Confirmed_Score"] = np.nan
    result["ExoRank_Class"] = "Not scored"
    result["ExoRank_Rank"] = np.nan
    result["ExoRank_Status"] = "Incomplete input"

    if valid.any():

        X = result.loc[
            valid, FEATURES
        ].to_numpy(dtype=float)

        probabilities = model.predict_proba(X)[:, 1]

        result.loc[
            valid, "ExoRank_Confirmed_Score"
        ] = probabilities

        classes = np.where(
            probabilities >= 0.5,
            "Confirmed-like",
            "False-positive-like"
        )

        result.loc[
            valid, "ExoRank_Class"
        ] = classes

        result.loc[
            valid, "ExoRank_Status"
        ] = "Model scored"

        ranks = (
            result.loc[valid, "ExoRank_Confirmed_Score"]
            .rank(method="min", ascending=False)
        )

        result.loc[
            valid, "ExoRank_Rank"
        ] = ranks

    return result, missing


# ======================================================================
# RESULTS
# ======================================================================


# ======================================================================
# EXORANK — SCIENTIFIC PRESENTATION LAYER
# ======================================================================

ASTRO_LABELS = {
    "koi_period": ("Orbital period", "days"),
    "koi_time0bk": ("Transit epoch", "BKJD"),
    "koi_impact": ("Impact parameter", ""),
    "koi_duration": ("Transit duration", "hours"),
    "koi_depth": ("Transit depth", "ppm"),
    "koi_prad": ("Planetary radius", "Earth radii"),
    "koi_teq": ("Equilibrium temperature", "K"),
    "koi_insol": ("Stellar insolation", "Earth flux"),
    "koi_model_snr": ("Transit model SNR", ""),
    "koi_steff": ("Stellar effective temperature", "K"),
    "koi_slogg": ("Stellar surface gravity", "log10(cm/s²)"),
    "koi_srad": ("Stellar radius", "Solar radii"),
    "koi_kepmag": ("Kepler magnitude", "mag"),
    "Log_Teff_Error": (
        "Log10 stellar temperature uncertainty",
        "log10(K)"
    )
}


def format_astronomical_value(value):

    if pd.isna(value):
        return "Unavailable"

    try:
        number = float(value)
    except (ValueError, TypeError):
        return str(value)

    if not np.isfinite(number):
        return "Unavailable"

    if abs(number) >= 1000:
        return f"{number:,.3f}"

    if abs(number) >= 1:
        return f"{number:.4f}"

    return f"{number:.6f}"


def show_score_gauge(score, identifier):

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(score),
            number={
                "valueformat": ".4f",
                "font": {"size": 42}
            },
            title={
                "text": (
                    f"{identifier}<br>"
                    "<span style='font-size:14px'>"
                    "Confirmed-class model score"
                    "</span>"
                )
            },
            gauge={
                "axis": {
                    "range": [0, 1],
                    "tickvals": [0, 0.25, 0.5, 0.75, 1]
                },
                "bar": {"color": "#38bdf8"},
                "bgcolor": "#18273b",
                "steps": [
                    {
                        "range": [0, 0.5],
                        "color": "#263449"
                    },
                    {
                        "range": [0.5, 1],
                        "color": "#244337"
                    }
                ],
                "threshold": {
                    "line": {
                        "color": "#f8fafc",
                        "width": 3
                    },
                    "thickness": 0.75,
                    "value": 0.5
                }
            }
        )
    )

    fig.update_layout(
        height=290,
        margin=dict(l=25, r=25, t=70, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf8"}
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "The 0.5 threshold is the model's binary "
        "classification cutoff. The score is not a "
        "measured probability that an exoplanet exists."
    )


def show_astronomical_profile(row):

    rows = []

    for feature in FEATURES:

        label, unit = ASTRO_LABELS.get(
            feature,
            (feature, "")
        )

        rows.append({
            "Astronomical parameter": label,
            "Value": format_astronomical_value(
                row.get(feature, np.nan)
            ),
            "Unit": unit
        })

    profile = pd.DataFrame(rows)

    st.dataframe(
        profile,
        width="stretch",
        hide_index=True
    )


def show_results(data):

    result, missing = run_exorank(data)

    total = len(result)

    scored_mask = (
        result["ExoRank_Status"] == "Model scored"
    )

    scored = int(scored_mask.sum())

    c1, c2, c3 = st.columns(3)

    c1.metric("KOIs / Records", f"{total:,}")
    c2.metric("Successfully Scored", f"{scored:,}")
    c3.metric(
        "Incomplete Records",
        f"{total-scored:,}"
    )

    if missing:
        st.warning(
            "Missing model columns: " +
            ", ".join(missing)
        )

    st.caption(
        "ExoRank scores estimate confirmed-class "
        "similarity under the trained model. "
        "They are not independent exoplanet "
        "confirmations or habitability estimates."
    )

    if scored:

        scored_df = result.loc[
            scored_mask
        ].copy()

        # ----------------------------------------------------------
        # SINGLE KOI: GAUGE
        # ----------------------------------------------------------

        if scored == 1:

            row = scored_df.iloc[0]

            identifier = str(
                row.get(
                    "kepoi_name",
                    "Selected object"
                )
            )

            show_score_gauge(
                row["ExoRank_Confirmed_Score"],
                identifier
            )

        # ----------------------------------------------------------
        # MULTIPLE KOIs: DISTRIBUTION
        # ----------------------------------------------------------

        else:

            fig = px.histogram(
                scored_df,
                x="ExoRank_Confirmed_Score",
                nbins=25,
                title=(
                    "Distribution of Confirmed-Class Scores"
                ),
                template="plotly_dark"
            )

            fig.update_xaxes(
                range=[0, 1],
                title="Confirmed-class model score"
            )

            fig.update_yaxes(
                title="Number of KOIs"
            )

            fig.update_layout(
                height=380,
                bargap=0.08,
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        # ----------------------------------------------------------
        # CANDIDATE RANKING
        # ----------------------------------------------------------

        st.subheader("ExoRank Candidate Ranking")

        ranking = scored_df.sort_values(
            "ExoRank_Confirmed_Score",
            ascending=False
        )

        columns = [
            c for c in [
                "kepoi_name",
                "koi_disposition",
                "ExoRank_Confirmed_Score",
                "ExoRank_Class",
                "ExoRank_Rank",
                "koi_period",
                "koi_prad",
                "koi_teq"
            ]
            if c in ranking.columns
        ]

        st.dataframe(
            ranking[columns],
            width="stretch",
            hide_index=True,
            column_config={
                "ExoRank_Confirmed_Score":
                    st.column_config.NumberColumn(
                        "Confirmed-class score",
                        format="%.4f"
                    ),
                "ExoRank_Rank":
                    st.column_config.NumberColumn(
                        "Batch rank",
                        format="%.0f"
                    ),
                "koi_period":
                    st.column_config.NumberColumn(
                        "Period (days)",
                        format="%.3f"
                    ),
                "koi_prad":
                    st.column_config.NumberColumn(
                        "Radius (Earth radii)",
                        format="%.3f"
                    ),
                "koi_teq":
                    st.column_config.NumberColumn(
                        "Equilibrium temp. (K)",
                        format="%.1f"
                    )
            }
        )

        st.caption(
            "Ranking is relative to the currently "
            "scored objects only, not the full "
            "NASA Kepler catalogue."
        )

    # --------------------------------------------------------------
    # COMPLETE RESULTS AND DOWNLOAD
    # --------------------------------------------------------------

    with st.expander(
        "Full Analysis Table",
        expanded=False
    ):

        st.dataframe(
            result,
            width="stretch"
        )

    st.download_button(
        "Download ExoRank Results (CSV)",
        result.to_csv(index=False),
        file_name="ExoRank_Predictions.csv",
        mime="text/csv"
    )

    # --------------------------------------------------------------
    # INDIVIDUAL OBJECT PROFILE
    # --------------------------------------------------------------

    if total:

        st.subheader("Individual Object Profile")

        if "kepoi_name" in result.columns:

            identifiers = (
                result["kepoi_name"]
                .astype(str)
                .tolist()
            )

        else:

            identifiers = [
                f"Record {i+1}"
                for i in range(total)
            ]

        index = st.selectbox(
            "Select object",
            range(total),
            format_func=lambda i: identifiers[i]
        )

        row = result.iloc[index]

        a, b, c = st.columns(3)

        score = row[
            "ExoRank_Confirmed_Score"
        ]

        a.metric(
            "Confirmed-Class Score",
            f"{score:.4f}"
            if pd.notna(score)
            else "N/A"
        )

        b.metric(
            "ExoRank Classification",
            str(row["ExoRank_Class"])
        )

        c.metric(
            "NASA Disposition",
            str(
                row.get(
                    "koi_disposition",
                    "Unavailable"
                )
            )
        )

        st.markdown(
            "#### Astronomical Measurements"
        )

        show_astronomical_profile(row)

        st.caption(
            "Parameters are derived from the "
            "NASA Kepler cumulative catalogue. "
            "Units follow the NASA archive "
            "field definitions."
        )


    # EXORANK_STAGE_14E93C_SHARED_SHAP
    if total and scored:
        st.divider()
        st.subheader("Explain a model prediction")

        from exorank_shap_ui import (
            render_local_shap,
            render_experimental_ranking,
        )

        scored_positions = [
            i for i, flag in enumerate(scored_mask.to_numpy())
            if flag
        ]

        chosen_position = st.selectbox(
            "Select scored record for SHAP",
            options=scored_positions,
            format_func=lambda i: (
                str(result.iloc[i].get("kepoi_name", f"Record {i+1}"))
                + f" (row {i+1})"
            ),
            key="exorank_shared_shap_selected",
        )

        render_local_shap(
            data.reset_index(drop=True),
            int(chosen_position),
            "exorank_shared",
        )

        with st.expander(
            "Experimental SHAP-aware ranking",
            expanded=False,
        ):
            render_experimental_ranking(
                data.reset_index(drop=True).iloc[
                    scored_positions
                ].reset_index(drop=True),
                "exorank_shared",
            )

# ======================================================================
# NAVIGATION
# ======================================================================

st.title("🪐 ExoRank")
st.write(
    "Exoplanet Candidate Intelligence "
    "and Astronomical Decision-Support Platform"
)


# EXORANK_STAGE_8F_PENDING_NAVIGATION

# Apply a navigation request before the sidebar radio
# widget is instantiated in this Streamlit run.

_pending_page = st.session_state.pop(
    "exorank_pending_navigation",
    None
)

if _pending_page is not None:

    _valid_pages = [
        "Overview",
        "NASA KOI Search",
        "CSV Upload",
        "Catalogue Explorer",
        "Live NASA Catalogue",
        "Candidate Ranking & Validation",
        "Orbital Observatory",
        "Live Planetary Systems",
        "Astronomical Motion Analysis",
        "Research & Model"
    ]

    if _pending_page in _valid_pages:
        st.session_state["exorank_navigation"] = _pending_page

with st.sidebar:

    # EXORANK_STAGE_8D_NAVIGATION

    navigation_options = [
        "Overview",
        "NASA KOI Search",
        "CSV Upload",
        "Catalogue Explorer",
        "Live NASA Catalogue",
        "Candidate Ranking & Validation",
        "Orbital Observatory",
        "Live Planetary Systems",
        "Astronomical Motion Analysis",
        "Research & Model"
    ]

    if "exorank_navigation" not in st.session_state:
        st.session_state["exorank_navigation"] = "Overview"

    if (
        st.session_state["exorank_navigation"]
        not in navigation_options
    ):
        st.session_state["exorank_navigation"] = "Overview"

    page = st.radio(
        "Navigation",
        navigation_options,
        key="exorank_navigation"
    )
    st.divider()

    st.success("XGBoost model installed")

    st.caption(
        "Model: Physical + Kepler temperature uncertainty"
    )


# ======================================================================
# OVERVIEW
# ======================================================================

if page == "Overview":

    # ============================================================
    # EXORANK 2.0 — MISSION CONTROL
    # ============================================================

    # EXORANK_STAGE_8G_CLEAN_HERO

    st.caption("EXORANK / RESEARCH MISSION CONTROL")

    st.title("From Transit Signals to Planetary Systems")

    st.write(
        "ExoRank integrates machine-learning classification, "
        "NASA Kepler catalogue data and Keplerian orbital "
        "modelling to support transparent exoplanet candidate "
        "prioritisation and scientific exploration."
    )


    st.caption(
        "Research prototype | XGBoost classification | "
        "NASA Exoplanet Archive | Illustrative orbital dynamics"
    )

    # ------------------------------------------------------------
    # RESEARCH METRICS
    # ------------------------------------------------------------

    st.markdown("### Research at a Glance")

    metric_a, metric_b, metric_c = st.columns(3)

    metric_a.metric(
        "Kepler Objects of Interest",
        "5,206"
    )

    metric_b.metric(
        "Distinct Stellar Hosts",
        "4,525"
    )

    metric_c.metric(
        "Host-disjoint OOF ROC-AUC",
        "0.9804"
    )

    st.caption(
        "The ROC-AUC is a host-disjoint out-of-fold "
        "research validation metric. It is not the "
        "accuracy of individual deployed predictions."
    )

    st.divider()

    # ------------------------------------------------------------
    # PRIMARY RESEARCH EXPLORATION
    # ------------------------------------------------------------

    st.markdown("### Explore the ExoRank Platform")

    left, right = st.columns([1.15, 1], gap="large")

    with left:

        st.markdown("#### Exoplanet Candidate Intelligence")

        st.write(
            "Examine candidate rankings generated by the "
            "deployed XGBoost model, inspect NASA catalogue "
            "parameters and evaluate the scientific evidence "
            "behind individual Kepler objects."
        )

        if st.button(
            "Explore Candidate Rankings",
            type="primary",
            width="stretch",
            key="mission_rankings"
        ):
            st.session_state["exorank_pending_navigation"] = (
                "Candidate Ranking & Validation"
            )
            st.rerun()

        if st.button(
            "Search NASA KOI Catalogue",
            width="stretch",
            key="mission_nasa"
        ):
            st.session_state["exorank_pending_navigation"] = (
                "NASA KOI Search"
            )
            st.rerun()

    with right:

        st.markdown("#### Planetary System Explorer")

        st.write(
            "Explore multi-planet systems using NASA catalogue "
            "parameters and illustrative Keplerian animations."
        )

        selected_system = st.selectbox(
            "Featured planetary system",
            [
                "Kepler-11",
                "Kepler-238",
                "Kepler-268"
            ],
            key="mission_featured_system"
        )

        featured_hosts = {
            "Kepler-11": "6541920",
            "Kepler-238": "5436502",
            "Kepler-268": "2854914"
        }

        st.caption(
            "Selected host KIC: "
            + featured_hosts[selected_system]
        )

        if st.button(
            "Open Planetary Explorer",
            type="primary",
            width="stretch",
            key="mission_planetary"
        ):
            st.session_state["exorank_featured_host"] = (
                featured_hosts[selected_system]
            )
            st.session_state["exorank_pending_navigation"] = (
                "Live Planetary Systems"
            )
            st.rerun()

    st.divider()

    # ------------------------------------------------------------
    # SCIENTIFIC WORKFLOW
    # ------------------------------------------------------------

    st.markdown("### The ExoRank Scientific Workflow")

    st.caption(
        "A research pipeline connecting astronomical observations, "
        "machine-learning inference and physical interpretation."
    )

    workflow = [
        (
            "01",
            "NASA Data",
            "Kepler Objects of Interest and stellar parameters."
        ),
        (
            "02",
            "Machine Learning",
            "XGBoost modelling using astronomical features."
        ),
        (
            "03",
            "Candidate Ranking",
            "Prioritisation using confirmed-class model scores."
        ),
        (
            "04",
            "Scientific Analysis",
            "Transit signals, catalogue evidence and validation."
        ),
        (
            "05",
            "Orbital Visualisation",
            "Illustrative Keplerian planetary-system dynamics."
        )
    ]

    workflow_columns = st.columns(5, gap="small")

    for column, (number, title, description) in zip(
        workflow_columns,
        workflow
    ):

        with column:

            with st.container(border=True):

                st.markdown(
                    f"**{number}**"
                )

                st.markdown(
                    f"**{title}**"
                )

                st.caption(description)

    st.divider()

    st.caption(
        "ExoRank | University of Hertfordshire | DSP | "
        "NASA Exoplanet Archieve"
    )


# ======================================================================
# NASA KOI SEARCH
# ======================================================================

elif page == "NASA KOI Search":

    st.header("NASA KOI Search")

    # EXORANK_STAGE_14E89H_KOI_HANDOFF
    incoming_koi = st.session_state.pop(
        "exorank_selected_koi", None
    )

    if incoming_koi is not None:
        normalized_incoming = normalise_koi(incoming_koi)
        st.session_state["exorank_koi_input"] = normalized_incoming

        # Never display stale results for a newly selected KOI.
        st.session_state.pop("koi_result", None)
        st.session_state.pop("koi_query", None)

    if "exorank_koi_input" not in st.session_state:
        st.session_state["exorank_koi_input"] = "K00752.01"

    identifier = st.text_input(
        "Enter KOI Identifier",
        key="exorank_koi_input"
    )

    if st.button(
        "Retrieve and Analyse",
        type="primary"
    ):

        # Clear previous results before attempting a new lookup.
        st.session_state.pop("koi_result", None)
        st.session_state.pop("koi_query", None)

        try:
            normalized_identifier = normalise_koi(identifier)

            with st.spinner("Retrieving NASA data..."):
                retrieved_data = fetch_koi(
                    normalized_identifier
                )

            # Publish the new result only after retrieval succeeds.
            st.session_state["koi_result"] = retrieved_data
            st.session_state["koi_query"] = normalized_identifier

        except Exception as error:
            st.error(str(error))

    if "koi_result" in st.session_state:

        st.caption(
            "Loaded KOI: " +
            st.session_state.get("koi_query", "")
        )

        show_results(st.session_state["koi_result"])


# ======================================================================
# CSV UPLOAD
# ======================================================================

elif page == "CSV Upload":

    st.header("Batch Exoplanet Classification")

    uploaded = st.file_uploader(
        "Upload a CSV containing NASA KOI features",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            if uploaded.size > 25 * 1024 * 1024:
                raise ValueError(
                    "Maximum upload size: 25 MB"
                )

            data = pd.read_csv(uploaded)

            if data.empty or len(data) > 100000:
                raise ValueError(
                    "CSV must contain 1–100,000 records."
                )

            show_results(data)

        except Exception as error:
            st.error(str(error))


# ======================================================================
# CATALOGUE EXPLORER
# ======================================================================

elif page == "Catalogue Explorer":

    st.header("NASA Kepler Catalogue Explorer")

    limit = st.slider(
        "Number of catalogue records",
        100, 3000, 500, 100
    )

    if st.button("Retrieve Catalogue"):

        try:
            with st.spinner("Loading catalogue..."):
                st.session_state["catalogue_result"] = (
                    fetch_catalogue(limit)
                )
        except Exception as error:
            st.error(str(error))

    if "catalogue_result" in st.session_state:
        show_results(
            st.session_state["catalogue_result"]
        )


# ======================================================================
# ASTRONOMICAL MOTION ANALYSIS
# ======================================================================

elif page == "Astronomical Motion Analysis":

    st.header("Kepler Transit & Light-Curve Analysis")

    st.markdown(
        "Explore stellar brightness variations using "
        "NASA Kepler observations and the "
        "Box Least Squares transit-search algorithm."
    )

    st.info(
        "This module analyses photometric transit-like "
        "signals. It does not measure the physical motion "
        "of a planet directly or independently confirm "
        "the existence of an exoplanet."
    )

    from exorank_transit import analyse_kepler_transit

    with st.form("transit_analysis_form"):

        target = st.text_input(
            "Kepler target",
            value="Kepler-10",
            help=(
                "Enter a Kepler target name or "
                "a supported Kepler Input Catalog identifier."
            )
        )

        c1, c2 = st.columns(2)

        with c1:
            period_min = st.number_input(
                "Minimum trial period (days)",
                min_value=0.1,
                max_value=99.0,
                value=0.5,
                step=0.1
            )

        with c2:
            period_max = st.number_input(
                "Maximum trial period (days)",
                min_value=0.2,
                max_value=100.0,
                value=5.0,
                step=1.0
            )

        c3, c4 = st.columns(2)

        with c3:
            n_products = st.slider(
                "Kepler light-curve products",
                min_value=1,
                max_value=8,
                value=3
            )

        with c4:
            n_periods = st.select_slider(
                "Period-grid resolution",
                options=[
                    2000, 4000, 6000,
                    10000, 15000
                ],
                value=6000
            )

        reference_period = st.number_input(
            "Optional reference orbital period (days)",
            min_value=0.0,
            max_value=1000.0,
            value=0.8375,
            format="%.6f",
            help=(
                "Set to zero to disable comparison. "
                "This value is not used to fit BLS."
            )
        )

        submitted = st.form_submit_button(
            "Retrieve Light Curve & Run BLS",
            type="primary"
        )

    if submitted:

        if period_max <= period_min:
            st.error(
                "Maximum period must exceed minimum period."
            )
        else:

            try:
                with st.spinner(
                    "Retrieving Kepler photometry and "
                    "running BLS analysis..."
                ):

                    analysis = analyse_kepler_transit(
                        target=target,
                        period_min=float(period_min),
                        period_max=float(period_max),
                        n_periods=int(n_periods),
                        n_products=int(n_products)
                    )

                st.session_state[
                    "exorank_transit_analysis"
                ] = analysis

                st.session_state[
                    "exorank_transit_reference"
                ] = float(reference_period)

            except Exception as exc:

                st.session_state.pop(
                    "exorank_transit_analysis",
                    None
                )

                st.error(
                    "Transit analysis could not be completed: "
                    + str(exc)
                )

    if "exorank_transit_analysis" in st.session_state:

        r = st.session_state[
            "exorank_transit_analysis"
        ]

        st.success(
            f"Analysis completed for {r['target']}."
        )

        st.caption(
            f"Downloaded {r['downloaded_products']} of "
            f"{r['available_products']} available products; "
            f"{r['observations']:,} valid observations."
        )

        # ----------------------------------------------------
        # SCIENTIFIC MEASUREMENTS
        # ----------------------------------------------------

        st.subheader("Detected Transit Parameters")

        a, b, c = st.columns(3)

        a.metric(
            "Detected Period",
            f"{r['period_days']:.6f} d"
        )

        b.metric(
            "Transit Depth",
            f"{r['depth_ppm']:.2f} ppm"
        )

        c.metric(
            "Transit Duration",
            f"{r['duration_days'] * 24:.3f} h"
        )

        d, e = st.columns(2)

        d.metric(
            "BLS Depth / Uncertainty",
            f"{r['bls_snr']:.2f}"
        )

        e.metric(
            "Depth Uncertainty",
            f"{r['depth_error_ppm']:.2f} ppm"
        )

        st.caption(
            "BLS SNR is based on the supplied photometric "
            "uncertainties. It is not a calibrated "
            "planet-detection significance or false-alarm "
            "probability."
        )

        # ----------------------------------------------------
        # LIGHT CURVE
        # ----------------------------------------------------

        st.subheader("Kepler Stellar Light Curve")

        fig_lc = go.Figure()

        fig_lc.add_trace(
            go.Scattergl(
                x=r["time"],
                y=r["flux"],
                mode="markers",
                marker=dict(
                    size=3,
                    color="#38bdf8",
                    opacity=0.55
                ),
                name="Kepler flux"
            )
        )

        fig_lc.update_layout(
            template="plotly_dark",
            height=390,
            xaxis_title="Time (BKJD)",
            yaxis_title="Normalised flux",
            margin=dict(t=30, b=40)
        )

        st.plotly_chart(
            fig_lc,
            width="stretch"
        )

        # ----------------------------------------------------
        # BLS PERIODOGRAM
        # ----------------------------------------------------

        st.subheader("Box Least Squares Periodogram")

        fig_bls = go.Figure()

        fig_bls.add_trace(
            go.Scatter(
                x=r["trial_periods"],
                y=r["periodogram_power"],
                mode="lines",
                line=dict(color="#38bdf8"),
                name="BLS power"
            )
        )

        fig_bls.add_vline(
            x=r["period_days"],
            line_dash="dash",
            line_color="#f87171"
        )

        fig_bls.update_layout(
            template="plotly_dark",
            height=390,
            xaxis_title="Trial orbital period (days)",
            yaxis_title="BLS power (depth SNR)",
            margin=dict(t=30, b=40)
        )

        st.plotly_chart(
            fig_bls,
            width="stretch"
        )

        # ----------------------------------------------------
        # PHASE-FOLDED LIGHT CURVE
        # ----------------------------------------------------

        st.subheader("Phase-Folded Transit")

        fig_phase = go.Figure()

        fig_phase.add_trace(
            go.Scattergl(
                x=r["phase"],
                y=r["flux"],
                mode="markers",
                marker=dict(
                    size=3,
                    color="#64748b",
                    opacity=0.3
                ),
                name="Individual observations"
            )
        )

        fig_phase.add_trace(
            go.Scatter(
                x=r["phase_centers"],
                y=r["binned_flux"],
                mode="lines+markers",
                line=dict(
                    color="#38bdf8",
                    width=3
                ),
                marker=dict(size=4),
                name="Median binned flux"
            )
        )

        fig_phase.add_vline(
            x=0,
            line_dash="dot",
            line_color="#f87171"
        )

        fig_phase.update_layout(
            template="plotly_dark",
            height=420,
            xaxis_title="Phase relative to transit (days)",
            yaxis_title="Normalised flux",
            margin=dict(t=30, b=40)
        )

        st.plotly_chart(
            fig_phase,
            width="stretch"
        )

        # ----------------------------------------------------
        # REFERENCE COMPARISON
        # ----------------------------------------------------

        reference = st.session_state.get(
            "exorank_transit_reference",
            0.0
        )

        if reference > 0:

            difference = abs(
                r["period_days"] - reference
            )

            st.subheader("Reference Period Comparison")

            x, y = st.columns(2)

            x.metric(
                "Reference Period",
                f"{reference:.6f} d"
            )

            y.metric(
                "Absolute Difference",
                f"{difference * 86400:.2f} seconds"
            )

            st.caption(
                "The reference period is used only "
                "for comparison after the BLS search. "
                "Close agreement alone does not establish "
                "independent detection significance."
            )

        # ----------------------------------------------------
        # DOWNLOAD SUMMARY
        # ----------------------------------------------------

        summary = pd.DataFrame([{
            "Target": r["target"],
            "Detected_Period_Days": r["period_days"],
            "Duration_Hours": r["duration_days"] * 24,
            "Depth_ppm": r["depth_ppm"],
            "Depth_Error_ppm": r["depth_error_ppm"],
            "BLS_Depth_SNR": r["bls_snr"],
            "Observations": r["observations"],
            "Downloaded_Products": r["downloaded_products"]
        }])

        st.download_button(
            "Download Transit Analysis (CSV)",
            data=summary.to_csv(index=False),
            file_name="ExoRank_Transit_Analysis.csv",
            mime="text/csv"
        )

        st.warning(
            "Scientific limitation: the highest BLS peak "
            "may represent a harmonic, instrumental effect, "
            "stellar variability, or another transiting "
            "object. Robust planet validation requires "
            "additional tests and evidence."
        )

# ======================================================================

elif page == "Live NASA Catalogue":
    from exorank_live_ranking import render_live_nasa
    render_live_nasa()

elif page == "Candidate Ranking & Validation":
    # EXORANK_STAGE_6C3B
    from exorank_ranking import render
    render()

elif page == "Orbital Observatory":

    import importlib
    import math
    import pandas as pd
    import streamlit as st
    import exorank_orbit
    import exorank_nasa_koi

    importlib.invalidate_caches()
    exorank_orbit = importlib.reload(exorank_orbit)
    exorank_nasa_koi = importlib.reload(exorank_nasa_koi)

    orbit_figure = exorank_orbit.orbit_figure
    telemetry_figure = exorank_orbit.telemetry_figure
    transit_flux = exorank_orbit.transit_flux

    # ------------------------------------------------------------
    # DATA SOURCE AND CATALOGUE STATE
    # ------------------------------------------------------------

    st.header("Orbital Observatory")

    st.caption(
        "Catalogue-driven Keplerian orbital reconstruction "
        "with synchronised transit and radial-velocity models."
    )

    mode = st.radio(
        "Orbital data source",
        ["NASA KOI Catalogue", "Manual Exploration"],
        horizontal=True,
        key="orbit_data_source"
    )

    defaults = {
        "orbit_period": 0.8375,
        "orbit_a": 0.01684,
        "orbit_inclination": 85.0,
        "orbit_eccentricity": 0.0,
        "orbit_omega": 0.0,
        "orbit_node": 0.0,
        "orbit_stellar_radius": 1.0,
        "orbit_radius_ratio": 0.012
    }

    if "orbit_loaded_koi" not in st.session_state:
        st.session_state.orbit_loaded_koi = None

    if "orbit_koi_record" not in st.session_state:
        st.session_state.orbit_koi_record = None

    if "orbit_parameter_sources" not in st.session_state:
        st.session_state.orbit_parameter_sources = {}

    if "orbit_last_data_source" not in st.session_state:
        st.session_state.orbit_last_data_source = mode

    # ------------------------------------------------------------
    # SAFE CATALOGUE PARAMETER CONVERSION
    # ------------------------------------------------------------

    def valid_number(value, minimum=None, maximum=None):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None

        if not math.isfinite(number):
            return None

        if minimum is not None and number < minimum:
            return None

        if maximum is not None and number > maximum:
            return None

        return number

    parameter_map = {
        "orbit_period": ("koi_period", 0.8375, 0.01, None),
        "orbit_a": ("koi_sma", 0.01684, 0.001, None),
        "orbit_inclination": ("koi_incl", 85.0, 0.0, 90.0),
        "orbit_eccentricity": ("koi_eccen", 0.0, 0.0, 0.95),
        "orbit_stellar_radius": ("koi_srad", 1.0, 0.01, None),
        "orbit_radius_ratio": ("koi_ror", 0.012, 0.0001, 1.0)
    }

    # ------------------------------------------------------------
    # NASA CATALOGUE SEARCH
    # ------------------------------------------------------------

    if mode == "NASA KOI Catalogue":

        search_col, button_col = st.columns([3, 1])

        with search_col:
            koi_query = st.text_input(
                "Kepler Object of Interest",
                value="K00752.01",
                key="orbit_koi_query",
                help="Examples: K00752.01, KOI-752.01, 752.01"
            )

        with button_col:
            st.write("")
            st.write("")
            load_koi = st.button(
                "Load NASA KOI",
                width="stretch",
                key="orbit_load_koi"
            )

        if load_koi:

            try:
                record = exorank_nasa_koi.fetch_koi(
                    koi_query
                )

            except Exception as exc:
                st.error(
                    f"NASA catalogue lookup failed: {exc}"
                )

            else:

                sources = {}

                for key, (
                    catalogue_field,
                    fallback,
                    minimum,
                    maximum
                ) in parameter_map.items():

                    value = valid_number(
                        record.get(catalogue_field),
                        minimum=minimum,
                        maximum=maximum
                    )

                    if value is None:
                        value = fallback
                        sources[key] = (
                            "Illustrative default — "
                            "catalogue value unavailable or "
                            "outside simulator range"
                        )
                    else:
                        sources[key] = (
                            f"NASA KOI catalogue: {catalogue_field}"
                        )

                    st.session_state[key] = float(value)

                # These orientation parameters are not
                # retrieved from the selected KOI fields.
                st.session_state["orbit_omega"] = 0.0
                st.session_state["orbit_node"] = 0.0

                sources["orbit_omega"] = (
                    "Illustrative assumption"
                )
                sources["orbit_node"] = (
                    "Illustrative assumption"
                )

                st.session_state.orbit_koi_record = record
                st.session_state.orbit_loaded_koi = (
                    record.get("kepoi_name")
                )
                st.session_state.orbit_parameter_sources = sources
                st.session_state["orbit_phase"] = 0.0

                st.success(
                    "NASA KOI record loaded successfully."
                )

        record = st.session_state.orbit_koi_record

        if record is not None:

            name = (
                record.get("kepler_name")
                or record.get("kepoi_name")
            )

            st.subheader(str(name))

            st.caption(
                f'KOI: {record.get("kepoi_name")} | '
                f'Disposition: {record.get("koi_disposition")}'
            )

            ra = valid_number(
                record.get("ra"), 0.0, 360.0
            )

            dec = valid_number(
                record.get("dec"), -90.0, 90.0
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Right ascension",
                f"{ra:.5f}°" if ra is not None else "Unavailable"
            )

            c2.metric(
                "Declination",
                f"{dec:+.5f}°" if dec is not None else "Unavailable"
            )

            c3.metric(
                "Catalogue disposition",
                str(record.get("koi_disposition") or "Unknown")
            )

            with st.expander(
                "NASA catalogue provenance",
                expanded=False
            ):

                for key, source in (
                    st.session_state.orbit_parameter_sources.items()
                ):
                    st.caption(
                        f"{key}: {source}"
                    )

    # ------------------------------------------------------------
    # MANUAL MODE
    # ------------------------------------------------------------

    if mode == "Manual Exploration":

        if (
            st.session_state.orbit_last_data_source
            != "Manual Exploration"
        ):

            for key, value in defaults.items():
                st.session_state[key] = value

            st.session_state["orbit_phase"] = 0.0

        st.info(
            "Manual mode uses user-controlled parameters. "
            "It is not a catalogue reconstruction."
        )

    st.session_state.orbit_last_data_source = mode

    # ------------------------------------------------------------
    # ORBITAL PARAMETERS
    # ------------------------------------------------------------

    with st.expander(
        "Orbital parameters",
        expanded=False
    ):

        p1, p2, p3 = st.columns(3)

        with p1:

            period = st.number_input(
                "Orbital period (days)",
                min_value=0.01,
                value=defaults["orbit_period"],
                format="%.5f",
                key="orbit_period"
            )

            a = st.number_input(
                "Semi-major axis (AU)",
                min_value=0.001,
                value=defaults["orbit_a"],
                format="%.5f",
                key="orbit_a"
            )

            stellar_radius = st.number_input(
                "Stellar radius (solar radii)",
                min_value=0.01,
                value=defaults["orbit_stellar_radius"],
                format="%.4f",
                key="orbit_stellar_radius"
            )

        with p2:

            inclination = st.slider(
                "Inclination (degrees)",
                min_value=0.0,
                max_value=90.0,
                value=defaults["orbit_inclination"],
                step=0.5,
                key="orbit_inclination"
            )

            eccentricity = st.slider(
                "Eccentricity",
                min_value=0.0,
                max_value=0.95,
                value=defaults["orbit_eccentricity"],
                step=0.01,
                key="orbit_eccentricity"
            )

            radius_ratio = st.number_input(
                "Planet/star radius ratio",
                min_value=0.0001,
                max_value=1.0,
                value=defaults["orbit_radius_ratio"],
                format="%.4f",
                key="orbit_radius_ratio"
            )

        with p3:

            omega = st.slider(
                "Argument of periapsis (degrees)",
                min_value=0.0,
                max_value=360.0,
                value=defaults["orbit_omega"],
                step=1.0,
                key="orbit_omega"
            )

            node = st.slider(
                "Ascending node (degrees)",
                min_value=0.0,
                max_value=360.0,
                value=defaults["orbit_node"],
                step=1.0,
                key="orbit_node"
            )


    # ================================================================
    # EXORANK_STAGE_6C2
    # NUMERICAL NASA TRANSIT-EPOCH SYNCHRONISATION
    # ================================================================

    import importlib
    import exorank_ephemeris

    importlib.invalidate_caches()
    exorank_ephemeris = importlib.reload(exorank_ephemeris)

    epoch_record = (
        st.session_state.get("orbit_koi_record")
        if mode == "NASA KOI Catalogue"
        else None
    )

    epoch_bkjd = None

    if isinstance(epoch_record, dict):
        epoch_bkjd = valid_number(
            epoch_record.get("koi_time0bk"),
            minimum=0.0
        )

    use_epoch = False

    if epoch_bkjd is not None:

        st.caption(
            f"NASA reference mid-transit: "
            f"BKJD {epoch_bkjd:.6f} "
            f"(BJD {epoch_bkjd + 2454833.0:.6f})"
        )

        use_epoch = st.toggle(
            "Synchronise with NASA transit ephemeris",
            value=False,
            key="orbit_use_nasa_epoch"
        )

        if use_epoch:

            observation_bkjd = st.number_input(
                "Observation time (BKJD)",
                value=float(epoch_bkjd),
                format="%.6f",
                key="orbit_observation_bkjd"
            )

            try:
                phase = (
                    exorank_ephemeris.orbital_phase_from_transit(
                        observation_bkjd=observation_bkjd,
                        epoch_bkjd=epoch_bkjd,
                        period_days=period,
                        inclination=inclination,
                        eccentricity=eccentricity,
                        semi_major_axis=a,
                        omega=omega,
                        ascending_node=node
                    )
                )

                relative_transit_phase = (
                    exorank_ephemeris.transit_phase(
                        observation_bkjd,
                        epoch_bkjd,
                        period
                    )
                )

                st.caption(
                    f"Transit-referenced phase: "
                    f"{relative_transit_phase:.6f} | "
                    f"Keplerian mean phase: {phase:.6f}"
                )

            except (ValueError, ArithmeticError) as exc:

                st.warning(
                    f"Ephemeris synchronisation unavailable: {exc}"
                )

                use_epoch = False

    elif mode == "NASA KOI Catalogue":

        st.info(
            "No valid NASA reference transit epoch was found "
            "in the loaded KOI record. Manual orbital-phase "
            "exploration remains available."
        )

    if not use_epoch:
        phase = st.slider(
            "Orbital phase",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.005,
            key="orbit_phase"
        )


    # ============================================================
    # EXORANK_STAGE_6B4_REDESIGN
    # CELESTIAL SPHERE + TRANSIT/RV + TRANSIT GEOMETRY
    # ============================================================

    import importlib
    import math
    import exorank_celestial

    importlib.invalidate_caches()
    exorank_celestial = importlib.reload(exorank_celestial)

    # ------------------------------------------------------------
    # ORBITAL PHYSICS: RETAINED FOR CALCULATIONS
    # ------------------------------------------------------------

    state = exorank_orbit.orbital_state(
        phase=phase,
        inclination=inclination,
        eccentricity=eccentricity,
        semi_major_axis=a,
        omega=omega,
        ascending_node=node
    )

    transit_fig, rv_fig = telemetry_figure(
        phase=phase,
        period_days=period,
        radius_ratio=radius_ratio,
        inclination=inclination,
        eccentricity=eccentricity,
        semi_major_axis=a,
        omega=omega,
        ascending_node=node,
        stellar_radius_solar=stellar_radius
    )

    # EXORANK_STAGE_6C2_RV_LABEL_FIX
    rv_fig.update_yaxes(title_text=None)

    transit_fig.update_layout(
        height=215,
        margin=dict(l=50, r=12, t=35, b=45),
        title=dict(
            text="Transit light curve",
            x=0.04,
            font=dict(size=13)
        ),
        showlegend=False
    )

    rv_fig.update_layout(
        height=215,
        margin=dict(l=68, r=12, t=48, b=45),
        title=dict(
            text="Relative radial velocity",
            x=0.04,
            font=dict(size=13)
        ),
        showlegend=False
    )

    # ------------------------------------------------------------
    # CELESTIAL SPHERE — NASA CATALOGUE ONLY
    # ------------------------------------------------------------

    record = (
        st.session_state.orbit_koi_record
        if mode == "NASA KOI Catalogue"
        else None
    )

    ra = (
        valid_number(record.get("ra"), 0.0, 360.0)
        if record is not None
        else None
    )

    dec = (
        valid_number(record.get("dec"), -90.0, 90.0)
        if record is not None
        else None
    )

    st.markdown("#### Celestial Observatory")

    left, right = st.columns([1.35, 1], gap="small")

    with left:

        if ra is not None and dec is not None:

            object_name = (
                record.get("kepler_name")
                or record.get("kepoi_name")
                or "KOI host star"
            )

            celestial_fig, celestial_vector = (
                exorank_celestial.celestial_figure(
                    ra_deg=ra,
                    dec_deg=dec,
                    object_name=str(object_name)
                )
            )

            celestial_fig.update_layout(
                height=440,
                margin=dict(l=0, r=0, t=20, b=0)
            )

            st.plotly_chart(
                celestial_fig,
                width="stretch",
                key="orbit_celestial_primary_6b4"
            )

            st.caption(
                "NASA equatorial coordinates. "
                "The celestial sphere represents direction, "
                "not physical distance."
            )

        else:

            st.info(
                "Load a NASA KOI with valid RA/Dec "
                "to display its celestial position. "
                "Manual mode does not assume sky coordinates."
            )

    with right:

        st.plotly_chart(
            transit_fig,
            width="stretch",
            key="orbit_transit_primary_6b4"
        )

        st.plotly_chart(
            rv_fig,
            width="stretch",
            key="orbit_rv_primary_6b4"
        )

    # ------------------------------------------------------------
    # TRANSIT GEOMETRY
    # ------------------------------------------------------------

    st.markdown("#### Transit Geometry & Observability")

    RSUN_AU = 0.004650467260962157
    REARTH_RSUN = 0.0091577

    stellar_radius_au = stellar_radius * RSUN_AU

    # Impact parameter at inferior conjunction for
    # the standard Keplerian transit approximation.
    omega_rad = math.radians(omega)
    inclination_rad = math.radians(inclination)

    denominator = 1.0 + eccentricity * math.sin(omega_rad)

    if denominator > 0 and stellar_radius_au > 0:
        impact = (
            (a * math.cos(inclination_rad))
            / stellar_radius_au
            * (1.0 - eccentricity**2)
            / denominator
        )
    else:
        impact = float("nan")

    # Uniform-disc central transit depth.
    central_depth = min(radius_ratio**2, 1.0)
    depth_ppm = central_depth * 1e6

    # Approximate total transit duration (T14).
    # Uses a conventional small-planet Keplerian model.
    duration_hours = None

    if (
        math.isfinite(impact)
        and impact < 1.0 + radius_ratio
        and math.sin(inclination_rad) > 1e-10
        and a > 0
        and stellar_radius_au > 0
    ):

        chord = max(
            0.0,
            (1.0 + radius_ratio)**2 - impact**2
        )

        argument = (
            stellar_radius_au / a
            * math.sqrt(chord)
            / math.sin(inclination_rad)
        )

        if 0.0 <= argument <= 1.0:

            duration_days = (
                period / math.pi
                * math.asin(argument)
                * math.sqrt(1.0 - eccentricity**2)
                / denominator
            )

            duration_hours = 24.0 * duration_days

    # Current phase transit status from existing solver.
    current_flux = transit_flux(
        phase=phase,
        inclination=inclination,
        eccentricity=eccentricity,
        semi_major_axis=a,
        omega=omega,
        ascending_node=node,
        stellar_radius_solar=stellar_radius,
        radius_ratio=radius_ratio
    )

    transit_now = current_flux < 1.0 - 1e-12


    # ============================================================
    # EXORANK_STAGE_6B5_COMPACT
    # SINGLE-ROW SCIENTIFIC GEOMETRY SUMMARY
    # ============================================================

    geometry_columns = st.columns(
        [1.05, 1.05, 1.15, 0.9, 1.2],
        gap="small"
    )

    geometry_items = [
        (
            "Impact parameter",
            f"{impact:.3f}"
            if math.isfinite(impact)
            else "Unavailable"
        ),
        (
            "Transit depth",
            f"{depth_ppm:,.1f} ppm"
        ),
        (
            "Duration",
            f"{duration_hours:.2f} h"
            if duration_hours is not None
            else "Unavailable"
        ),
        (
            "Orbital phase",
            f"{phase:.3f}"
        ),
        (
            "Transit status",
            "In transit" if transit_now
            else "Not in transit"
        )
    ]

    for column, (label, value) in zip(
        geometry_columns,
        geometry_items
    ):
        with column:
            st.caption(label)
            st.markdown(
                f"<div style='font-size:16px;"
                f"font-weight:400;"
                f"white-space:nowrap;'>"
                f"{value}</div>",
                unsafe_allow_html=True
            )

    st.divider()

    # ------------------------------------------------------------
    # NASA CATALOGUE COMPARISON
    # ------------------------------------------------------------

    if record is not None:

        with st.expander(
            "NASA catalogue vs geometric model",
            expanded=False
        ):

            observed_depth = valid_number(
                record.get("koi_depth"),
                0.0,
                None
            )

            observed_duration = valid_number(
                record.get("koi_duration"),
                0.0,
                None
            )

            comparison = [
                {
                    "Quantity": "Transit depth",
                    "NASA catalogue": (
                        f"{observed_depth:.2f} ppm"
                        if observed_depth is not None
                        else "Unavailable"
                    ),
                    "Geometric model": (
                        f"{depth_ppm:.2f} ppm"
                    )
                },
                {
                    "Quantity": "Transit duration",
                    "NASA catalogue": (
                        f"{observed_duration:.3f} h"
                        if observed_duration is not None
                        else "Unavailable"
                    ),
                    "Geometric model": (
                        f"{duration_hours:.3f} h"
                        if duration_hours is not None
                        else "Unavailable"
                    )
                }
            ]

            st.dataframe(
                pd.DataFrame(comparison),
                hide_index=True,
                width="stretch"
            )

            st.caption(
                "Model depth assumes a uniformly bright "
                "stellar disc and central full overlap. "
                "Transit duration is approximate. "
                "Differences from catalogue measurements "
                "do not by themselves establish an anomaly."
            )

    st.caption(
        "The celestial sphere displays the host-star "
        "direction in equatorial coordinates. "
        "The transit and RV curves use a separate "
        "star-centred Keplerian model. "
        "The RV signal is illustrative, not a "
        "measured velocity in m/s."
    )


# ======================================================
# EXORANK STAGE 7N — LIVE PLANETARY SYSTEMS
# ======================================================

elif page == "Live Planetary Systems":

    # EXORANK_STAGE_8ER_HOST_HANDOFF

    # Mission Control may request a specific Kepler host.
    # Apply the request before the explorer widgets are created.

    featured_host = st.session_state.pop(
        "exorank_featured_host",
        None
    )

    if featured_host is not None:

        try:
            featured_host = int(featured_host)

        except (TypeError, ValueError):
            st.warning(
                "The requested featured host identifier "
                "was invalid. Use the catalogue selector."
            )

        else:

            st.session_state[
                "exorank_live_system_selector"
            ] = "ExoRank Catalogue"

            st.session_state[
                "exorank_catalogue_search_mode"
            ] = "Select host"

            st.session_state[
                "exorank_live_selected_host"
            ] = featured_host

            st.caption(
                f"Mission Control selection: KIC {featured_host}"
            )

    st.header("Live Planetary Systems")
    st.caption(
        "Interactive multi-planet Keplerian orbital simulation. "
        "Simulation time is illustrative, not live NASA telemetry."
    )

    from exorank_live_system import render
    render()


elif page == "Research & Model":

    st.caption("EXORANK / SCIENTIFIC RESEARCH")

    st.title("Research & Model")

    st.markdown(
        "Explore the scientific methodology, astronomical "
        "features, machine-learning validation and research "
        "limitations underlying the ExoRank platform."
    )

    st.divider()

    # --------------------------------------------------------
    # RESEARCH OVERVIEW
    # --------------------------------------------------------

    st.subheader("Research Overview")

    st.markdown(
        "ExoRank is an exoplanet candidate intelligence "
        "and astronomical decision-support research "
        "prototype. It combines NASA Kepler Objects of "
        "Interest data with supervised machine-learning "
        "classification to support candidate prioritisation "
        "and scientific exploration."
    )

    st.markdown(
        "The classification component uses an XGBoost "
        "model trained on astronomical features. "
        "Its scores support comparative analysis rather "
        "than independent planetary confirmation."
    )

    # --------------------------------------------------------
    # MODEL ARCHITECTURE AND DATASET
    # --------------------------------------------------------

    st.divider()

    st.subheader("Model Architecture & Dataset")

    model_col1, model_col2, model_col3, model_col4 = (
        st.columns(4)
    )

    with model_col1:
        st.metric(
            "Classifier",
            "XGBoost"
        )

    with model_col2:
        st.metric(
            "Training KOIs",
            f"{metadata['training_rows']:,}"
        )

    with model_col3:
        st.metric(
            "Stellar Hosts",
            f"{metadata['training_hosts']:,}"
        )

    with model_col4:
        st.metric(
            "Model Features",
            len(FEATURES)
        )

    st.caption(
        "Training sample counts and stellar-host counts "
        "are retrieved from the installed model metadata."
    )


    # ========================================================
    # EXORANK_STAGE_14E93W_SCIENTIFIC_OBSERVATORY
    # SCIENTIFIC RESULTS OBSERVATORY
    # ========================================================

    st.divider()
    st.subheader("Scientific Results Observatory")

    st.markdown(
        "A comparative view of the saved host-disjoint "
        "out-of-fold research results. The comparison "
        "evaluates the 13-feature physical-only model "
        "against the 14-feature physical-plus-Kepler model."
    )

    from pathlib import Path as _ExoPath
    import pandas as _exo_pd

    _exo_summaries = sorted(
        (_ExoPath(__file__).resolve().parent /
         "research_validation").glob(
            "SECTION_20_8_FULL_COHORT_SUMMARY_*.csv"
        )
    )

    if len(_exo_summaries) != 1:
        st.warning(
            "Scientific comparison summary is unavailable "
            "or ambiguous. Existing research metrics remain "
            "accessible below."
        )
    else:
        try:
            _exo_summary = _exo_pd.read_csv(
                _exo_summaries[0]
            )

            _exo_required = {
                "Model", "N", "Hosts", "Features",
                "ROC_AUC", "PR_AUC", "Brier",
                "Log_Loss", "Accuracy", "F1"
            }

            if (
                not _exo_required.issubset(
                    _exo_summary.columns
                )
                or len(_exo_summary) != 2
                or set(_exo_summary["Model"]) != {
                    "A_Physical",
                    "B_Physical_Kepler"
                }
            ):
                st.warning(
                    "Research summary has an unexpected "
                    "schema; comparison not displayed."
                )
            else:
                _exo_summary = (
                    _exo_summary.set_index("Model")
                )

                _exo_a = _exo_summary.loc[
                    "A_Physical"
                ]
                _exo_b = _exo_summary.loc[
                    "B_Physical_Kepler"
                ]

                _exo_c1, _exo_c2, _exo_c3 = (
                    st.columns(3)
                )

                _exo_c1.metric(
                    "Evaluated KOIs",
                    f"{int(_exo_b['N']):,}"
                )
                _exo_c2.metric(
                    "Distinct stellar hosts",
                    f"{int(_exo_b['Hosts']):,}"
                )
                _exo_c3.metric(
                    "Enhanced model features",
                    int(_exo_b["Features"])
                )

                st.markdown(
                    "#### Classification and ranking metrics"
                )

                _exo_higher = _exo_pd.DataFrame({
                    "Metric": [
                        "ROC-AUC",
                        "PR-AUC",
                        "Accuracy",
                        "F1"
                    ],
                    "Physical-only": [
                        float(_exo_a["ROC_AUC"]),
                        float(_exo_a["PR_AUC"]),
                        float(_exo_a["Accuracy"]),
                        float(_exo_a["F1"])
                    ],
                    "Physical + Kepler": [
                        float(_exo_b["ROC_AUC"]),
                        float(_exo_b["PR_AUC"]),
                        float(_exo_b["Accuracy"]),
                        float(_exo_b["F1"])
                    ]
                }).set_index("Metric")

                st.bar_chart(
                    _exo_higher,
                    y_label="Score"
                )
                st.caption(
                    "Higher is better. Both models were "
                    "evaluated using saved host-disjoint "
                    "out-of-fold research predictions."
                )

                st.markdown(
                    "#### Probability-quality metrics"
                )

                _exo_lower = _exo_pd.DataFrame({
                    "Metric": [
                        "Brier score",
                        "Log loss"
                    ],
                    "Physical-only": [
                        float(_exo_a["Brier"]),
                        float(_exo_a["Log_Loss"])
                    ],
                    "Physical + Kepler": [
                        float(_exo_b["Brier"]),
                        float(_exo_b["Log_Loss"])
                    ]
                }).set_index("Metric")

                st.bar_chart(
                    _exo_lower,
                    y_label="Loss"
                )
                st.caption(
                    "Lower is better. Brier score and "
                    "log loss measure probability quality; "
                    "they do not establish that the "
                    "deployed scores are calibrated."
                )

                st.markdown(
                    "#### Complete numerical comparison"
                )

                _exo_display = _exo_pd.DataFrame({
                    "Metric": [
                        "ROC-AUC",
                        "PR-AUC",
                        "Brier score",
                        "Log loss",
                        "Accuracy",
                        "F1"
                    ],
                    "Physical-only": [
                        float(_exo_a["ROC_AUC"]),
                        float(_exo_a["PR_AUC"]),
                        float(_exo_a["Brier"]),
                        float(_exo_a["Log_Loss"]),
                        float(_exo_a["Accuracy"]),
                        float(_exo_a["F1"])
                    ],
                    "Physical + Kepler": [
                        float(_exo_b["ROC_AUC"]),
                        float(_exo_b["PR_AUC"]),
                        float(_exo_b["Brier"]),
                        float(_exo_b["Log_Loss"]),
                        float(_exo_b["Accuracy"]),
                        float(_exo_b["F1"])
                    ]
                })

                st.dataframe(
                    _exo_display.style.format({
                        "Physical-only": "{:.6f}",
                        "Physical + Kepler": "{:.6f}"
                    }),
                    hide_index=True,
                    width="stretch"
                )

                st.info(
                    "Research finding: the enhanced "
                    "14-feature model outperformed the "
                    "13-feature baseline across all six "
                    "reported aggregate metrics. These "
                    "are internal cross-validation "
                    "results, not independent external "
                    "confirmation of exoplanets."
                )

        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(
                "Unable to display the scientific "
                f"comparison: {exc}"
            )

    # --------------------------------------------------------
    # RESEARCH VALIDATION RESULTS
    # --------------------------------------------------------

    st.divider()

    st.subheader("Research Validation Results")

    st.markdown(
        "The following results are read directly from "
        "the saved host-disjoint out-of-fold research "
        "evaluation. They are not recalculated using "
        "the deployed classifier."
    )

    research_metrics = metadata.get(
        "research_oof_metrics",
        {}
    )

    if (
        isinstance(research_metrics, dict)
        and len(research_metrics) > 0
    ):

        metric_items = list(
            research_metrics.items()
        )

        metric_columns = st.columns(
            min(4, len(metric_items))
        )

        for metric_index, (
            metric_name,
            metric_value
        ) in enumerate(metric_items):

            metric_column = metric_columns[
                metric_index % len(metric_columns)
            ]

            metric_label = (
                str(metric_name)
                .replace("_", " ")
                .replace("-", " ")
                .upper()
            )

            with metric_column:

                if (
                    isinstance(metric_value, (int, float))
                    and not isinstance(metric_value, bool)
                ):

                    st.metric(
                        metric_label,
                        f"{metric_value:.4f}"
                    )

                else:

                    st.metric(
                        metric_label,
                        str(metric_value)
                    )

    else:

        st.info(
            "Research evaluation metrics are not "
            "available in the installed metadata."
        )

    st.caption(
        "These metrics describe research validation "
        "performance. They do not measure the accuracy "
        "of individual deployed predictions."
    )

    # --------------------------------------------------------
    # ASTRONOMICAL FEATURE DOCUMENTATION
    # --------------------------------------------------------

    st.divider()

    st.subheader("Astronomical Model Features")

    st.markdown(
        "The following variables are drawn from "
        "the feature specification used by the "
        "installed classification model."
    )

    feature_rows = [
        {
            "No.": index,
            "Feature": feature_name
        }
        for index, feature_name in enumerate(
            FEATURES,
            start=1
        )
    ]

    st.dataframe(
        feature_rows,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Feature names are reproduced directly from "
        "the installed FEATURES configuration. "
        "Definitions and measurement units should "
        "be checked against the source data dictionary."
    )


    # EXORANK_STAGE_14E92K_GLOBAL_SHAP
    # --------------------------------------------------------
    # EXPLAINABLE AI — GLOBAL SHAP ANALYSIS
    # --------------------------------------------------------

    st.divider()

    st.subheader("Explainable AI | Global SHAP Analysis")

    st.markdown(
        "Explore how the frozen XGBoost classifier uses "
        "astronomical features when scoring NASA Kepler "
        "Objects of Interest."
    )

    st.info(
        "This is a descriptive explanation of model "
        "behaviour on a sample of NASA CANDIDATE records. "
        "It is not independent held-out validation, "
        "a causal analysis, or evidence of planetary "
        "confirmation."
    )

    st.caption(
        "SHAP contributions are measured in raw model "
        "log-odds, not probability percentage points. "
        "The classifier's scores are not independently "
        "calibrated confirmation probabilities."
    )

    global_shap_sample_size = st.slider(
        "NASA candidates to explain",
        min_value=50,
        max_value=500,
        value=200,
        step=50,
        key="exorank_global_shap_sample_size",
    )

    if st.button(
        "Generate global SHAP explanations",
        key="exorank_global_shap_generate",
    ):
        try:
            from exorank_live_ranking import (
                load_live_nasa_ranking,
            )
            from exorank_xai import (
                explain_catalogue_sample,
            )

            with st.spinner(
                "Loading cached NASA catalogue and "
                "calculating global SHAP..."
            ):
                global_catalogue, global_retrieved_at = (
                    load_live_nasa_ranking()
                )

                global_result = explain_catalogue_sample(
                    global_catalogue,
                    sample_size=int(global_shap_sample_size),
                    random_state=42,
                )

            st.session_state[
                "exorank_global_shap_result"
            ] = global_result

            st.session_state[
                "exorank_global_shap_retrieved_at"
            ] = global_retrieved_at

        except Exception as exc:
            st.session_state.pop(
                "exorank_global_shap_result",
                None,
            )
            st.session_state.pop(
                "exorank_global_shap_retrieved_at",
                None,
            )
            st.error(
                "Unable to generate global SHAP "
                f"explanations: {exc}"
            )

    global_result = st.session_state.get(
        "exorank_global_shap_result"
    )

    if global_result is not None:
        import matplotlib.pyplot as plt
        import shap

        st.markdown("#### Global explanation summary")

        shap_col1, shap_col2, shap_col3 = st.columns(3)

        shap_col1.metric(
            "Explained records",
            int(global_result["sample_size"]),
        )

        shap_col2.metric(
            "Complete-feature records",
            int(global_result["complete_record_count"]),
        )

        shap_col3.metric(
            "Maximum SHAP additivity error",
            f'{global_result["max_additivity_error"]:.2e}',
        )

        st.caption(
            "Reproducible random sample (seed 42), "
            "restricted to complete-feature NASA "
            "CANDIDATE records. Catalogue retrieval: "
            + str(
                st.session_state.get(
                    "exorank_global_shap_retrieved_at",
                    "Unknown",
                )
            )
        )

        st.markdown("#### Global feature importance")

        st.caption(
            "Mean absolute SHAP measures the average "
            "magnitude of each feature's contribution "
            "to the model's raw log-odds output."
        )

        global_importance = global_result["importance"]

        st.bar_chart(
            global_importance.set_index("Feature")[
                "Mean absolute SHAP"
            ],
            horizontal=True,
        )

        with st.expander(
            "View global SHAP importance values",
            expanded=False,
        ):
            st.dataframe(
                global_importance,
                hide_index=True,
                width="stretch",
            )

        st.markdown("#### SHAP beeswarm")

        st.caption(
            "Each point represents a sampled candidate. "
            "Horizontal position shows the signed SHAP "
            "contribution in raw log-odds; colour represents "
            "the feature value. These associations do not "
            "establish physical causation."
        )

        global_fig = None

        try:
            shap.plots.beeswarm(
                global_result["plot_explanation"],
                max_display=14,
                show=False,
            )

            global_fig = plt.gcf()
            global_fig.set_size_inches(11, 8)

            st.pyplot(
                global_fig,
                clear_figure=False,
            )

        except Exception as exc:
            st.error(
                "Unable to render SHAP beeswarm: "
                f"{exc}"
            )

        finally:
            if global_fig is not None:
                plt.close(global_fig)

        st.caption(
            "Scientific limitations: feature dependence, "
            "selection effects, observational uncertainty, "
            "class imbalance and the composition of the "
            "NASA candidate sample can affect these "
            "explanations. SHAP describes the fitted model, "
            "not the underlying astrophysical mechanism."
        )

    # --------------------------------------------------------
    # VALIDATION METHODOLOGY
    # --------------------------------------------------------

    st.divider()

    st.subheader("Validation Methodology")

    validation_col1, validation_col2 = st.columns(2)

    with validation_col1:

        with st.container(border=True):

            st.markdown(
                "**Host-disjoint evaluation**"
            )

            st.write(
                "Research validation separates stellar "
                "hosts across training and validation "
                "folds. This reduces the risk of "
                "shared-host information contaminating "
                "evaluation results."
            )

    with validation_col2:

        with st.container(border=True):

            st.markdown(
                "**Full-cohort model refitting**"
            )

            st.write(
                "After research evaluation, the deployed "
                "classifier is refitted using the complete "
                "research cohort. Its deployed predictions "
                "are distinct from out-of-fold validation "
                "predictions."
            )

    # --------------------------------------------------------
    # SCIENTIFIC INTERPRETATION
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Scientific Interpretation & Limitations"
    )

    st.markdown(
        "**ExoRank classification scores** describe "
        "similarity to the confirmed-planet class "
        "under the fitted classifier. They should not "
        "be interpreted as independently calibrated "
        "confirmation probabilities."
    )

    st.markdown(
        "**NASA catalogue dispositions** remain "
        "separate from model predictions. ExoRank "
        "does not modify official NASA catalogue "
        "classifications."
    )

    st.markdown(
        "**Habitability and orbital interpretation** "
        "require additional physical evidence. "
        "A high classification score does not "
        "establish habitability. Illustrative orbital "
        "visualisations are not dynamical validation."
    )

    # --------------------------------------------------------
    # TECHNICAL METADATA
    # --------------------------------------------------------

    st.divider()

    st.subheader(
        "Technical Metadata & Reproducibility"
    )

    st.markdown(
        "The original research metadata remains "
        "available for technical inspection."
    )

    with st.expander(
        "View Original Model Metadata",
        expanded=False
    ):

        st.json({
            "model": "XGBoost",
            "training_KOIs": metadata["training_rows"],
            "stellar_hosts": metadata["training_hosts"],
            "features": FEATURES,
            "research_oof_metrics": metadata[
                "research_oof_metrics"
            ]
        })

    st.caption(
        "ExoRank | University of Hertfordshire | "
        "DSP | NASA Exoplanet Archive"
    )


st.divider()

st.caption(
    "ExoRank | Research Prototype | "
    "NASA Exoplanet Archive"
)
