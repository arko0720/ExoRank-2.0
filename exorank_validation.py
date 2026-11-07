
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import (
    roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score,
    brier_score_loss, log_loss, confusion_matrix
)

RESULTS = Path(__file__).resolve().parent / "research_validation"

@st.cache_data(show_spinner=False)
def load_validation():
    manifests = sorted(RESULTS.glob("reconstruction_manifest_*.json"))
    if not manifests:
        raise FileNotFoundError("Research reconstruction manifest missing.")
    import json
    manifest = json.loads(manifests[-1].read_text(encoding="utf-8"))
    if not manifest.get("original_metrics_reproduced", False):
        raise ValueError("Research reconstruction is not verified.")
    stamp = manifests[-1].stem.replace("reconstruction_manifest_", "")
    def read(prefix):
        return pd.read_csv(RESULTS / f"{prefix}_{stamp}.csv")
    oof = read("SECTION_20_8_FULL_COHORT_OOF")
    summary = read("SECTION_20_8_FULL_COHORT_SUMMARY")
    folds = read("SECTION_20_8_FULL_COHORT_FOLDS")
    return oof, summary, folds

def render_validation():
    st.divider()
    st.header("Independent Research Validation")
    st.caption(
        "Five-fold host-disjoint out-of-fold (OOF) evaluation on "
        "5,206 labelled NASA Kepler KOIs. Every OOF prediction was "
        "generated without training on its validation stellar host. "
        "This is within-cohort validation, not an external survey test."
    )

    oof, summary, folds = load_validation()
    y = oof["Label"].to_numpy(dtype=int)

    names = {
        "A_Physical": "Physical only · 13 features",
        "B_Physical_Kepler": "Physical + Kepler · 14 features"
    }
    colors = {
        "A_Physical": "#3974a8",
        "B_Physical_Kepler": "#db853e"
    }

    st.subheader("Research model comparison")
    view = summary.copy()
    view["Model"] = view["Model"].map(names)
    st.dataframe(
        view[["Model", "N", "Hosts", "Features",
              "ROC_AUC", "PR_AUC", "Brier", "Log_Loss",
              "Accuracy", "F1"]],
        hide_index=True,
        width="stretch"
    )

    a = summary.set_index("Model").loc["A_Physical"]
    b = summary.set_index("Model").loc["B_Physical_Kepler"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC · Kepler", f"{b['ROC_AUC']:.6f}",
              delta=f"{b['ROC_AUC']-a['ROC_AUC']:+.6f}")
    c2.metric("Average precision", f"{b['PR_AUC']:.6f}",
              delta=f"{b['PR_AUC']-a['PR_AUC']:+.6f}")
    c3.metric("Brier score", f"{b['Brier']:.6f}",
              delta=f"{b['Brier']-a['Brier']:+.6f}",
              delta_color="inverse")
    c4.metric("Log loss", f"{b['Log_Loss']:.6f}",
              delta=f"{b['Log_Loss']-a['Log_Loss']:+.6f}",
              delta_color="inverse")


    st.subheader("Discrimination and precision–recall")

    st.caption(
        "Host-disjoint out-of-fold predictions. "
        "The zoomed view highlights small differences between "
        "high-performing models; it does not change the metrics."
    )

    curve_view = st.radio(
        "Curve display",
        ["Full range", "Zoomed comparison"],
        index=1,
        horizontal=True,
        key="exorank_roc_pr_view"
    )

    roc_fig = go.Figure()
    pr_fig = go.Figure()

    for key, name in names.items():

        p = oof[key].to_numpy(dtype=float)

        fpr, tpr, _ = roc_curve(y, p)

        precision, recall, _ = precision_recall_curve(
            y, p
        )

        is_kepler = key == "B_Physical_Kepler"

        line_style = dict(
            color=colors[key],
            width=3.5 if is_kepler else 2.8,
            dash="solid" if is_kepler else "dash"
        )

        roc_fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=(
                    f"{name} "
                    f"(AUC {roc_auc_score(y, p):.4f})"
                ),
                line=line_style,
                hovertemplate=(
                    "False positive rate: %{x:.4f}"
                    "<br>True positive rate: %{y:.4f}"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

        pr_fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=(
                    f"{name} "
                    f"(AP {average_precision_score(y, p):.4f})"
                ),
                line=line_style,
                hovertemplate=(
                    "Recall: %{x:.4f}"
                    "<br>Precision: %{y:.4f}"
                    "<extra>%{fullData.name}</extra>"
                )
            )
        )

    # Reference lines
    roc_fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line=dict(
                color="rgba(180,180,180,0.6)",
                dash="dot",
                width=1.5
            )
        )
    )

    pr_fig.add_hline(
        y=float(y.mean()),
        line_dash="dot",
        line_color="rgba(180,180,180,0.6)"
    )

    common_layout = dict(
        height=500,
        margin=dict(
            t=105,
            b=55,
            l=55,
            r=15
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="left",
            x=0,
            font=dict(size=10)
        ),
        hovermode="closest"
    )

    roc_fig.update_layout(
        **common_layout,
        xaxis_title="False positive rate",
        yaxis_title="True positive rate"
    )

    pr_fig.update_layout(
        **common_layout,
        xaxis_title="Recall",
        yaxis_title="Precision"
    )

    if curve_view == "Zoomed comparison":

        roc_fig.update_xaxes(
            range=[0, 0.20]
        )

        roc_fig.update_yaxes(
            range=[0.75, 1.005]
        )

        pr_fig.update_xaxes(
            range=[0.50, 1.00]
        )

        pr_fig.update_yaxes(
            range=[0.75, 1.005]
        )

        st.caption(
            "Zoomed axes: ROC FPR 0–0.20 and TPR 0.75–1; "
            "PR recall 0.50–1 and precision 0.75–1. "
            "Use Full range to inspect the complete curves."
        )

    else:

        roc_fig.update_xaxes(range=[0, 1])
        roc_fig.update_yaxes(range=[0, 1.005])

        pr_fig.update_xaxes(range=[0, 1])
        pr_fig.update_yaxes(range=[0, 1.005])

    left, right = st.columns(2)

    with left:
        st.markdown("**ROC curve**")
        st.plotly_chart(
            roc_fig,
            width="stretch"
        )

    with right:
        st.markdown("**Precision–recall curve**")
        st.plotly_chart(
            pr_fig,
            width="stretch"
        )

    st.caption(
        "ROC-AUC measures discrimination across classification "
        "thresholds. Average precision summarises the "
        "precision–recall curve. Both are computed using "
        "the original host-disjoint OOF predictions."
    )

    st.subheader("OOF ranking effectiveness")
    ks = [10, 25, 50, 100, 250, 500]
    rows = []
    for key, name in names.items():
        ordered = oof.sort_values(
            [key, "KOI_Name"],
            ascending=[False, True],
            kind="mergesort"
        )
        total_positives = int(ordered["Label"].sum())
        for k in ks:
            confirmed = int(ordered.head(k)["Label"].sum())
            rows.append({
                "Model": name, "K": k,
                "Confirmed in top K": confirmed,
                "Precision@K": confirmed/k,
                "Recall@K": confirmed/total_positives
            })
    ranking = pd.DataFrame(rows)
    st.dataframe(ranking, hide_index=True, width="stretch")

    rank_fig = go.Figure()
    for name in names.values():
        subset = ranking[ranking["Model"] == name]
        key = next(k for k,v in names.items() if v == name)
        rank_fig.add_trace(go.Scatter(
            x=subset["K"], y=subset["Precision@K"],
            mode="lines+markers", name=name,
            line=dict(color=colors[key], width=3)
        ))
    rank_fig.update_layout(
        xaxis_title="Top K ranked KOIs",
        yaxis_title="Precision@K",
        yaxis=dict(range=[0.97,1.005], tickformat='.1%'),
        height=380, margin=dict(t=20, b=30)
    )
    st.plotly_chart(rank_fig, width="stretch")
    st.caption(
        "Precision@K measures the fraction of NASA-confirmed objects "
        "among the top K OOF scores. It does not count new discoveries. "
        "Recall@K divides confirmed objects in the top K by all 2,190 "
        "confirmed objects in the research cohort."
    )

    st.subheader("OOF probability reliability")
    bins = st.slider("Reliability bins", 5, 20, 10, key="oof_bins")
    reliability = go.Figure()
    reliability.add_trace(go.Scatter(
        x=[0,1], y=[0,1], mode="lines",
        name="Perfect calibration",
        line=dict(color="gray", dash="dash")
    ))
    edges = np.linspace(0,1,bins+1)
    for key, name in names.items():
        p = oof[key].to_numpy(dtype=float)
        indices = np.clip(
            np.digitize(p, edges[1:-1], right=False),
            0, bins-1
        )
        xvals, yvals, counts = [], [], []
        for j in range(bins):
            mask = indices == j
            if mask.any():
                xvals.append(float(p[mask].mean()))
                yvals.append(float(y[mask].mean()))
                counts.append(int(mask.sum()))
        reliability.add_trace(go.Scatter(
            x=xvals, y=yvals, mode="lines+markers",
            name=name,
            marker=dict(size=[max(6,min(18,np.sqrt(n))) for n in counts]),
            line=dict(color=colors[key], width=3)
        ))
    reliability.update_layout(
        xaxis_title="Mean predicted confirmed-class probability",
        yaxis_title="Observed confirmed fraction",
        xaxis=dict(range=[0,1]),
        yaxis=dict(range=[0,1]),
        height=430, margin=dict(t=20,b=30)
    )
    st.plotly_chart(reliability, width="stretch")
    st.caption(
        "Reliability estimates are descriptive and depend on binning. "
        "OOF scores are not probabilities of habitability or proof of "
        "planetary confirmation."
    )

    st.subheader("Host-disjoint fold audit")
    st.dataframe(folds, hide_index=True, width="stretch")
    st.caption(
        f"{len(oof):,} KOIs · {oof['Host'].nunique():,} stellar hosts · "
        f"{oof['Fold'].nunique()} validation folds. "
        "Each stellar host belongs to exactly one validation fold."
    )

    st.subheader("Individual KOI · independent OOF score")
    search = st.text_input(
        "Search research KOI identifier",
        placeholder="Example: K00752.01",
        key="research_oof_search"
    ).strip()
    if search:
        matches = oof[
            oof["KOI_Name"].astype(str).str.contains(
                search, case=False, regex=False, na=False
            )
        ]
        if matches.empty:
            st.info("No matching KOI in the research cohort.")
        else:
            st.dataframe(
                matches[[
                    "KOI_Name", "kepid", "Label", "Fold",
                    "A_Physical", "B_Physical_Kepler"
                ]].head(30),
                hide_index=True,
                width="stretch"
            )

    with st.expander("Download research OOF predictions"):
        st.download_button(
            "Download verified OOF CSV",
            data=oof.to_csv(index=False).encode("utf-8"),
            file_name="ExoRank_verified_host_disjoint_OOF.csv",
            mime="text/csv",
            key="download_research_oof"
        )
