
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
