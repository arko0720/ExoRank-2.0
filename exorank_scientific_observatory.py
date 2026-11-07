
"""Scientific observatory component for ExoRank.

Displays NASA-supported physical orbital parameters without
inventing trajectories or treating false positives as planets.
"""

import pandas as pd
import streamlit as st

from exorank_scientific_system import build_scientific_system


def render_scientific_observatory(kepid):
    """Render physical system information for one Kepler host."""

    system = build_scientific_system(int(kepid))

    st.subheader("Scientific Orbital Observatory")

    st.caption(
        "NASA Exoplanet Archive orbital parameters and "
        "physically derived quantities."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "KOI signals",
        system["total_koi_signals"]
    )

    c2.metric(
        "Confirmed planets",
        system["confirmed_planets"]
    )

    c3.metric(
        "False-positive signals",
        system["false_positive_signals"]
    )

    frame = pd.DataFrame(system["objects"])

    confirmed = frame[
        frame["nasa_disposition"] == "CONFIRMED"
    ].copy()

    false_positives = frame[
        frame["nasa_disposition"] == "FALSE POSITIVE"
    ].copy()

    if not confirmed.empty:

        st.markdown("#### Confirmed planetary parameters")

        display = confirmed[
            [
                "kepoi_name",
                "kepler_name",
                "period_days",
                "semi_major_axis_au",
                "eccentricity",
                "inclination_deg",
                "planet_radius_earth",
                "geometry_status"
            ]
        ].rename(columns={
            "kepoi_name": "KOI",
            "kepler_name": "Planet",
            "period_days": "Period (days)",
            "semi_major_axis_au": "Semi-major axis (AU)",
            "eccentricity": "Eccentricity",
            "inclination_deg": "Inclination (deg)",
            "planet_radius_earth": "Radius (Earth radii)",
            "geometry_status": "Geometry status"
        })

        st.dataframe(
            display,
            width="stretch",
            hide_index=True
        )

        chart_data = confirmed[
            [
                "kepler_name",
                "semi_major_axis_au"
            ]
        ].dropna()

        if not chart_data.empty:

            st.markdown("#### Physical orbital distances")

            st.bar_chart(
                chart_data.set_index("kepler_name"),
                y="semi_major_axis_au"
            )

    if not false_positives.empty:

        st.markdown("#### False-positive transit signals")

        st.dataframe(
            false_positives[
                [
                    "kepoi_name",
                    "period_days",
                    "representation",
                    "hypothetical_scale_au"
                ]
            ],
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Hypothetical orbital scales are mathematical "
            "consequences of the signal period under a "
            "two-body orbit hypothesis; they do not establish "
            "the existence of a planet."
        )

    st.markdown("#### Scientific interpretation")

    st.info(system["description"])

    st.caption(
        "Orbital distances use published or derived "
        "NASA-supported parameters. Unconstrained "
        "orbital elements are not invented, and "
        "instantaneous positions are not "
        "observationally reconstructed."
    )

    return system
