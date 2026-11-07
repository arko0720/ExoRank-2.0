
"""NASA Exoplanet Archive connector for ExoRank live orbital systems."""

import io
import math
import pandas as pd
import requests
import streamlit as st

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

SYSTEMS = {
    "TRAPPIST-1": "TRAPPIST-1",
    "Kepler-11": "Kepler-11",
}

COLORS = [
    "#67d9ff", "#ffbd59", "#a99aff",
    "#79e3ae", "#ff7896", "#f3d46b",
    "#83b6ff", "#e8a6ff"
]


def _number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_system(system_name):
    """Fetch one default parameter row per planet from NASA's ps table."""

    if system_name not in SYSTEMS:
        raise ValueError("Unsupported planetary system.")

    host = SYSTEMS[system_name]

    # NASA's default_flag identifies the preferred parameter set.
    query = (
        "SELECT pl_name, hostname, pl_orbper, pl_orbsmax, "
        "pl_orbeccen, pl_rade "
        "FROM ps "
        f"WHERE hostname = '{host}' AND default_flag = 1 "
        "ORDER BY pl_orbper"
    )

    response = requests.get(
        TAP_URL,
        params={"query": query, "format": "csv"},
        timeout=35
    )
    response.raise_for_status()

    df = pd.read_csv(io.StringIO(response.text))

    if df.empty:
        raise LookupError(f"No NASA planetary records found for {host}.")

    planets = []
    assumptions = []

    for _, row in df.iterrows():
        name = str(row["pl_name"])
        period = _number(row["pl_orbper"])
        a = _number(row["pl_orbsmax"])
        eccentricity = _number(row["pl_orbeccen"])
        radius = _number(row["pl_rade"])

        if period is None or period <= 0:
            assumptions.append(f"{name}: excluded; orbital period unavailable")
            continue

        if a is None or a <= 0:
            # Rendering-only orbital scale, not an inferred physical AU value.
            a = period ** (2.0 / 3.0)
            assumptions.append(
                f"{name}: semi-major axis unavailable; relative display "
                "scale derived from orbital period"
            )

        if eccentricity is None or not 0 <= eccentricity < 1:
            eccentricity = 0.0
            assumptions.append(
                f"{name}: eccentricity unavailable; circular orbit assumed"
            )

        planets.append({
            "name": name,
            "period": float(period),
            "a": float(a),
            "e": float(eccentricity),
            "radius": (
                max(4.0, min(10.0, 4.0 + radius * 0.65))
                if radius is not None else 6.0
            ),
            "color": COLORS[len(planets) % len(COLORS)]
        })

    if not planets:
        raise ValueError("No planets with valid orbital periods.")

    # The canvas uses a fixed rendering scale. Normalise AU values
    # to fit without changing the relative orbital-size ordering.
    max_a = max(p["a"] * (1 + p["e"]) for p in planets)

    for p in planets:
        p["a"] = p["a"] * 0.28 / max_a

    return {
        "name": system_name,
        "planets": planets,
        "assumptions": assumptions,
        "source": "NASA Exoplanet Archive, ps table, default_flag=1",
        "note": (
            "Catalogue-derived Keplerian illustration. Orbital sizes are "
            "normalised for display; phases are arbitrary and do not "
            "represent observed positions at a specified epoch."
        )
    }
