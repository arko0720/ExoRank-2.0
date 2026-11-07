
"""
ExoRank NASA KOI catalogue connector.

Source:
NASA Exoplanet Archive — Kepler Objects of Interest
TAP table: cumulative

The connector returns catalogue values without silently
replacing missing measurements with assumed values.
"""

import io
import re
import requests
import pandas as pd

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

KOI_COLUMNS = [
    "kepoi_name",
    "kepler_name",
    "kepid",
    "koi_disposition",
    "koi_pdisposition",
    "ra",
    "dec",
    "koi_period",
    "koi_sma",
    "koi_incl",
    "koi_eccen",
    "koi_prad",
    "koi_srad",
    "koi_ror",
    "koi_depth",
    "koi_duration",
    "koi_time0bk",
    "koi_teq",
    "koi_steff",
    "koi_slogg"
]


def normalize_koi(value):
    """
    Accepts identifiers such as:
    K00752.01, 752.01, KOI-752.01.
    """
    text = str(value).strip().upper()

    match = re.fullmatch(
        r"(?:KOI[- ]?|K)?0*(\d{1,5})\.(\d{2})",
        text
    )

    if not match:
        raise ValueError(
            "Enter a KOI designation such as K00752.01."
        )

    number = int(match.group(1))
    suffix = match.group(2)

    return f"K{number:05d}.{suffix}"


def fetch_koi(identifier, timeout=30):
    """
    Retrieve one KOI from the NASA Exoplanet Archive.

    Returns a dictionary with native catalogue values.
    Missing values are returned as None.
    """

    koi = normalize_koi(identifier)

    columns = ", ".join(KOI_COLUMNS)

    query = (
        f"SELECT {columns} "
        f"FROM cumulative "
        f"WHERE kepoi_name = '{koi}'"
    )

    response = requests.get(
        TAP_URL,
        params={
            "query": query,
            "format": "csv"
        },
        timeout=timeout
    )

    response.raise_for_status()

    try:
        data = pd.read_csv(io.StringIO(response.text))
    except Exception as exc:
        raise RuntimeError(
            "NASA returned a response that could not "
            "be parsed as a catalogue table."
        ) from exc

    if data.empty:
        raise LookupError(
            f"No NASA KOI record found for {koi}."
        )

    if len(data) != 1:
        raise RuntimeError(
            f"Expected one record for {koi}; "
            f"received {len(data)}."
        )

    row = data.iloc[0]

    record = {}

    for column in KOI_COLUMNS:
        value = row[column]

        if pd.isna(value):
            record[column] = None
        elif hasattr(value, "item"):
            record[column] = value.item()
        else:
            record[column] = value

    return record


def catalogue_summary(record):
    """
    Human-readable summary of retrieved KOI values.
    """

    return {
        "KOI": record.get("kepoi_name"),
        "Kepler name": record.get("kepler_name"),
        "Disposition": record.get("koi_disposition"),
        "RA (degrees)": record.get("ra"),
        "Dec (degrees)": record.get("dec"),
        "Period (days)": record.get("koi_period"),
        "Semi-major axis (AU)": record.get("koi_sma"),
        "Inclination (degrees)": record.get("koi_incl"),
        "Eccentricity": record.get("koi_eccen"),
        "Planet radius (Earth radii)": record.get("koi_prad"),
        "Stellar radius (solar radii)": record.get("koi_srad"),
        "Radius ratio": record.get("koi_ror")
    }
