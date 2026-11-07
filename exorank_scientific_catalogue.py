
"""NASA scientific parameter connector for ExoRank.

Uses:
- NASA Exoplanet Archive cumulative KOI table
- NASA Exoplanet Archive ps default parameter sets
- ExoRank physical-orbit calculation engine

Published values and derived quantities retain separate provenance.
No missing eccentricities or orientations are fabricated.
"""

import math
import pandas as pd
import requests

from exorank_physical_orbits import (
    semi_major_axis_with_uncertainty,
    orbital_solution_status,
    planet_star_radius_ratio
)

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

KOI_FIELDS = [
    "kepoi_name", "kepid", "kepler_name",
    "koi_disposition", "koi_pdisposition",
    "koi_period", "koi_period_err1", "koi_period_err2",
    "koi_time0bk", "koi_time0bk_err1", "koi_time0bk_err2",
    "koi_smass", "koi_smass_err1", "koi_smass_err2",
    "koi_srad", "koi_prad", "koi_incl",
    "koi_eccen", "koi_longp"
]

PS_FIELDS = [
    "pl_name", "hostname",
    "pl_orbper", "pl_orbpererr1", "pl_orbpererr2",
    "pl_orbsmax", "pl_orbsmaxerr1", "pl_orbsmaxerr2",
    "pl_orbeccen", "pl_orbeccenerr1", "pl_orbeccenerr2",
    "pl_orbincl", "pl_orblper", "pl_tranmid",
    "pl_rade", "st_mass", "default_flag"
]


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def tap_query(sql):
    response = requests.get(
        TAP,
        params={"query": sql, "format": "json"},
        timeout=60
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list):
        raise ValueError("Unexpected NASA TAP response")
    return pd.DataFrame(data)


def fetch_host_parameters(kepid):
    """Retrieve NASA KOIs and exact-name-matched planet solutions."""

    host_id = int(kepid)
    if host_id <= 0:
        raise ValueError("Invalid stellar host identifier")

    koi_sql = (
        f"SELECT {', '.join(KOI_FIELDS)} "
        f"FROM cumulative WHERE kepid = {host_id} "
        "ORDER BY koi_period"
    )

    koi_df = tap_query(koi_sql)

    if koi_df.empty:
        raise LookupError(f"No NASA KOIs for host {host_id}")

    if koi_df["kepoi_name"].duplicated().any():
        raise ValueError("Duplicate NASA KOI identifiers")

    # Only confirmed KOIs with exact Kepler names are eligible
    # for a published planetary-system match.
    confirmed = koi_df[
        koi_df["koi_disposition"].eq("CONFIRMED")
        & koi_df["kepler_name"].notna()
    ]

    names = sorted(
        confirmed["kepler_name"].astype(str).unique()
    )

    ps_df = pd.DataFrame()

    if names:
        quoted = ",".join(
            "'" + name.replace("'", "''") + "'"
            for name in names
        )

        ps_sql = (
            f"SELECT {', '.join(PS_FIELDS)} "
            "FROM ps "
            f"WHERE pl_name IN ({quoted}) "
            "AND default_flag = 1"
        )

        ps_df = tap_query(ps_sql)

        if not ps_df.empty and ps_df["pl_name"].duplicated().any():
            raise ValueError(
                "Multiple default planetary solutions for a name"
            )

    ps_lookup = (
        ps_df.set_index("pl_name").to_dict("index")
        if not ps_df.empty else {}
    )

    records = []

    for _, row in koi_df.iterrows():
        koi = row.to_dict()
        name = koi.get("kepler_name")

        period = number(koi.get("koi_period"))
        mass = number(koi.get("koi_smass"))

        derived = None

        if (
            period is not None and period > 0
            and mass is not None and mass > 0
        ):
            derived = semi_major_axis_with_uncertainty(
                period_days=period,
                stellar_mass_solar=mass,
                period_err_plus=number(koi.get("koi_period_err1")),
                period_err_minus=number(koi.get("koi_period_err2")),
                mass_err_plus=number(koi.get("koi_smass_err1")),
                mass_err_minus=number(koi.get("koi_smass_err2"))
            )

        ps = None
        match_status = "NO_PUBLISHED_MATCH"

        if (
            koi.get("koi_disposition") == "CONFIRMED"
            and isinstance(name, str)
            and name in ps_lookup
        ):
            candidate = ps_lookup[name]
            ps_period = number(candidate.get("pl_orbper"))

            # Period consistency is a sanity check, not an
            # approximate-name matching procedure.
            if (
                period is not None
                and ps_period is not None
                and ps_period > 0
                and abs(ps_period - period) / period < 0.02
            ):
                ps = candidate
                match_status = "EXACT_NAME_PERIOD_CONSISTENT"
            else:
                match_status = "PUBLISHED_PERIOD_CONFLICT"

        published_a = (
            number(ps.get("pl_orbsmax"))
            if ps is not None else None
        )

        if published_a is not None and published_a <= 0:
            published_a = None

        if published_a is not None:
            a_au = published_a
            a_source = "NASA ps default published parameter set"
            a_plus = number(ps.get("pl_orbsmaxerr1"))
            a_minus = number(ps.get("pl_orbsmaxerr2"))
        elif derived is not None:
            a_au = derived["a_au"]
            a_source = "Derived: two-body Kepler law, KOI mass and period"
            a_plus = derived["a_err_plus_au"]
            a_minus = derived["a_err_minus_au"]
        else:
            a_au = None
            a_source = "UNAVAILABLE"
            a_plus = None
            a_minus = None

        # KOI catalogue zeros are not treated as measured e=0.
        eccentricity = (
            number(ps.get("pl_orbeccen"))
            if ps is not None else None
        )

        inclination = (
            number(ps.get("pl_orbincl"))
            if ps is not None else number(koi.get("koi_incl"))
        )

        omega = (
            number(ps.get("pl_orblper"))
            if ps is not None else None
        )

        rp = number(koi.get("koi_prad"))
        rs = number(koi.get("koi_srad"))

        radius_ratio = (
            planet_star_radius_ratio(rp, rs)
            if rp is not None and rp > 0
            and rs is not None and rs > 0
            else None
        )

        records.append({
            "kepoi_name": koi["kepoi_name"],
            "kepid": host_id,
            "kepler_name": name,
            "nasa_disposition": koi.get("koi_disposition"),
            "nasa_pipeline_disposition": koi.get("koi_pdisposition"),
            "period_days": period,
            "period_source": "NASA cumulative",
            "transit_epoch_bkjd": number(koi.get("koi_time0bk")),
            "stellar_mass_solar": mass,
            "planet_radius_earth": rp,
            "stellar_radius_solar": rs,
            "planet_star_radius_ratio": radius_ratio,
            "a_au": a_au,
            "a_err_plus_au": a_plus,
            "a_err_minus_au": a_minus,
            "a_source": a_source,
            "derived_a_au": (
                derived["a_au"] if derived else None
            ),
            "eccentricity": eccentricity,
            "eccentricity_source": (
                "NASA ps default published parameter set"
                if eccentricity is not None
                else "UNCONSTRAINED"
            ),
            "inclination_deg": inclination,
            "argument_periastron_deg": omega,
            "geometry_status": orbital_solution_status(
                eccentricity, omega, inclination
            ),
            "published_match_status": match_status,
            "published_period_days": (
                number(ps.get("pl_orbper"))
                if ps is not None else None
            ),
            "published_transit_epoch_bjd": (
                number(ps.get("pl_tranmid"))
                if ps is not None else None
            ),
            "published_ecc_err_plus": (
                number(ps.get("pl_orbeccenerr1"))
                if ps is not None else None
            ),
            "published_ecc_err_minus": (
                number(ps.get("pl_orbeccenerr2"))
                if ps is not None else None
            )
        })

    return pd.DataFrame(records)
