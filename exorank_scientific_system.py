
"""Scientifically constrained system representation for ExoRank.

This module prepares observational and derived data for
visualisation. It does not invent orbital geometry or
interpret false-positive signals as planets.
"""

import math
import pandas as pd

from exorank_scientific_catalogue import fetch_host_parameters


def finite_number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def build_scientific_system(kepid, frame=None):
    """Build a host representation without invented trajectories.

    frame may be supplied for deterministic testing.
    """

    host_id = int(kepid)

    if frame is None:
        frame = fetch_host_parameters(host_id)

    if frame.empty:
        raise ValueError("No NASA records for selected host")

    if frame["kepoi_name"].duplicated().any():
        raise ValueError("Duplicate KOI identifiers")

    if not frame["kepid"].astype(int).eq(host_id).all():
        raise ValueError("Host identifier mismatch")

    objects = []
    confirmed_count = 0
    false_positive_count = 0

    for _, row in frame.iterrows():

        disposition = str(row["nasa_disposition"])
        a_au = finite_number(row["a_au"])
        period = finite_number(row["period_days"])

        if a_au is not None and a_au <= 0:
            a_au = None

        if period is not None and period <= 0:
            period = None

        confirmed = disposition == "CONFIRMED"
        false_positive = disposition == "FALSE POSITIVE"

        if confirmed:
            confirmed_count += 1
        elif false_positive:
            false_positive_count += 1

        eccentricity = finite_number(row["eccentricity"])
        inclination = finite_number(row["inclination_deg"])
        omega = finite_number(row["argument_periastron_deg"])

        # Geometry must be constrained before a complete
        # trajectory is eligible for reconstruction.
        geometry_complete = (
            confirmed
            and a_au is not None
            and period is not None
            and eccentricity is not None
            and 0 <= eccentricity < 1
            and inclination is not None
            and omega is not None
        )

        # Even this is insufficient for a uniquely oriented
        # three-dimensional orbit without a reference for
        # longitude of ascending node.
        full_3d_supported = False

        if confirmed:
            representation = "CONFIRMED_PHYSICAL_PARAMETERS"
        elif false_positive:
            representation = "FALSE_POSITIVE_SIGNAL"
        else:
            representation = "UNCONFIRMED_SIGNAL"

        objects.append({
            "kepoi_name": str(row["kepoi_name"]),
            "kepler_name": (
                str(row["kepler_name"])
                if pd.notna(row["kepler_name"])
                else None
            ),
            "nasa_disposition": disposition,
            "representation": representation,
            "period_days": period,
            "transit_epoch_bkjd": finite_number(
                row["transit_epoch_bkjd"]
            ),
            "semi_major_axis_au": (
                a_au if confirmed else None
            ),
            "hypothetical_scale_au": (
                a_au if not confirmed else None
            ),
            "a_source": row["a_source"],
            "eccentricity": (
                eccentricity if confirmed else None
            ),
            "inclination_deg": (
                inclination if confirmed else None
            ),
            "argument_periastron_deg": (
                omega if confirmed else None
            ),
            "planet_radius_earth": (
                finite_number(row["planet_radius_earth"])
                if confirmed else None
            ),
            "planet_star_radius_ratio": (
                finite_number(row["planet_star_radius_ratio"])
                if confirmed else None
            ),
            "geometry_status": row["geometry_status"],
            "geometry_elements_available": geometry_complete,
            "full_3d_orbit_supported": full_3d_supported,
            "trajectory_authorized": False,
            "published_match_status": row["published_match_status"]
        })

    return {
        "kepid": host_id,
        "total_koi_signals": len(objects),
        "confirmed_planets": confirmed_count,
        "false_positive_signals": false_positive_count,
        "objects": objects,
        "visualisation_policy": {
            "physical_distances_in_au": True,
            "invented_eccentricity": False,
            "invented_periastron": False,
            "invented_orbital_phase": False,
            "false_positive_planet_animation": False,
            "trajectory_animation_enabled": False
        },
        "description": (
            "NASA-supported physical parameters and transit "
            "ephemerides. Spatial trajectories are withheld "
            "until sufficient orbital geometry and an explicit "
            "reference frame are established."
        )
    }
