
"""Illustrative Keplerian animation for ExoRank catalogue hosts.

Confirmed planets may be animated with published eccentricity
or with explicitly assumed e=0 when eccentricity is unknown.

NASA candidate signals may be animated as hypothetical orbits.
False positives and invalid orbital periods are excluded.

No animated position is represented as an observed position.
"""

import math

from exorank_scientific_system import build_scientific_system

COLORS = [
    "#67d9ff", "#ffbd59", "#a99aff", "#79e3ae",
    "#ff799d", "#ffdb68", "#7cc5ff", "#c8a3ff"
]


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def build_animation_catalogue(kepid, system=None):

    if system is None:
        system = build_scientific_system(kepid)

    host_id = int(kepid)

    if int(system["kepid"]) != host_id:
        raise ValueError("Host ID mismatch")

    eligible = []
    excluded = []

    for obj in system["objects"]:

        disposition = str(
            obj.get("nasa_disposition", "")
        ).strip().upper()

        koi = str(obj.get("kepoi_name", "Unknown KOI"))
        published_name = obj.get("kepler_name")

        if disposition == "CONFIRMED":
            name = (
                str(published_name)
                if published_name
                else koi
            )
            a = finite(obj.get("semi_major_axis_au"))
            classification = "CONFIRMED"

        elif disposition == "CANDIDATE":
            name = koi + " [candidate]"
            a = finite(obj.get("hypothetical_scale_au"))
            classification = "CANDIDATE"

        else:
            excluded.append({
                "name": koi,
                "reason": "NOT_CONFIRMED_OR_CANDIDATE"
            })
            continue

        period = finite(obj.get("period_days"))

        if period is None or period <= 0:
            excluded.append({
                "name": koi,
                "reason": "INVALID_PERIOD"
            })
            continue

        if a is None or a <= 0:
            excluded.append({
                "name": koi,
                "reason": "NO_VALID_ORBITAL_SCALE"
            })
            continue

        # Only confirmed planets may use a published
        # eccentricity from the scientific system.
        measured_e = (
            finite(obj.get("eccentricity"))
            if classification == "CONFIRMED"
            else None
        )

        if measured_e is None:
            eccentricity = 0.0
            eccentricity_source = "ASSUMED_CIRCULAR"
        elif 0 <= measured_e < 1:
            eccentricity = measured_e
            eccentricity_source = "NASA_PARAMETER"
        else:
            excluded.append({
                "name": koi,
                "reason": "INVALID_ECCENTRICITY"
            })
            continue

        eligible.append({
            "name": name,
            "kepoi_name": koi,
            "period": period,
            "a_au": a,
            "e": eccentricity,
            "eccentricity_source": eccentricity_source,
            "classification": classification,
            "a_source": obj.get("a_source"),
        })

    eligible.sort(key=lambda p: p["a_au"])

    if not eligible:
        return {
            "kepid": host_id,
            "planets": [],
            "excluded": excluded,
            "source": "NASA Exoplanet Archive",
            "note": "No eligible planetary signals for animation.",
            "assumptions": [],
            "animation_kind": "UNAVAILABLE",
            "observed_positions": False,
            "confirmed_count": 0,
            "candidate_count": 0,
            "assumed_circular_count": 0,
        }

    maximum_extent = max(
        p["a_au"] * (1 + p["e"])
        for p in eligible
    )

    if not math.isfinite(maximum_extent) or maximum_extent <= 0:
        raise ValueError("Invalid orbital extent")

    # Single scaling factor preserves relative distances.
    display_scale = 0.28 / maximum_extent

    planets = []

    for index, p in enumerate(eligible):

        planets.append({
            "name": p["name"],
            "period": p["period"],
            "a": p["a_au"] * display_scale,
            "e": p["e"],
            "radius": 6.0,
            "color": COLORS[index % len(COLORS)],
            "a_au": p["a_au"],
            "kepoi_name": p["kepoi_name"],
            "classification": p["classification"],
            "eccentricity_source": p["eccentricity_source"],
            "a_source": p["a_source"],
        })

    confirmed_count = sum(
        p["classification"] == "CONFIRMED"
        for p in planets
    )

    candidate_count = sum(
        p["classification"] == "CANDIDATE"
        for p in planets
    )

    circular_count = sum(
        p["eccentricity_source"] == "ASSUMED_CIRCULAR"
        for p in planets
    )

    assumptions = [
        "Unknown eccentricities are represented by assumed circular orbits.",
        "Candidate trajectories are hypothetical, not confirmed planets.",
        "Initial phases and screen orientations are illustrative.",
        "Planet markers are not to scale.",
        "The animation does not model gravitational interactions or transit timing variations.",
    ]

    return {
        "kepid": host_id,
        "planets": planets,
        "excluded": excluded,
        "source": "NASA Exoplanet Archive",
        "note": (
            "Illustrative Keplerian orbits. Published parameters "
            "are used where available; unknown eccentricities "
            "are assumed circular. Candidate orbits are hypothetical. "
            "Displayed positions are not observed positions."
        ),
        "assumptions": assumptions,
        "animation_kind": "ILLUSTRATIVE_KEPLERIAN",
        "observed_positions": False,
        "confirmed_count": confirmed_count,
        "candidate_count": candidate_count,
        "assumed_circular_count": circular_count,
        "display_scale_per_au": display_scale,
    }
