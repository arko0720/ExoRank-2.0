
"""Physical orbital calculations for ExoRank.

All orbital distances are physical AU values.

The two-body approximation neglects planetary mass unless supplied.
Uncertainties are first-order propagated estimates.
No eccentricity or orbital orientation is invented.
"""

import math

# SI constants
G = 6.67430e-11
M_SUN = 1.98847e30
M_EARTH = 5.9722e24
R_SUN = 6.957e8
R_EARTH = 6.371e6
AU = 1.495978707e11
DAY = 86400.0


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def semi_major_axis_au(
    period_days,
    stellar_mass_solar,
    planet_mass_earth=0.0
):
    """Two-body Kepler-law semi-major axis in AU."""

    period = _positive(period_days, "Orbital period")
    stellar_mass = _positive(
        stellar_mass_solar, "Stellar mass"
    )

    planet_mass = float(planet_mass_earth)

    if not math.isfinite(planet_mass) or planet_mass < 0:
        raise ValueError("Planet mass must be finite and nonnegative")

    total_mass_kg = (
        stellar_mass * M_SUN
        + planet_mass * M_EARTH
    )

    period_seconds = period * DAY

    a_m = (
        G * total_mass_kg * period_seconds**2
        / (4.0 * math.pi**2)
    ) ** (1.0 / 3.0)

    return a_m / AU


def semi_major_axis_with_uncertainty(
    period_days,
    stellar_mass_solar,
    period_err_plus=None,
    period_err_minus=None,
    mass_err_plus=None,
    mass_err_minus=None
):
    """Return derived AU and asymmetric first-order uncertainties.

    Negative lower-error catalogue conventions are accepted.
    Missing uncertainties remain None rather than being set to zero.
    Planet mass is neglected.
    """

    period = _positive(period_days, "Orbital period")
    mass = _positive(stellar_mass_solar, "Stellar mass")

    a = semi_major_axis_au(period, mass)

    def propagated(dp, dm):
        if dp is None or dm is None:
            return None

        dp = abs(float(dp))
        dm = abs(float(dm))

        if not all(map(math.isfinite, [dp, dm])):
            return None

        return a * math.sqrt(
            (2.0 * dp / (3.0 * period))**2
            + (dm / (3.0 * mass))**2
        )

    # For a monotonically increasing function, the positive
    # and negative uncertainties use the corresponding sides.
    plus = propagated(period_err_plus, mass_err_plus)
    minus = propagated(period_err_minus, mass_err_minus)

    return {
        "a_au": a,
        "a_err_plus_au": plus,
        "a_err_minus_au": minus,
        "method": "Two-body Kepler's third law",
        "provenance": "Derived from catalogue period and stellar mass",
        "planet_mass_included": False
    }


def planet_star_radius_ratio(
    planet_radius_earth,
    stellar_radius_solar
):
    """Dimensionless physical planet-to-star radius ratio."""

    rp = _positive(planet_radius_earth, "Planet radius")
    rs = _positive(stellar_radius_solar, "Stellar radius")

    return (rp * R_EARTH) / (rs * R_SUN)


def transit_cycle_phase(
    time_bkjd,
    transit_epoch_bkjd,
    period_days
):
    """Fractional transit cycle phase in [0, 1).

    Inputs must share the same BKJD time convention.
    Zero corresponds to the reference transit epoch,
    not necessarily true anomaly zero.
    """

    period = _positive(period_days, "Orbital period")

    t = float(time_bkjd)
    t0 = float(transit_epoch_bkjd)

    if not math.isfinite(t) or not math.isfinite(t0):
        raise ValueError("Transit times must be finite")

    return ((t - t0) / period) % 1.0


def orbital_solution_status(
    eccentricity=None,
    argument_periastron_deg=None,
    inclination_deg=None
):
    """Classify availability of orbital geometry."""

    def finite_or_none(x):
        if x is None:
            return None
        value = float(x)
        return value if math.isfinite(value) else None

    e = finite_or_none(eccentricity)
    omega = finite_or_none(argument_periastron_deg)
    inc = finite_or_none(inclination_deg)

    if e is not None and not (0 <= e < 1):
        raise ValueError("Eccentricity must be in [0, 1)")

    if e is None:
        return "ECCENTRICITY_UNCONSTRAINED"

    if omega is None:
        return "ORIENTATION_INCOMPLETE"

    if inc is None:
        return "INCLINATION_UNAVAILABLE"

    return "ELEMENTS_AVAILABLE_NODE_UNSPECIFIED"
