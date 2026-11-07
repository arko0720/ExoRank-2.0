import math
import numpy as np
from scipy.optimize import minimize_scalar

BKJD_OFFSET = 2454833.0


def normalize_phase(value, tolerance=1e-10):
    """Normalise periodic phase to [0, 1)."""
    value = float(value)

    if not math.isfinite(value):
        raise ValueError("Phase must be finite.")

    phase = value % 1.0

    if phase >= 1.0 - tolerance:
        return 0.0

    return phase


def transit_phase(observation_bkjd, epoch_bkjd, period_days):
    """Transit-referenced phase."""
    t = float(observation_bkjd)
    t0 = float(epoch_bkjd)
    period = float(period_days)

    if not all(math.isfinite(v) for v in (t, t0, period)):
        raise ValueError("Times and period must be finite.")

    if period <= 0:
        raise ValueError("Period must be positive.")

    return normalize_phase((t - t0) / period)


def approximate_conjunction_phase(eccentricity, omega_deg):
    """Analytical inferior-conjunction approximation."""
    e = float(eccentricity)
    omega = math.radians(float(omega_deg))

    if not 0 <= e < 1:
        raise ValueError("Invalid eccentricity.")

    f = math.pi / 2 - omega

    E = math.atan2(
        math.sqrt(1 - e * e) * math.sin(f),
        e + math.cos(f)
    )

    M = E - e * math.sin(E)

    return normalize_phase(M / (2 * math.pi))


def numerical_midtransit_phase(
    inclination,
    eccentricity,
    semi_major_axis,
    omega,
    ascending_node=0.0,
    samples=2048
):
    """
    Find the front-side local minimum of projected
    star–planet separation using the existing
    ExoRank Keplerian orbital solver.

    Returns None when no front-side conjunction
    can be identified.
    """
    from exorank_orbit import orbital_state

    if samples < 128:
        raise ValueError("At least 128 samples required.")

    phases = np.linspace(
        0.0, 1.0, samples, endpoint=False
    )

    def separation_squared(phase):
        state = orbital_state(
            phase=normalize_phase(phase),
            inclination=inclination,
            eccentricity=eccentricity,
            semi_major_axis=semi_major_axis,
            omega=omega,
            ascending_node=ascending_node
        )

        x = float(state["x"])
        y = float(state["y"])
        z = float(state["z"])

        if z <= 0:
            return float("inf")

        return x*x + y*y

    values = np.array(
        [separation_squared(p) for p in phases]
    )

    finite = np.isfinite(values)

    if not finite.any():
        return None

    # Locate all sampled local minima, including wraparound.
    candidate_indices = []

    for i in range(samples):
        if not finite[i]:
            continue

        previous = values[(i - 1) % samples]
        following = values[(i + 1) % samples]

        if values[i] <= previous and values[i] <= following:
            candidate_indices.append(i)

    if not candidate_indices:
        candidate_indices = [int(np.argmin(values))]

    candidates = []
    step = 1.0 / samples

    for index in candidate_indices:

        centre = float(phases[index])

        result = minimize_scalar(
            separation_squared,
            bounds=(centre - step, centre + step),
            method="bounded",
            options={"xatol": 1e-13}
        )

        if result.success and math.isfinite(result.fun):
            candidates.append(
                (float(result.fun), normalize_phase(result.x))
            )

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])

    return candidates[0][1]


def orbital_phase_from_transit(
    observation_bkjd,
    epoch_bkjd,
    period_days,
    inclination,
    eccentricity,
    semi_major_axis,
    omega,
    ascending_node=0.0
):
    """Convert observed transit phase to orbital mean phase."""
    relative_phase = transit_phase(
        observation_bkjd,
        epoch_bkjd,
        period_days
    )

    conjunction_phase = numerical_midtransit_phase(
        inclination=inclination,
        eccentricity=eccentricity,
        semi_major_axis=semi_major_axis,
        omega=omega,
        ascending_node=ascending_node
    )

    if conjunction_phase is None:
        raise ValueError(
            "No front-side conjunction could be determined."
        )

    return normalize_phase(
        relative_phase + conjunction_phase
    )
