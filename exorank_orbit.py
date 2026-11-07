
import numpy as np
import plotly.graph_objects as go

# Conversion: solar radius to astronomical units
RSUN_AU = 0.004650467260962157


def orbital_state(
    phase,
    inclination=85.0,
    eccentricity=0.0,
    semi_major_axis=1.0,
    omega=0.0,
    ascending_node=0.0
):
    """
    Star-centred Keplerian orbit.

    Observer lies along the positive Z direction.
    Positive Z means closer to the observer.

    Phase zero is periapsis (mean anomaly = 0).
    """

    phase = float(phase) % 1.0
    e = float(eccentricity)
    a = float(semi_major_axis)

    if not (0 <= e < 1):
        raise ValueError("Invalid eccentricity.")

    if a <= 0:
        raise ValueError("Semi-major axis must be positive.")

    M = 2 * np.pi * phase

    E = M if e < 0.8 else np.pi

    for _ in range(100):
        delta = (
            E - e * np.sin(E) - M
        ) / (
            1 - e * np.cos(E)
        )

        E -= delta

        if abs(delta) < 1e-13:
            break

    nu = 2 * np.arctan2(
        np.sqrt(1 + e) * np.sin(E / 2),
        np.sqrt(1 - e) * np.cos(E / 2)
    )

    r = a * (1 - e * np.cos(E))

    i = np.radians(inclination)
    w = np.radians(omega)
    O = np.radians(ascending_node)

    u = w + nu

    x = r * (
        np.cos(O) * np.cos(u)
        - np.sin(O) * np.sin(u) * np.cos(i)
    )

    y = r * (
        np.sin(O) * np.cos(u)
        + np.cos(O) * np.sin(u) * np.cos(i)
    )

    z = r * np.sin(u) * np.sin(i)

    return {
        "x": float(x),
        "y": float(y),
        "z": float(z),
        "r": float(r),
        "mean_anomaly_deg": float(np.degrees(M) % 360),
        "true_anomaly_deg": float(np.degrees(nu) % 360),
        "orbital_longitude_deg": float(np.degrees(u) % 360)
    }


def circle_overlap_area(R, r, d):
    """
    Exact overlapping area of two circles.

    R: stellar radius
    r: planetary radius
    d: projected centre-to-centre separation
    """

    R = float(R)
    r = float(r)
    d = float(d)

    if R <= 0 or r <= 0:
        return 0.0

    if d >= R + r:
        return 0.0

    if d <= abs(R - r):
        return np.pi * min(R, r) ** 2

    term1 = (d*d + R*R - r*r) / (2*d*R)
    term2 = (d*d + r*r - R*R) / (2*d*r)

    term1 = np.clip(term1, -1, 1)
    term2 = np.clip(term2, -1, 1)

    radical = (
        (-d + R + r)
        * (d + R - r)
        * (d - R + r)
        * (d + R + r)
    )

    area = (
        R*R * np.arccos(term1)
        + r*r * np.arccos(term2)
        - 0.5 * np.sqrt(max(radical, 0.0))
    )

    return float(area)


def transit_flux(
    phase,
    inclination,
    eccentricity,
    semi_major_axis,
    omega,
    ascending_node,
    stellar_radius_solar=1.0,
    radius_ratio=0.012
):
    """
    Uniform-brightness stellar-disc transit model.

    Flux decreases only when:
      1. Planet is in front of star (Z > 0).
      2. Projected discs overlap.

    No limb darkening or stellar variability included.
    """

    state = orbital_state(
        phase,
        inclination,
        eccentricity,
        semi_major_axis,
        omega,
        ascending_node
    )

    Rstar = stellar_radius_solar * RSUN_AU
    Rplanet = radius_ratio * Rstar

    projected_distance = np.hypot(
        state["x"],
        state["y"]
    )

    if state["z"] <= 0:
        return 1.0

    overlap = circle_overlap_area(
        Rstar,
        Rplanet,
        projected_distance
    )

    return float(
        1 - overlap / (np.pi * Rstar**2)
    )


def radial_velocity_shape(
    phase,
    inclination,
    eccentricity,
    omega
):
    """
    Dimensionless stellar reflex radial-velocity shape.

    Does not claim an observed velocity amplitude.
    The sign convention is illustrative.
    """

    e = float(eccentricity)
    M = 2 * np.pi * (float(phase) % 1.0)

    E = M if e < 0.8 else np.pi

    for _ in range(100):
        step = (
            E - e*np.sin(E) - M
        ) / (1 - e*np.cos(E))

        E -= step

        if abs(step) < 1e-13:
            break

    nu = 2*np.arctan2(
        np.sqrt(1+e)*np.sin(E/2),
        np.sqrt(1-e)*np.cos(E/2)
    )

    w = np.radians(omega)
    i = np.radians(inclination)

    return float(
        np.sin(i)
        * (
            np.cos(nu+w)
            + e*np.cos(w)
        )
    )


def orbit_figure(
    phase,
    inclination,
    eccentricity,
    semi_major_axis,
    omega=0.0,
    ascending_node=0.0
):

    phases = np.linspace(0, 1, 361)

    states = [
        orbital_state(
            p,
            inclination,
            eccentricity,
            semi_major_axis,
            omega,
            ascending_node
        )
        for p in phases
    ]

    current = orbital_state(
        phase,
        inclination,
        eccentricity,
        semi_major_axis,
        omega,
        ascending_node
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter3d(
            x=[s["x"] for s in states],
            y=[s["y"] for s in states],
            z=[s["z"] for s in states],
            mode="lines",
            line=dict(
                color="#38bdf8",
                width=6
            ),
            name="Orbital trajectory"
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[0],
            mode="markers",
            marker=dict(
                size=16,
                color="#fbbf24"
            ),
            name="Host star"
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[current["x"]],
            y=[current["y"]],
            z=[current["z"]],
            mode="markers",
            marker=dict(
                size=10,
                color="#60a5fa"
            ),
            name="Planet"
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[0, current["x"]],
            y=[0, current["y"]],
            z=[0, current["z"]],
            mode="lines",
            line=dict(
                color="#94a3b8",
                width=3,
                dash="dash"
            ),
            name="Position vector"
        )
    )

    limit = semi_major_axis * (1 + eccentricity) * 1.15

    fig.update_layout(
        template="plotly_dark",
        height=365,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(
            xaxis=dict(
                title="X (AU)",
                range=[-limit, limit]
            ),
            yaxis=dict(
                title="Y (AU)",
                range=[-limit, limit]
            ),
            zaxis=dict(
                title="Z (AU)",
                range=[-limit, limit]
            ),
            aspectmode="cube",
            bgcolor="#071426",
            camera=dict(
                eye=dict(x=1.6, y=1.4, z=1.1)
            )
        ),
        legend=dict(
            orientation="h",
            y=1.08
        ),
        uirevision="orbital_camera"
    )

    return fig, current


def telemetry_figure(
    phase,
    period_days,
    radius_ratio=0.012,
    inclination=85.0,
    eccentricity=0.0,
    semi_major_axis=0.01684,
    omega=0.0,
    ascending_node=0.0,
    stellar_radius_solar=1.0
):
    """
    Transit and RV curves from the same Keplerian orbit.

    Time zero = periapsis.
    """

    p = np.linspace(0, 1, 1200)

    flux = np.array([
        transit_flux(
            q,
            inclination,
            eccentricity,
            semi_major_axis,
            omega,
            ascending_node,
            stellar_radius_solar,
            radius_ratio
        )
        for q in p
    ])

    rv = np.array([
        radial_velocity_shape(
            q,
            inclination,
            eccentricity,
            omega
        )
        for q in p
    ])

    current_flux = transit_flux(
        phase,
        inclination,
        eccentricity,
        semi_major_axis,
        omega,
        ascending_node,
        stellar_radius_solar,
        radius_ratio
    )

    current_rv = radial_velocity_shape(
        phase,
        inclination,
        eccentricity,
        omega
    )

    current_time = phase * period_days

    # TRANSIT FIGURE

    fig_transit = go.Figure()

    fig_transit.add_trace(
        go.Scatter(
            x=p * period_days,
            y=flux,
            mode="lines",
            line=dict(
                color="#38bdf8",
                width=3
            ),
            name="Geometric transit model"
        )
    )

    fig_transit.add_trace(
        go.Scatter(
            x=[current_time],
            y=[current_flux],
            mode="markers",
            marker=dict(
                size=11,
                color="#f59e0b"
            ),
            name="Current orbital position"
        )
    )

    fig_transit.add_vline(
        x=current_time,
        line_color="#f59e0b",
        line_dash="dash"
    )

    fig_transit.update_layout(
        template="plotly_dark",
        height=175,
        title="Geometry-Based Transit Light Curve",
        xaxis_title="Time since periapsis (days)",
        yaxis_title="Relative stellar flux",
        margin=dict(l=20, r=20, t=45, b=20)
    )

    # RADIAL VELOCITY FIGURE

    fig_rv = go.Figure()

    fig_rv.add_trace(
        go.Scatter(
            x=p * period_days,
            y=rv,
            mode="lines",
            line=dict(
                color="#a78bfa",
                width=3
            ),
            name="Modelled relative RV"
        )
    )

    fig_rv.add_trace(
        go.Scatter(
            x=[current_time],
            y=[current_rv],
            mode="markers",
            marker=dict(
                size=11,
                color="#f59e0b"
            ),
            name="Current orbital position"
        )
    )

    fig_rv.add_vline(
        x=current_time,
        line_color="#f59e0b",
        line_dash="dash"
    )

    fig_rv.update_layout(
        template="plotly_dark",
        height=175,
        title="Keplerian Radial-Velocity Shape",
        xaxis_title="Time since periapsis (days)",
        yaxis_title="Relative RV (arbitrary units)",
        margin=dict(l=20, r=20, t=45, b=20)
    )

    return fig_transit, fig_rv
