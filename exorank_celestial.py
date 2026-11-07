
"""
ExoRank celestial-coordinate visualisation.

Coordinates:
Equatorial right ascension and declination, in degrees.

The Cartesian coordinates are direction cosines on a
unit celestial sphere, not physical distances.
"""

import numpy as np
import plotly.graph_objects as go


def equatorial_unit_vector(ra_deg, dec_deg):
    """Convert RA/Dec to a unit Cartesian direction vector."""

    ra = np.deg2rad(float(ra_deg))
    dec = np.deg2rad(float(dec_deg))

    x = np.cos(dec) * np.cos(ra)
    y = np.cos(dec) * np.sin(ra)
    z = np.sin(dec)

    return np.array([x, y, z], dtype=float)


def celestial_figure(ra_deg, dec_deg, object_name="KOI host star"):
    """Create an interactive celestial sphere."""

    ra_deg = float(ra_deg)
    dec_deg = float(dec_deg)

    if not (0 <= ra_deg <= 360):
        raise ValueError("RA must be between 0 and 360 degrees.")

    if not (-90 <= dec_deg <= 90):
        raise ValueError("Dec must be between -90 and 90 degrees.")

    direction = equatorial_unit_vector(ra_deg, dec_deg)

    u = np.linspace(0, 2*np.pi, 72)
    v = np.linspace(-np.pi/2, np.pi/2, 36)

    X = np.outer(np.cos(u), np.cos(v))
    Y = np.outer(np.sin(u), np.cos(v))
    Z = np.outer(np.ones_like(u), np.sin(v))

    fig = go.Figure()

    # Transparent unit celestial sphere
    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            opacity=0.08,
            colorscale=[
                [0, "#24476a"],
                [1, "#24476a"]
            ],
            showscale=False,
            hoverinfo="skip",
            name="Celestial sphere"
        )
    )

    # Celestial equator
    t = np.linspace(0, 2*np.pi, 361)

    fig.add_trace(
        go.Scatter3d(
            x=np.cos(t),
            y=np.sin(t),
            z=np.zeros_like(t),
            mode="lines",
            line=dict(color="#56b4e9", width=4),
            name="Celestial equator",
            hoverinfo="skip"
        )
    )

    # Reference axes
    for label, endpoint, color in [
        ("RA 0°", [1, 0, 0], "#a0aec0"),
        ("RA 90°", [0, 1, 0], "#a0aec0"),
        ("North celestial pole", [0, 0, 1], "#a0aec0")
    ]:
        fig.add_trace(
            go.Scatter3d(
                x=[0, endpoint[0]],
                y=[0, endpoint[1]],
                z=[0, endpoint[2]],
                mode="lines",
                line=dict(
                    color=color,
                    width=2,
                    dash="dot"
                ),
                name=label,
                showlegend=False,
                hoverinfo="skip"
            )
        )

    # Direction vector to selected star
    fig.add_trace(
        go.Scatter3d(
            x=[0, direction[0]],
            y=[0, direction[1]],
            z=[0, direction[2]],
            mode="lines",
            line=dict(
                color="#ffcb58",
                width=7
            ),
            name="Host-star direction",
            hoverinfo="skip"
        )
    )

    # Host-star marker
    fig.add_trace(
        go.Scatter3d(
            x=[direction[0]],
            y=[direction[1]],
            z=[direction[2]],
            mode="markers+text",
            marker=dict(
                size=8,
                color="#ffcb58"
            ),
            text=[object_name],
            textposition="top center",
            name=object_name,
            hovertemplate=(
                f"{object_name}<br>"
                f"RA: {ra_deg:.6f}°<br>"
                f"Dec: {dec_deg:+.6f}°"
                "<extra></extra>"
            )
        )
    )

    # Observer
    fig.add_trace(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[0],
            mode="markers",
            marker=dict(
                size=5,
                color="#ffffff"
            ),
            name="Observer",
            hoverinfo="skip"
        )
    )

    # North and south celestial poles
    fig.add_trace(
        go.Scatter3d(
            x=[0, 0],
            y=[0, 0],
            z=[1, -1],
            mode="markers+text",
            marker=dict(
                size=4,
                color="#8ecae6"
            ),
            text=["NCP", "SCP"],
            textposition="top center",
            name="Celestial poles",
            hoverinfo="skip"
        )
    )

    fig.update_layout(
        height=440,
        margin=dict(l=0, r=0, t=20, b=0),
        paper_bgcolor="#071426",
        font=dict(color="#dce8f5"),
        legend=dict(
            orientation="h",
            x=0,
            y=1.04,
            font=dict(size=10)
        ),
        scene=dict(
            bgcolor="#071426",
            aspectmode="cube",
            xaxis=dict(
                title="X",
                range=[-1.15, 1.15],
                showbackground=False
            ),
            yaxis=dict(
                title="Y",
                range=[-1.15, 1.15],
                showbackground=False
            ),
            zaxis=dict(
                title="Z",
                range=[-1.15, 1.15],
                showbackground=False
            ),
            camera=dict(
                eye=dict(x=1.5, y=-1.7, z=1.2),
                up=dict(x=0, y=0, z=1)
            )
        )
    )

    return fig, direction
