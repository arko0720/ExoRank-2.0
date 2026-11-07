
import json
import streamlit as st
import streamlit.components.v1 as components
from exorank_live_catalogue import fetch_system
from exorank_catalogue_orbits import load_catalogue, host_summary, find_koi
from exorank_scientific_observatory import render_scientific_observatory


def _render_orbital_animation(planets, catalogue, system_name):
    html = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
* { box-sizing: border-box; }
body {
    margin: 0;
    background: #071426;
    color: #e8f1ff;
    font-family: system-ui, -apple-system, sans-serif;
}
.shell {
    border: 1px solid #263b58;
    border-radius: 15px;
    padding: 18px;
    background: #09192d;
}
.top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}
h2 { margin: 0; font-size: 19px; }
.sub { color: #93a8c1; font-size: 12px; }
.clock {
    font-variant-numeric: tabular-nums;
    font-size: 20px;
    color: #7fe4ff;
    font-weight: 650;
}
canvas {
    width: 100%;
    height: 470px;
    display: block;
    margin-top: 12px;
    border-radius: 12px;
    background: radial-gradient(ellipse at center,#112642,#050d1a 78%);
}
.controls {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
}
button, select {
    background: #152a45;
    color: white;
    border: 1px solid #365171;
    border-radius: 8px;
    padding: 9px 13px;
    cursor: pointer;
}
button:hover { background: #23456c; }
label { font-size: 13px; color: #b6c9df; }
.info {
    display: grid;
    grid-template-columns: repeat(4,1fr);
    gap: 9px;
    margin-top: 13px;
}
.metric {
    background: #11243c;
    padding: 12px;
    border: 1px solid #29415e;
    border-radius: 9px;
}
.metric small {
    color: #9db0c8;
    display: block;
    margin-bottom: 6px;
}
.metric strong { font-size: 16px; }
.legend {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 12px;
}
.legend span { font-size: 12px; }
.dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 5px;
}
.note {
    font-size: 12px;
    line-height: 1.6;
    color: #96aac3;
    margin-top: 15px;
}
@media(max-width:600px) {
    .info { grid-template-columns: repeat(2,1fr); }
    canvas { height: 340px; }
}
</style>
</head>
<body>
<div class="shell">
  <div class="top">
    <div>
      <h2>ExoRank Orbital Simulation</h2>
      <div class="sub">__SYSTEM_SUBTITLE__</div>
    </div>
    <div class="clock" id="clock">Day 0.0000</div>
  </div>

  <canvas id="universe"></canvas>

  <div class="controls">
    <button id="play">Pause</button>
    <button id="reset">Reset</button>
    <label for="speed">Simulation speed</label>
    <select id="speed">
      <option value="0.1">0.1 simulated days/s</option>
      <option value="0.5" selected>0.5 simulated days/s</option>
      <option value="1">1 simulated day/s</option>
      <option value="5">5 simulated days/s</option>
      <option value="20">20 simulated days/s</option>
    </select>
    <label for="planet">Inspect</label>
    <select id="planet"></select>
  </div>

  <div class="info">
    <div class="metric"><small>Selected planet</small><strong id="mname">—</strong></div>
    <div class="metric"><small>Orbital period</small><strong id="mperiod">—</strong></div>
    <div class="metric"><small>Eccentricity</small><strong id="mecc">—</strong></div>
    <div class="metric"><small>Orbital phase</small><strong id="mphase">—</strong></div>
  </div>

  <div class="legend" id="legend"></div>

  <div class="note">
    Orbits follow Kepler's equation with the host star at one focus.
    Orbital sizes are scaled for visualisation; planet markers are not to scale.
    The simulation clock represents model time, not real-time NASA observations.
    __SYSTEM_NOTE__
  </div>
</div>

<script>
const planets = __PLANETS__;
const canvas = document.getElementById("universe");
const ctx = canvas.getContext("2d");

const playButton = document.getElementById("play");
const resetButton = document.getElementById("reset");
const speedSelect = document.getElementById("speed");
const planetSelect = document.getElementById("planet");

let running = true;
let simDays = 0;
let lastTime = null;
let selected = 0;
let stars = [];

planets.forEach((p,i) => {
    const option = document.createElement("option");
    option.value = i;
    option.textContent = p.name;
    planetSelect.appendChild(option);
});

document.getElementById("legend").innerHTML =
    planets.map(p =>
        '<span><i class="dot" style="background:'+p.color+'"></i>'+
        p.name+'</span>'
    ).join("");

function resize() {
    const box = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(box.width*dpr);
    canvas.height = Math.round(box.height*dpr);
    ctx.setTransform(dpr,0,0,dpr,0,0);

    stars = Array.from({length:90},(_,i)=>({
        x: ((i*73.91)%997)/997*box.width,
        y: ((i*137.27)%991)/991*box.height,
        r: 0.35+(i%3)*0.25
    }));
}

function eccentricAnomaly(M,e) {
    let E=M;
    for(let i=0;i<14;i++){
        const f=E-e*Math.sin(E)-M;
        const fp=1-e*Math.cos(E);
        E-=f/fp;
    }
    return E;
}

function position(p,t) {
    const M=((2*Math.PI*t/p.period)%(2*Math.PI)+2*Math.PI)%(2*Math.PI);
    const E=eccentricAnomaly(M,p.e);
    return {
        x:p.a*(Math.cos(E)-p.e),
        y:p.a*Math.sqrt(1-p.e*p.e)*Math.sin(E),
        phase:M/(2*Math.PI)
    };
}

function draw() {
    const w=canvas.clientWidth;
    const h=canvas.clientHeight;
    const cx=w/2;
    const cy=h/2;
    const scale=Math.min(w*0.44,h*0.43)/0.30;

    ctx.clearRect(0,0,w,h);

    stars.forEach(s=>{
        ctx.fillStyle="rgba(205,225,255,0.35)";
        ctx.beginPath();
        ctx.arc(s.x,s.y,s.r,0,2*Math.PI);
        ctx.fill();
    });

    planets.forEach((p,index)=>{
        ctx.beginPath();
        for(let j=0;j<=240;j++){
            const E=2*Math.PI*j/240;
            const x=p.a*(Math.cos(E)-p.e);
            const y=p.a*Math.sqrt(1-p.e*p.e)*Math.sin(E);
            const px=cx+x*scale;
            const py=cy+y*scale;
            if(j===0)ctx.moveTo(px,py);
            else ctx.lineTo(px,py);
        }
        ctx.closePath();
        ctx.strokeStyle=p.color+"65";
        ctx.lineWidth=index===selected?1.8:1;
        ctx.stroke();
    });

    const glow=ctx.createRadialGradient(cx,cy,2,cx,cy,35);
    glow.addColorStop(0,"rgba(255,239,155,0.9)");
    glow.addColorStop(0.35,"rgba(255,183,56,0.4)");
    glow.addColorStop(1,"rgba(255,183,56,0)");
    ctx.fillStyle=glow;
    ctx.beginPath();
    ctx.arc(cx,cy,35,0,2*Math.PI);
    ctx.fill();

    ctx.fillStyle="#ffe4a0";
    ctx.beginPath();
    ctx.arc(cx,cy,9,0,2*Math.PI);
    ctx.fill();

    planets.forEach((p,index)=>{
        const pos=position(p,simDays);
        const x=cx+pos.x*scale;
        const y=cy+pos.y*scale;

        ctx.fillStyle=p.color;
        ctx.beginPath();
        ctx.arc(x,y,p.radius,0,2*Math.PI);
        ctx.fill();

        if(index===selected){
            ctx.strokeStyle="#ffffff";
            ctx.lineWidth=1.5;
            ctx.beginPath();
            ctx.arc(x,y,p.radius+5,0,2*Math.PI);
            ctx.stroke();

            ctx.fillStyle="#e8f1ff";
            ctx.font="12px system-ui";
            ctx.fillText(p.name,x+12,y-12);
        }
    });

    const p=planets[selected];
    const pos=position(p,simDays);

    document.getElementById("clock").textContent=
        "Day "+simDays.toFixed(4);
    document.getElementById("mname").textContent=p.name;
    document.getElementById("mperiod").textContent=p.period.toFixed(2)+" days";
    document.getElementById("mecc").textContent=p.e.toFixed(3);
    document.getElementById("mphase").textContent=
        (pos.phase*360).toFixed(1)+"°";
}

function animate(timestamp){
    if(lastTime===null)lastTime=timestamp;
    const elapsed=Math.min((timestamp-lastTime)/1000,0.1);
    lastTime=timestamp;

    if(running){
        simDays+=elapsed*Number(speedSelect.value);
    }
    draw();
    requestAnimationFrame(animate);
}

playButton.onclick=()=>{
    running=!running;
    playButton.textContent=running?"Pause":"Play";
};

resetButton.onclick=()=>{
    simDays=0;
    lastTime=null;
    draw();
};

planetSelect.onchange=()=>{
    selected=Number(planetSelect.value);
    draw();
};

window.addEventListener("resize",()=>{
    resize();
    draw();
});

resize();
requestAnimationFrame(animate);
</script>
</body>
</html>
"""

    subtitle = (
        "Four-planet illustrative Keplerian system"
        if catalogue is None
        else (f"{system_name} — {len(planets)} illustrative orbital signals" if system_name == "ExoRank Catalogue" else f"{system_name} — {len(planets)} catalogue planets")
    )

    note = (
        "These four planets are illustrative and are not claimed "
        "to form an observed system."
        if catalogue is None
        else (
            (
                "Only confirmed planets with available orbital "
                "parameters are animated. NASA-backed periods, "
                "semi-major axes and eccentricities are used. "
                "Starting phases and screen orientation are "
                "illustrative rather than observed."
            )
            if system_name == "ExoRank Catalogue"
            else (
                "NASA catalogue parameters are used where available. "
                "The orbital phase zero-point is arbitrary; this is not "
                "a time-synchronised reconstruction of observed positions."
            )
        )
    )

    html = html.replace("__SYSTEM_SUBTITLE__", subtitle)
    html = html.replace("__SYSTEM_NOTE__", note)

    html = html.replace("__PLANETS__", json.dumps(planets))

    st.iframe(
        html,
        height=790,
        width="stretch",
        alt="Interactive ExoRank planetary orbital simulation"
    )


def render():
    st.header("Live Planetary System")
    st.caption(
        "Interactive Keplerian orbital simulation. "
        "The initial planets are illustrative, not NASA catalogue reconstructions."
    )

    system_name = st.selectbox(
        "Planetary system",
        ["Illustrative System", "TRAPPIST-1", "Kepler-11", "ExoRank Catalogue"],
        key="exorank_live_system_selector"
    )

    catalogue = None

    if system_name == "ExoRank Catalogue":

        try:
            df = load_catalogue()
            hosts = host_summary(df)

            st.caption(
                f"ExoRank research catalogue: {len(df):,} KOIs "
                f"across {len(hosts):,} stellar hosts."
            )

            search_mode = st.radio(
                "Catalogue selection",
                ["Search by KOI", "Select host"],
                horizontal=True,
                key="exorank_catalogue_search_mode"
            )

            if search_mode == "Search by KOI":

                koi_options = sorted(
                    df["kepoi_name"].astype(str).tolist()
                )

                selected_koi = st.selectbox(
                    "Select KOI",
                    koi_options,
                    key="exorank_live_selected_koi"
                )

                selected_record = find_koi(
                    selected_koi, df=df
                )

                selected_host = int(
                    selected_record["kepid"]
                )

            else:

                host_options = (
                    hosts["kepid"].astype(int).tolist()
                )

                selected_host = st.selectbox(
                    "Select Kepler host ID",
                    host_options,
                    format_func=lambda x: (
                        f"KIC {x} — "
                        f"{int(hosts.loc[hosts['kepid'] == x, 'koi_count'].iloc[0])} KOIs"
                    ),
                    key="exorank_live_selected_host"
                )

            st.subheader(
                f"Host system: KIC {selected_host}"
            )

            st.caption(
                "NASA-supported orbital parameters and "
                "scientific classification of KOI signals."
            )

            display_mode = st.radio(
                "Visualisation mode",
                [
                    "Scientific Observatory",
                    "Illustrative Orbital Animation"
                ],
                horizontal=True,
                key="exorank_catalogue_display_mode"
            )

            if display_mode == "Scientific Observatory":

                render_scientific_observatory(selected_host)

            else:

                from exorank_scientific_animation import (
                    build_animation_catalogue
                )

                with st.spinner(
                    "Preparing NASA-backed orbital animation..."
                ):
                    animation = build_animation_catalogue(
                        selected_host
                    )

                planets = animation["planets"]

                if planets:

                    assert animation["observed_positions"] is False
                    assert (
                        animation["animation_kind"]
                        == "ILLUSTRATIVE_KEPLERIAN"
                    )

                    st.caption(
                        f"{animation['confirmed_count']} confirmed planet(s) · "
                        f"{animation['candidate_count']} hypothetical candidate(s) · "
                        f"{animation['assumed_circular_count']} orbit(s) "
                        "with assumed eccentricity e=0. "
                        "Initial phases and screen orientation are illustrative; "
                        "marker sizes are not to scale."
                    )

                    _render_orbital_animation(
                        planets,
                        animation,
                        "ExoRank Catalogue"
                    )

                else:

                    st.warning(
                        "No confirmed planets with sufficient "
                        "orbital parameters are available for "
                        "this animation."
                    )

                excluded_count = len(animation["excluded"])

                if excluded_count:
                    st.caption(
                        f"{excluded_count} signal(s) excluded "
                        "because of NASA classification or "
                        "missing orbital parameters."
                    )

            # Catalogue modes never fall through into
            # the unrelated legacy illustrative system.
            return

        except Exception as exc:
            st.error(
                "Could not load the scientific observatory "
                f"for this host: {exc}"
            )
            # Never display an illustrative orbit as a
            # fallback for a failed scientific reconstruction.
            return

    elif system_name != "Illustrative System":

        try:
            with st.spinner(
                "Retrieving NASA planetary parameters..."
            ):
                catalogue = fetch_system(system_name)

        except Exception as exc:
            st.error(
                "NASA catalogue retrieval failed. "
                f"Existing illustrative simulation remains available. {exc}"
            )

    planets = [
        {
            "name": "Planet A",
            "period": 4.2,
            "a": 0.055,
            "e": 0.02,
            "radius": 5,
            "color": "#67d9ff"
        },
        {
            "name": "Planet B",
            "period": 9.5,
            "a": 0.095,
            "e": 0.12,
            "radius": 7,
            "color": "#ffbd59"
        },
        {
            "name": "Planet C",
            "period": 22.4,
            "a": 0.17,
            "e": 0.25,
            "radius": 8,
            "color": "#a99aff"
        },
        {
            "name": "Planet D",
            "period": 48.0,
            "a": 0.28,
            "e": 0.08,
            "radius": 9,
            "color": "#79e3ae"
        }
    ]

    if catalogue is not None:
        planets = catalogue["planets"]
        st.caption(
            f'{catalogue["source"]} | {len(planets)} planets'
        )
        st.info(catalogue["note"])

        if catalogue["assumptions"]:
            st.caption(
                "This animation is a model-based illustration. "
                "Orbital phases and display orientation are "
                "not observational reconstructions."
            )


    _render_orbital_animation(planets, catalogue, system_name)
