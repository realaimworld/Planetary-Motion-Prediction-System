
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from datetime import datetime, date, timedelta
from skyfield.api import load
from skyfield import almanac

import matplotlib.pyplot as plt
from matplotlib.patches import Circle


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SolarVision 3D",
    page_icon="🌞",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #080d1b;
    color: white;
}
[data-testid="stMetric"] {
    background: #151e32;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263653;
}
h1, h2, h3 {
    color: #FFD43B;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD ASTRONOMICAL DATA
# =====================================================

@st.cache_resource
def load_astronomy():

    ts = load.timescale()
    eph = load("de421.bsp")

    return ts, eph


with st.spinner("Loading astronomical ephemeris..."):
    ts, eph = load_astronomy()

earth = eph["earth"]
sun = eph["sun"]
moon = eph["moon"]


# =====================================================
# CONSTANTS
# =====================================================

SOLAR_LIMIT = 1.6
LUNAR_LIMIT = 1.5


# =====================================================
# ASTRONOMICAL FUNCTIONS
# =====================================================

def angular_separation(body1, body2, t):

    observer = earth.at(t)

    a = observer.observe(body1).apparent()
    b = observer.observe(body2).apparent()

    ra1, dec1, _ = a.radec()
    ra2, dec2, _ = b.radec()

    ra1 = ra1.radians
    dec1 = dec1.radians

    ra2 = ra2.radians
    dec2 = dec2.radians

    cosine = (
        np.sin(dec1) * np.sin(dec2)
        + np.cos(dec1) * np.cos(dec2)
        * np.cos(ra1 - ra2)
    )

    cosine = np.clip(cosine, -1, 1)

    return np.degrees(np.arccos(cosine))


def angular_radius(body, t):

    observer = earth.at(t)

    if body == "sun":
        obj = sun
        radius = 695700

    else:
        obj = moon
        radius = 1737.4

    apparent = observer.observe(obj).apparent()

    distance = apparent.distance().km

    return np.degrees(
        np.arcsin(min(1, radius / distance))
    )


# =====================================================
# MOON PHASE EVENTS
# =====================================================

def get_phase_events(start_date, end_date):

    start = ts.from_datetime(
        datetime.combine(
            start_date,
            datetime.min.time()
        ).replace(tzinfo=__import__("datetime").timezone.utc)
    )

    end = ts.from_datetime(
        datetime.combine(
            end_date + timedelta(days=1),
            datetime.min.time()
        ).replace(tzinfo=__import__("datetime").timezone.utc)
    )

    phase_function = almanac.moon_phases(eph)

    times, phases = almanac.find_discrete(
        start,
        end,
        phase_function
    )

    names = {
        0: "New Moon",
        1: "First Quarter",
        2: "Full Moon",
        3: "Last Quarter"
    }

    return [
        (t, names[int(p)])
        for t, p in zip(times, phases)
    ]


# =====================================================
# SOLAR ECLIPSE PREDICTION
# =====================================================

def predict_solar(start_date, end_date):

    results = []

    events = get_phase_events(
        start_date,
        end_date
    )

    for t, phase in events:

        if phase != "New Moon":
            continue

        separation = angular_separation(
            sun, moon, t
        )

        sr = angular_radius("sun", t)
        mr = angular_radius("moon", t)

        if separation <= sr + mr:

            if separation <= abs(mr - sr):

                if mr > sr:
                    kind = "Possible Total Solar"
                else:
                    kind = "Possible Annular Solar"

            else:
                kind = "Possible Partial Solar"

            results.append({
                "Date": t.utc_datetime(),
                "Type": kind,
                "Separation": separation,
                "Sun Radius": sr,
                "Moon Radius": mr
            })

    return results


# =====================================================
# LUNAR ECLIPSE PREDICTION
# =====================================================

def predict_lunar(start_date, end_date):

    results = []

    events = get_phase_events(
        start_date,
        end_date
    )

    for t, phase in events:

        if phase != "Full Moon":
            continue

        sun_moon = angular_separation(
            sun, moon, t
        )

        separation = 180 - sun_moon

        sr = angular_radius("sun", t)
        mr = angular_radius("moon", t)

        if separation <= LUNAR_LIMIT:

            if separation < 0.35:
                kind = "Possible Total Lunar"

            elif separation < 0.8:
                kind = "Possible Partial Lunar"

            else:
                kind = "Possible Penumbral Lunar"

            results.append({
                "Date": t.utc_datetime(),
                "Type": kind,
                "Separation": separation,
                "Sun Radius": sr,
                "Moon Radius": mr
            })

    return results


# =====================================================
# ECLIPSE VISUALIZATION
# =====================================================

def draw_solar_eclipse():

    fig, ax = plt.subplots(figsize=(8, 5))

    fig.patch.set_facecolor("#080d1b")
    ax.set_facecolor("#080d1b")

    sun_circle = Circle(
        (0, 0),
        1,
        color="#FFD43B"
    )

    corona = Circle(
        (0, 0),
        1.15,
        fill=False,
        edgecolor="orange",
        linewidth=5,
        alpha=0.4
    )

    moon_circle = Circle(
        (0.5, 0.15),
        0.42,
        color="#080d1b",
        ec="white"
    )

    ax.add_patch(corona)
    ax.add_patch(sun_circle)
    ax.add_patch(moon_circle)

    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.4, 1.4)

    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title(
        "SOLAR ECLIPSE SIMULATION",
        color="white"
    )

    return fig


def draw_lunar_eclipse():

    fig, ax = plt.subplots(figsize=(8, 5))

    fig.patch.set_facecolor("#080d1b")
    ax.set_facecolor("#080d1b")

    earth = Circle(
        (-1.2, 0),
        0.55,
        color="#2476B8"
    )

    shadow = Circle(
        (0.3, 0),
        0.85,
        color="#33334F",
        alpha=0.8
    )

    moon = Circle(
        (0.3, 0),
        0.28,
        color="#A83232",
        ec="white"
    )

    ax.add_patch(shadow)
    ax.add_patch(earth)
    ax.add_patch(moon)

    ax.text(-1.2, -0.85, "EARTH",
            color="white", ha="center")

    ax.text(0.3, -0.5, "MOON",
            color="white", ha="center")

    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-1.5, 1.5)

    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title(
        "LUNAR ECLIPSE SIMULATION",
        color="white"
    )

    return fig


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🌞 SolarVision 3D")

st.sidebar.markdown("---")

st.sidebar.subheader("Prediction Settings")

start_date = st.sidebar.date_input(
    "Start Date",
    date(2027, 1, 1)
)

end_date = st.sidebar.date_input(
    "End Date",
    date(2030, 12, 31)
)

eclipse_type = st.sidebar.selectbox(
    "Eclipse Category",
    [
        "All Eclipses",
        "Solar Eclipses",
        "Lunar Eclipses"
    ]
)

if start_date > end_date:

    st.sidebar.error(
        "Start date must be before end date."
    )

    st.stop()

if (end_date - start_date).days > 365 * 30:

    st.sidebar.error(
        "Maximum prediction period is 30 years."
    )

    st.stop()


# =====================================================
# HEADER
# =====================================================

st.title("🌞 SOLARVISION 3D")

st.markdown(
    "### Eclipse Prediction and Astronomical Simulation System"
)

st.markdown(
    "Astronomical prediction dashboard powered by Skyfield, NumPy and Plotly."
)

st.markdown("---")


# =====================================================
# CALCULATE PREDICTIONS
# =====================================================

with st.spinner("Calculating eclipse candidates..."):

    if eclipse_type in [
        "All Eclipses",
        "Solar Eclipses"
    ]:

        solar_results = predict_solar(
            start_date,
            end_date
        )

    else:
        solar_results = []

    if eclipse_type in [
        "All Eclipses",
        "Lunar Eclipses"
    ]:

        lunar_results = predict_lunar(
            start_date,
            end_date
        )

    else:
        lunar_results = []


solar_df = pd.DataFrame(solar_results)
lunar_df = pd.DataFrame(lunar_results)

total_solar = len(solar_results)
total_lunar = len(lunar_results)
total_eclipses = total_solar + total_lunar


# =====================================================
# DASHBOARD METRICS
# =====================================================

st.subheader("📊 Prediction Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Candidates",
    total_eclipses
)

c2.metric(
    "Solar Candidates",
    total_solar
)

c3.metric(
    "Lunar Candidates",
    total_lunar
)

c4.metric(
    "Prediction Period",
    f"{(end_date - start_date).days} Days"
)

st.markdown("---")


# =====================================================
# PREDICTION TABLES
# =====================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "☀️ Solar Predictions",
    "🌕 Lunar Predictions",
    "📅 Eclipse Timeline",
    "🪐 Simulations"
])


with tab1:

    st.subheader("Solar Eclipse Candidates")

    if not solar_df.empty:

        st.dataframe(
            solar_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Solar Predictions CSV",
            solar_df.to_csv(index=False),
            "solar_predictions.csv",
            "text/csv"
        )

    else:

        st.info("No solar eclipse candidates found.")


with tab2:

    st.subheader("Lunar Eclipse Candidates")

    if not lunar_df.empty:

        st.dataframe(
            lunar_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Lunar Predictions CSV",
            lunar_df.to_csv(index=False),
            "lunar_predictions.csv",
            "text/csv"
        )

    else:

        st.info("No lunar eclipse candidates found.")


# =====================================================
# TIMELINE
# =====================================================

with tab3:

    st.subheader("📅 Eclipse Prediction Timeline")

    timeline_data = []

    for e in solar_results:

        timeline_data.append({
            "Date": e["Date"],
            "Category": "Solar Eclipse",
            "Type": e["Type"]
        })

    for e in lunar_results:

        timeline_data.append({
            "Date": e["Date"],
            "Category": "Lunar Eclipse",
            "Type": e["Type"]
        })

    if timeline_data:

        timeline_df = pd.DataFrame(
            timeline_data
        ).sort_values("Date")

        fig = px.scatter(
            timeline_df,
            x="Date",
            y="Category",
            color="Category",
            hover_data=["Type"],
            color_discrete_map={
                "Solar Eclipse": "#FFD43B",
                "Lunar Eclipse": "#4C9AFF"
            },
            title="Solar and Lunar Eclipse Timeline"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#080d1b",
            plot_bgcolor="#080d1b",
            height=500
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info("No timeline data available.")


# =====================================================
# SIMULATION
# =====================================================

with tab4:

    st.subheader("🪐 Eclipse Visualizations")

    sim_choice = st.selectbox(
        "Select Simulation",
        [
            "Solar Eclipse",
            "Lunar Eclipse"
        ]
    )

    if sim_choice == "Solar Eclipse":

        st.pyplot(
            draw_solar_eclipse(),
            use_container_width=True
        )

        st.info(
            "Schematic visualization of the Moon passing "
            "in front of the Sun. Not an event-specific simulation."
        )

    else:

        st.pyplot(
            draw_lunar_eclipse(),
            use_container_width=True
        )

        st.info(
            "Schematic visualization of Earth's shadow "
            "falling on the Moon."
        )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#8996AD">

<h3>🌞 SOLARVISION 3D</h3>

<p>Eclipse Predictor and Astronomical Simulator</p>

<p>Powered by Python | Skyfield | NumPy | Plotly</p>

<p>Research and educational visualization project</p>

</div>
""", unsafe_allow_html=True)
