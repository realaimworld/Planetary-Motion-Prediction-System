
"""
SolarVision 3D - Eclipse Predictor and Simulator

Features:
1. Solar eclipse candidate prediction.
2. Lunar eclipse candidate prediction.
3. Animated solar eclipse simulation.
4. Animated lunar eclipse simulation.
5. Eclipse prediction timeline.
6. Skyfield astronomical calculations.
7. NumPy and Matplotlib visualization.

Install:
    python -m pip install skyfield numpy matplotlib

Run:
    python eclipse_predictor.py
    python eclipse_predictor.py --type solar
    python eclipse_predictor.py --type lunar
    python eclipse_predictor.py --plot
    python eclipse_predictor.py --simulate solar
    python eclipse_predictor.py --simulate lunar
"""

import argparse
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon

from skyfield.api import load
from skyfield import almanac


# ==================================================
# LOAD ASTRONOMICAL DATA
# ==================================================

print("Loading astronomical ephemeris...")

ts = load.timescale()
eph = load("de421.bsp")

earth = eph["earth"]
sun = eph["sun"]
moon = eph["moon"]


# ==================================================
# CONFIGURATION
# ==================================================

SOLAR_ALIGNMENT_LIMIT = 1.6
LUNAR_ALIGNMENT_LIMIT = 1.5

ANIMATION_FRAMES = 180
ANIMATION_INTERVAL = 35


# ==================================================
# DATE CONVERSION
# ==================================================

def convert_date(date_string):

    date = datetime.strptime(
        date_string,
        "%Y-%m-%d"
    ).replace(tzinfo=timezone.utc)

    return ts.from_datetime(date)


# ==================================================
# ANGULAR SEPARATION
# ==================================================

def angular_separation(body1, body2, t):

    observer = earth.at(t)

    apparent1 = observer.observe(body1).apparent()
    apparent2 = observer.observe(body2).apparent()

    ra1, dec1, _ = apparent1.radec()
    ra2, dec2, _ = apparent2.radec()

    ra1 = ra1.radians
    dec1 = dec1.radians

    ra2 = ra2.radians
    dec2 = dec2.radians

    cosine = (
        np.sin(dec1) * np.sin(dec2)
        +
        np.cos(dec1) * np.cos(dec2)
        * np.cos(ra1 - ra2)
    )

    cosine = np.clip(cosine, -1, 1)

    return np.degrees(np.arccos(cosine))


# ==================================================
# ANGULAR RADIUS
# ==================================================

def angular_radius(body, t):

    observer = earth.at(t)

    if body == "sun":
        obj = sun
        radius = 695700

    elif body == "moon":
        obj = moon
        radius = 1737.4

    else:
        raise ValueError("Unknown celestial body")

    apparent = observer.observe(obj).apparent()

    distance = apparent.distance().km

    angle = np.arcsin(
        min(1, radius / distance)
    )

    return np.degrees(angle)


# ==================================================
# MOON PHASE EVENTS
# ==================================================

def get_moon_phase_events(start_date, end_date):

    start = convert_date(start_date)
    end = convert_date(end_date)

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
        {
            "time": t,
            "phase": names[int(p)]
        }
        for t, p in zip(times, phases)
    ]


# ==================================================
# SOLAR ECLIPSE PREDICTION
# ==================================================

def predict_solar_eclipses(start_date, end_date):

    print("\nSearching for solar eclipses...")

    events = get_moon_phase_events(
        start_date,
        end_date
    )

    eclipses = []

    for event in events:

        if event["phase"] != "New Moon":
            continue

        t = event["time"]

        separation = angular_separation(
            sun, moon, t
        )

        sr = angular_radius("sun", t)
        mr = angular_radius("moon", t)

        if separation <= sr + mr:

            if separation <= abs(mr - sr):

                if mr > sr:
                    kind = "Possible Total Solar Eclipse"
                else:
                    kind = "Possible Annular Solar Eclipse"

            else:
                kind = "Possible Partial Solar Eclipse"

            eclipses.append({
                "date": t.utc_strftime(
                    "%Y-%m-%d %H:%M UTC"
                ),
                "type": kind,
                "separation": separation,
                "sun_radius": sr,
                "moon_radius": mr
            })

    return eclipses


# ==================================================
# LUNAR ECLIPSE PREDICTION
# ==================================================

def predict_lunar_eclipses(start_date, end_date):

    print("\nSearching for lunar eclipses...")

    events = get_moon_phase_events(
        start_date,
        end_date
    )

    eclipses = []

    for event in events:

        if event["phase"] != "Full Moon":
            continue

        t = event["time"]

        sun_moon = angular_separation(
            sun, moon, t
        )

        separation = 180 - sun_moon

        sr = angular_radius("sun", t)
        mr = angular_radius("moon", t)

        if separation <= LUNAR_ALIGNMENT_LIMIT:

            if separation < 0.35:
                kind = "Possible Total Lunar Eclipse"

            elif separation < 0.8:
                kind = "Possible Partial Lunar Eclipse"

            else:
                kind = "Possible Penumbral Lunar Eclipse"

            eclipses.append({
                "date": t.utc_strftime(
                    "%Y-%m-%d %H:%M UTC"
                ),
                "type": kind,
                "separation": separation,
                "sun_radius": sr,
                "moon_radius": mr
            })

    return eclipses


# ==================================================
# DISPLAY PREDICTIONS
# ==================================================

def display_results(eclipses, title):

    print("\n======================================")
    print("          SOLARVISION 3D")
    print("       " + title)
    print("======================================")

    if not eclipses:
        print("No eclipse candidates found.")

    for i, e in enumerate(eclipses, 1):

        print(f"\nCandidate {i}")

        print("Date:", e["date"])
        print("Type:", e["type"])

        print(
            "Angular separation:",
            round(e["separation"], 5),
            "degrees"
        )

        print(
            "Sun radius:",
            round(e["sun_radius"], 5),
            "degrees"
        )

        print(
            "Moon radius:",
            round(e["moon_radius"], 5),
            "degrees"
        )

    print("\n======================================")


# ==================================================
# ECLIPSE TIMELINE
# ==================================================

def plot_eclipse_timeline(solar, lunar):

    fig, ax = plt.subplots(figsize=(12, 6))

    solar_dates = [
        datetime.strptime(
            e["date"],
            "%Y-%m-%d %H:%M UTC"
        )
        for e in solar
    ]

    lunar_dates = [
        datetime.strptime(
            e["date"],
            "%Y-%m-%d %H:%M UTC"
        )
        for e in lunar
    ]

    if solar_dates:
        ax.scatter(
            solar_dates,
            [2] * len(solar_dates),
            color="orange",
            s=110,
            label="Solar Candidates"
        )

    if lunar_dates:
        ax.scatter(
            lunar_dates,
            [1] * len(lunar_dates),
            color="blue",
            s=110,
            label="Lunar Candidates"
        )

    ax.set_yticks([1, 2])

    ax.set_yticklabels([
        "Lunar Eclipse",
        "Solar Eclipse"
    ])

    ax.set_title(
        "SolarVision 3D - Eclipse Prediction Timeline"
    )

    ax.set_xlabel("Date")
    ax.grid(alpha=0.3)
    ax.legend()

    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


# ==================================================
# SOLAR ECLIPSE ANIMATION
# ==================================================

def simulate_solar_eclipse(eclipse):

    print("\nStarting solar eclipse simulation...")

    fig, ax = plt.subplots(figsize=(10, 7))

    fig.patch.set_facecolor("#080d1b")
    ax.set_facecolor("#080d1b")

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-1.8, 1.8)

    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title(
        "SOLARVISION 3D - SOLAR ECLIPSE",
        color="white",
        fontsize=16
    )

    # Normalize apparent angular sizes.
    moon_scale = (
        eclipse["moon_radius"] /
        eclipse["sun_radius"]
    )

    # Schematic impact parameter.
    impact = min(
        0.8,
        eclipse["separation"] /
        eclipse["sun_radius"]
    )

    # Sun
    sun_circle = Circle(
        (0, 0),
        1,
        color="#FFD43B",
        zorder=2
    )

    ax.add_patch(sun_circle)

    # Corona
    corona = Circle(
        (0, 0),
        1.12,
        fill=False,
        edgecolor="orange",
        linewidth=5,
        alpha=0.3
    )

    ax.add_patch(corona)

    # Moon
    moon_circle = Circle(
        (-2.2, impact),
        moon_scale,
        color="#080d1b",
        ec="#AAAAAA",
        linewidth=1.5,
        zorder=3
    )

    ax.add_patch(moon_circle)

    ax.text(
        0, 1.4,
        "SUN",
        color="yellow",
        ha="center"
    )

    ax.text(
        -2, 0.9,
        "MOON",
        color="white",
        ha="center"
    )

    info = ax.text(
        0, -1.5,
        "",
        color="white",
        ha="center",
        fontsize=11
    )

    positions = np.linspace(
        -2.2, 2.2,
        ANIMATION_FRAMES
    )

    def update(frame):

        x = positions[frame]

        moon_circle.center = (
            x,
            impact
        )

        if abs(x) > 1 + moon_scale:
            stage = "Before / After Eclipse"

        elif abs(x) > abs(1 - moon_scale):
            stage = "Partial Eclipse"

        elif moon_scale >= 1:
            stage = "Total Eclipse"

        else:
            stage = "Annular Eclipse"

        info.set_text(
            f"{stage} | "
            f"Candidate: {eclipse['date']}"
        )

        return moon_circle, info

    animation = FuncAnimation(
        fig,
        update,
        frames=ANIMATION_FRAMES,
        interval=ANIMATION_INTERVAL,
        blit=True,
        repeat=True
    )

    plt.show()

    return animation


# ==================================================
# LUNAR ECLIPSE ANIMATION
# ==================================================

def simulate_lunar_eclipse(eclipse):

    print("\nStarting lunar eclipse simulation...")

    fig, ax = plt.subplots(figsize=(11, 7))

    fig.patch.set_facecolor("#080d1b")
    ax.set_facecolor("#080d1b")

    ax.set_xlim(-4, 5)
    ax.set_ylim(-3, 3)

    ax.set_aspect("equal")
    ax.axis("off")

    ax.set_title(
        "SOLARVISION 3D - LUNAR ECLIPSE",
        color="white",
        fontsize=16
    )

    # Earth
    earth_circle = Circle(
        (-2, 0),
        0.65,
        color="#2476B8",
        ec="white"
    )

    ax.add_patch(earth_circle)

    # Penumbra
    penumbra = Polygon(
        [
            (-1.35, 0.30),
            (3.8, 1.2),
            (3.8, -1.2),
            (-1.35, -0.30)
        ],
        color="#7777AA",
        alpha=0.2
    )

    ax.add_patch(penumbra)

    # Umbra
    umbra = Polygon(
        [
            (-1.35, 0.30),
            (3.8, 0.08),
            (3.8, -0.08),
            (-1.35, -0.30)
        ],
        color="black",
        alpha=0.95
    )

    ax.add_patch(umbra)

    # Moon
    moon_circle = Circle(
        (-3, 0),
        0.23,
        color="#DDDDDD",
        ec="white",
        zorder=4
    )

    ax.add_patch(moon_circle)

    ax.text(
        -2, -1,
        "EARTH",
        color="white",
        ha="center"
    )

    ax.text(
        2.3, 1.5,
        "PENUMBRA",
        color="#AAAAFF",
        ha="center"
    )

    ax.text(
        2.3, 0,
        "UMBRA",
        color="white",
        ha="center"
    )

    info = ax.text(
        0, -2.2,
        "",
        color="white",
        ha="center"
    )

    positions = np.linspace(
        -3, 4.2,
        ANIMATION_FRAMES
    )

    def update(frame):

        x = positions[frame]

        moon_circle.center = (x, 0)

        if x < -1.35 or x > 3.8:

            stage = "Outside Shadow"
            moon_circle.set_facecolor("#DDDDDD")

        elif abs(x + 1.35) < 0.5:

            stage = "Entering Shadow"
            moon_circle.set_facecolor("#AAAAAA")

        elif abs(x) < 0.5:

            stage = "Inside Umbra - Totality Schematic"
            moon_circle.set_facecolor("#A83232")

        else:

            stage = "Shadow Passage"
            moon_circle.set_facecolor("#9999BB")

        info.set_text(
            f"{stage} | Candidate: {eclipse['date']}"
        )

        return moon_circle, info

    animation = FuncAnimation(
        fig,
        update,
        frames=ANIMATION_FRAMES,
        interval=ANIMATION_INTERVAL,
        blit=True,
        repeat=True
    )

    plt.show()

    return animation


# ==================================================
# MAIN PROGRAM
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="SolarVision 3D Eclipse Predictor"
    )

    parser.add_argument(
        "--start",
        default="2027-01-01"
    )

    parser.add_argument(
        "--end",
        default="2030-12-31"
    )

    parser.add_argument(
        "--type",
        choices=["solar", "lunar", "all"],
        default="all"
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    parser.add_argument(
        "--simulate",
        choices=["solar", "lunar"]
    )

    args = parser.parse_args()

    try:

        start = datetime.strptime(
            args.start, "%Y-%m-%d"
        )

        end = datetime.strptime(
            args.end, "%Y-%m-%d"
        )

        if start > end:
            raise ValueError(
                "Start date must be before end date."
            )

        solar_eclipses = []
        lunar_eclipses = []

        # Solar prediction
        if args.type in ["solar", "all"]:

            solar_eclipses = predict_solar_eclipses(
                args.start,
                args.end
            )

            display_results(
                solar_eclipses,
                "SOLAR ECLIPSE CANDIDATES"
            )

        # Lunar prediction
        if args.type in ["lunar", "all"]:

            lunar_eclipses = predict_lunar_eclipses(
                args.start,
                args.end
            )

            display_results(
                lunar_eclipses,
                "LUNAR ECLIPSE CANDIDATES"
            )

        # Timeline
        if args.plot:

            plot_eclipse_timeline(
                solar_eclipses,
                lunar_eclipses
            )

        # Solar simulation
        if args.simulate == "solar":

            if not solar_eclipses:
                print(
                    "No solar candidates available."
                )

            else:
                simulate_solar_eclipse(
                    solar_eclipses[0]
                )

        # Lunar simulation
        elif args.simulate == "lunar":

            if not lunar_eclipses:
                print(
                    "No lunar candidates available."
                )

            else:
                simulate_lunar_eclipse(
                    lunar_eclipses[0]
                )

    except ValueError as error:

        print("\nERROR:", error)


if __name__ == "__main__":
    main()
