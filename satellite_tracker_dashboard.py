"""
SolarVision 3D - Interactive Satellite Orbital Dashboard

Tracks ISS, Hubble and Tiangong using current TLE data from CelesTrak.
Displays Earth, satellite markers, approximate orbital paths, and position
information in an interactive VPython 3D scene.

Install:
    python -m pip install --upgrade skyfield vpython requests

Run:
    python satellite_tracker.py
    python satellite_tracker.py --satellite ISS
    python satellite_tracker.py --refresh
    python satellite_tracker.py --date 2026-12-08T12:00:00

This is an Earth-centred artificial-satellite tracker, not a model of
the eight planets orbiting the Sun.
"""

import argparse
import math
import os
from datetime import datetime, timedelta, timezone

import requests
from skyfield.api import EarthSatellite, load
from vpython import canvas, sphere, vector, color, curve, label, rate, button, distant_light, textures

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TLE_FILE = os.path.join(DATA_DIR, "satellite_tle.txt")
os.makedirs(DATA_DIR, exist_ok=True)

TIMESCALE = load.timescale()
EARTH_RADIUS_KM = 6371.0
EARTH_RADIUS_SCENE = 2.5
ORBIT_SAMPLES = 121
UPDATE_SECONDS = 5

SATELLITES = {
    "ISS": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE",
    },
    "HUBBLE": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?CATNR=20580&FORMAT=TLE",
    },
    "TIANGONG": {
        "url": "https://celestrak.org/NORAD/elements/gp.php?CATNR=48274&FORMAT=TLE",
    },
}

SATELLITE_COLORS = {
    "ISS": vector(1.0, 0.35, 0.25),
    "HST": vector(0.25, 0.9, 1.0),
    "HUBBLE": vector(0.25, 0.9, 1.0),
    "CSS": vector(1.0, 0.8, 0.2),
    "TIANGONG": vector(1.0, 0.8, 0.2),
}


# ---------------------------------------------------------------------
# TLE DOWNLOAD AND LOADING
# ---------------------------------------------------------------------

def download_tle_data():
    print("Downloading current satellite TLE data...")
    all_lines = []

    for satellite_id, details in SATELLITES.items():
        try:
            response = requests.get(details["url"], timeout=20)
            response.raise_for_status()
            lines = [line.strip() for line in response.text.splitlines() if line.strip()]

            if len(lines) >= 3 and lines[1].startswith("1 ") and lines[2].startswith("2 "):
                all_lines.extend(lines[:3])
                print(f"Downloaded: {satellite_id}")
            else:
                print(f"Invalid TLE returned for {satellite_id}")

        except requests.RequestException as exc:
            print(f"Could not download {satellite_id}: {exc}")

    if not all_lines:
        raise RuntimeError(
            "Could not download any TLE data. Check your internet connection."
        )

    with open(TLE_FILE, "w", encoding="utf-8") as file:
        file.write("\n".join(all_lines) + "\n")

    print(f"TLE data saved to: {TLE_FILE}")


def load_satellites(force_refresh=False):
    if force_refresh or not os.path.exists(TLE_FILE):
        download_tle_data()

    with open(TLE_FILE, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    loaded = {}
    index = 0

    while index + 2 < len(lines):
        name, line1, line2 = lines[index:index + 3]

        if not line1.startswith("1 ") or not line2.startswith("2 "):
            index += 1
            continue

        try:
            sat = EarthSatellite(line1, line2, name, TIMESCALE)
            loaded[name.upper()] = sat
        except (ValueError, TypeError) as exc:
            print(f"Skipping invalid TLE for {name}: {exc}")

        index += 3

    if not loaded:
        raise RuntimeError(
            "No valid satellites found in satellite_tle.txt. "
            "Run with --refresh to download fresh data."
        )

    return loaded


# ---------------------------------------------------------------------
# TIME AND ORBIT CALCULATIONS
# ---------------------------------------------------------------------

def parse_datetime(date_string=None):
    if not date_string:
        return datetime.now(timezone.utc)

    try:
        value = datetime.fromisoformat(date_string.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            "Use YYYY-MM-DDTHH:MM:SS, optionally ending in Z."
        ) from exc

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def earth_fixed_position(latitude, longitude, altitude_km):
    """Convert a satellite's subpoint to compressed Earth-centred scene coordinates."""
    lat = math.radians(latitude)
    lon = math.radians(longitude)
    radius = EARTH_RADIUS_SCENE * (
        (EARTH_RADIUS_KM + altitude_km) / EARTH_RADIUS_KM
    )

    return vector(
        radius * math.cos(lat) * math.cos(lon),
        radius * math.sin(lat),
        radius * math.cos(lat) * math.sin(lon),
    )


def get_satellite_information(satellite, date_value):
    t = TIMESCALE.from_datetime(date_value)
    geocentric = satellite.at(t)
    subpoint = geocentric.subpoint()

    latitude = subpoint.latitude.degrees
    longitude = subpoint.longitude.degrees
    altitude = subpoint.elevation.km
    epoch_age = (
        date_value - satellite.epoch.utc_datetime()
    ).total_seconds() / 86400.0

    return {
        "name": satellite.name,
        "latitude": latitude,
        "longitude": longitude,
        "altitude": altitude,
        "epoch_age_days": epoch_age,
        "position": earth_fixed_position(latitude, longitude, altitude),
    }


def orbital_period_minutes(satellite):
    """Estimate period from the TLE mean motion, with a safe fallback."""
    try:
        mean_motion = float(satellite.model.no_kozai)  # radians per minute
        if mean_motion > 0:
            return 2.0 * math.pi / mean_motion
    except (AttributeError, TypeError, ValueError):
        pass
    return 95.0


def make_orbit_points(satellite, centre_time):
    """Sample one orbit around the selected time for an illustrative ground-relative path."""
    period = orbital_period_minutes(satellite)
    half_span = timedelta(minutes=period / 2.0)
    points = []

    for i in range(ORBIT_SAMPLES):
        fraction = i / (ORBIT_SAMPLES - 1)
        sample_time = centre_time - half_span + 2 * half_span * fraction
        info = get_satellite_information(satellite, sample_time)
        points.append(info["position"])

    return points


# ---------------------------------------------------------------------
# VPYTHON DASHBOARD
# ---------------------------------------------------------------------

scene = canvas(
    title="<b>SOLARVISION 3D | SATELLITE ORBITAL DASHBOARD</b>",
    width=1200,
    height=760,
    background=vector(0.015, 0.025, 0.07),
    center=vector(0, 0, 0),
    range=8.5,
    fov=0.8,
)
scene.caption = (
    "\n<b>CONTROLS</b>  Drag: rotate | Scroll: zoom | Shift-drag: pan\n"
    "Choose a satellite below to highlight its orbital track.\n\n"
)

distant_light(direction=vector(-1, -0.5, -1), color=color.white)

# Realistic Earth surface: VPython's built-in Earth map texture.
# Keep the tint white so the texture's ocean and land colors remain natural.
earth = sphere(
    pos=vector(0, 0, 0),
    radius=EARTH_RADIUS_SCENE,
    color=color.white,
    texture={"file": textures.earth, "place": ["all"]},
    shininess=0.32,
    opacity=1.0,
)

# Thin translucent cloud shell. The subtle stucco texture gives the shell
# a broken, cloud-like appearance without hiding the surface map.
cloud_layer = sphere(
    pos=vector(0, 0, 0),
    radius=EARTH_RADIUS_SCENE * 1.008,
    color=vector(0.88, 0.94, 1.0),
    texture=textures.stucco,
    opacity=0.105,
    shininess=0.05,
)

# Blue atmospheric rim just outside the cloud layer.
atmosphere = sphere(
    pos=vector(0, 0, 0),
    radius=EARTH_RADIUS_SCENE * 1.045,
    color=vector(0.20, 0.58, 1.0),
    opacity=0.075,
    shininess=0.0,
)

# A subtle polar cap guide and equatorial reference ring are drawn below.

equator_points = [
    vector(
        EARTH_RADIUS_SCENE * math.cos(2 * math.pi * i / 120),
        0,
        EARTH_RADIUS_SCENE * math.sin(2 * math.pi * i / 120),
    )
    for i in range(121)
]
curve(pos=equator_points, color=vector(0.35, 0.72, 1.0), radius=0.004)

meridian_points = [
    vector(
        0,
        EARTH_RADIUS_SCENE * math.cos(2 * math.pi * i / 120),
        EARTH_RADIUS_SCENE * math.sin(2 * math.pi * i / 120),
    )
    for i in range(121)
]
curve(pos=meridian_points, color=vector(0.32, 0.52, 0.78), radius=0.003)

label(
    pos=vector(0, 3.0, 0),
    text="EARTH",
    color=color.white,
    box=False,
    opacity=0,
    height=16,
)

dashboard_label = label(
    pos=vector(0, 6.2, 0),
    text="Loading satellite data...",
    color=vector(0.85, 0.93, 1.0),
    box=True,
    background=vector(0.025, 0.06, 0.14),
    opacity=0.82,
    height=13,
)

info_label = label(
    pos=vector(0, -5.8, 0),
    text="",
    color=vector(0.85, 0.92, 1.0),
    box=True,
    background=vector(0.025, 0.06, 0.14),
    opacity=0.78,
    height=12,
)

satellites = {}
markers = {}
orbit_curves = {}
satellite_labels = {}
selected_name = None
current_datetime = None


def color_for_satellite(name, index=0):
    upper = name.upper()
    for key, chosen_color in SATELLITE_COLORS.items():
        if key in upper:
            return chosen_color

    palette = [
        vector(1.0, 0.45, 0.25),
        vector(0.25, 0.9, 1.0),
        vector(1.0, 0.8, 0.2),
        vector(0.7, 0.45, 1.0),
    ]
    return palette[index % len(palette)]


def clear_satellite_objects():
    for obj in (
        list(markers.values())
        + list(orbit_curves.values())
        + list(satellite_labels.values())
    ):
        obj.visible = False

    markers.clear()
    orbit_curves.clear()
    satellite_labels.clear()


def build_satellite_objects(date_value):
    clear_satellite_objects()

    for index, (name, satellite) in enumerate(satellites.items()):
        sat_color = color_for_satellite(name, index)
        info = get_satellite_information(satellite, date_value)

        orbit_curves[name] = curve(
            pos=make_orbit_points(satellite, date_value),
            color=sat_color,
            radius=0.012,
        )

        markers[name] = sphere(
            pos=info["position"],
            radius=0.105,
            color=sat_color,
            emissive=True,
            make_trail=True,
            retain=80,
            trail_color=sat_color,
            trail_radius=0.012,
        )

        satellite_labels[name] = label(
            pos=info["position"] + vector(0.15, 0.2, 0),
            text=name,
            color=sat_color,
            box=False,
            opacity=0,
            height=11,
        )


def update_dashboard(date_value):
    global current_datetime
    current_datetime = date_value

    visible_names = (
        [selected_name]
        if selected_name in satellites
        else list(satellites.keys())
    )

    lines = [
        "SOLARVISION 3D | SATELLITE TELEMETRY",
        f"UTC: {date_value.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    for name in visible_names:
        info = get_satellite_information(satellites[name], date_value)
        lines.extend([
            name,
            f"  LAT {info['latitude']:+.3f} deg   LON {info['longitude']:+.3f} deg",
            f"  ALT {info['altitude']:.1f} km   TLE AGE {info['epoch_age_days']:.2f} days",
        ])

        if abs(info["epoch_age_days"]) > 14:
            lines.append("  WARNING: TLE is older than 14 days; accuracy may be reduced.")
        lines.append("")

        markers[name].pos = info["position"]
        satellite_labels[name].pos = info["position"] + vector(0.15, 0.2, 0)

    for name in satellites:
        highlighted = selected_name is None or name == selected_name
        orbit_curves[name].visible = highlighted
        markers[name].visible = highlighted
        satellite_labels[name].visible = highlighted

    dashboard_label.text = (
        "SOLARVISION 3D | LIVE SATELLITE DASHBOARD\n"
        f"UTC: {date_value.strftime('%Y-%m-%d %H:%M:%S')}   "
        f"TRACKING: {len(satellites)} SATELLITES"
    )
    info_label.text = "\n".join(lines)


def select_satellite(name):
    global selected_name
    selected_name = name
    update_dashboard(datetime.now(timezone.utc))


def show_all_satellites(_button=None):
    global selected_name
    selected_name = None
    update_dashboard(datetime.now(timezone.utc))


def refresh_tle(_button=None):
    global satellites, selected_name
    try:
        dashboard_label.text = "Downloading latest TLE data..."
        download_tle_data()
        satellites = load_satellites()
        selected_name = None
        now = datetime.now(timezone.utc)
        build_satellite_objects(now)
        update_dashboard(now)
        print("Satellite TLE data refreshed.")
    except (RuntimeError, requests.RequestException) as exc:
        dashboard_label.text = f"TLE refresh failed: {exc}"
        print(f"TLE refresh failed: {exc}")


def reset_view(_button=None):
    scene.center = vector(0, 0, 0)
    scene.range = 8.5


def build_controls():
    scene.append_to_caption("<b>TRACK SATELLITE:</b>  ")

    for name in satellites:
        button(
            text=name,
            bind=lambda _btn, satellite_name=name: select_satellite(satellite_name),
        )
        scene.append_to_caption("  ")

    button(text="Show all", bind=show_all_satellites)
    scene.append_to_caption("  ")
    button(text="Refresh TLE", bind=refresh_tle)
    scene.append_to_caption("  ")
    button(text="Reset view", bind=reset_view)

    scene.append_to_caption(
        "\n\n<b>LEGEND:</b> ISS = orange/red | Hubble = cyan | Tiangong = gold\n"
        "Orbital paths are sampled from the current TLE. Distances are compressed "
        "for visibility.\n"
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    global satellites, selected_name

    parser = argparse.ArgumentParser(
        description="SolarVision 3D interactive satellite dashboard"
    )
    parser.add_argument(
        "--satellite",
        type=str,
        default=None,
        help="Initially highlight ISS, HUBBLE or TIANGONG",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="UTC date, e.g. 2026-12-08T12:00:00",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download fresh TLE data before opening dashboard",
    )
    args = parser.parse_args()

    try:
        satellites = load_satellites(force_refresh=args.refresh)
        start_time = parse_datetime(args.date)

        if args.satellite:
            search = args.satellite.upper()
            matches = [name for name in satellites if search in name]
            if not matches:
                raise ValueError(
                    f"Satellite '{args.satellite}' not found. "
                    f"Available: {', '.join(satellites.keys())}"
                )
            selected_name = matches[0]

        build_satellite_objects(start_time)
        build_controls()
        update_dashboard(start_time)

        print("\nSolarVision 3D dashboard started.")
        print("The interactive VPython scene should open in your browser.")

        while True:
            rate(30)

            # Let the cloud texture drift gently. The Earth map itself stays
            # fixed so the plotted latitude/longitude positions remain aligned.
            cloud_layer.rotate(angle=0.00012, axis=vector(0, 1, 0))

            # With --date, keep the selected historical instant on screen.
            # Without --date, refresh positions automatically every few seconds.
            if args.date is None:
                now = datetime.now(timezone.utc)
                if (now - current_datetime).total_seconds() >= UPDATE_SECONDS:
                    update_dashboard(now)

    except (RuntimeError, ValueError, requests.RequestException) as exc:
        print(f"\nERROR: {exc}")


if __name__ == "__main__":
    main()