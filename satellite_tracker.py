"""
satellite_tracker.py
SolarVision 3D - Artificial Satellite Tracking

Features:
1. Track ISS, Hubble and Tiangong.
2. Display latitude, longitude and altitude.
3. Display satellite orbital information.
4. Visualize satellites in 3D around Earth.
5. Download current TLE data from CelesTrak.
6. Save TLE data in data/satellite_tle.txt.

Install:
    python -m pip install skyfield numpy matplotlib requests

Examples:
    python satellite_tracker.py
    python satellite_tracker.py --plot
    python satellite_tracker.py --satellite ISS
    python satellite_tracker.py --date 2026-12-08T12:00:00
"""

import argparse
import os
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt
import requests

from skyfield.api import load, EarthSatellite


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TLE_FILE = os.path.join(DATA_DIR, "satellite_tle.txt")

os.makedirs(DATA_DIR, exist_ok=True)

ts = load.timescale()

SATELLITES = {
    "ISS": {
        "name": "ISS (ZARYA)",
        "url": "https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE"
    },
    "HUBBLE": {
        "name": "HST",
        "url": "https://celestrak.org/NORAD/elements/gp.php?CATNR=20580&FORMAT=TLE"
    },
    "TIANGONG": {
        "name": "CSS (TIANHE)",
        "url": "https://celestrak.org/NORAD/elements/gp.php?CATNR=48274&FORMAT=TLE"
    }
}


# --------------------------------------------------
# DOWNLOAD TLE DATA
# --------------------------------------------------

def download_tle_data():

    print("Downloading satellite TLE data...")

    all_lines = []

    for satellite_id, details in SATELLITES.items():

        try:
            response = requests.get(
                details["url"],
                timeout=20
            )

            response.raise_for_status()

            lines = [
                line.strip()
                for line in response.text.splitlines()
                if line.strip()
            ]

            if len(lines) >= 3:
                all_lines.extend(lines[:3])
                print(f"Downloaded: {details['name']}")
            else:
                print(f"Invalid TLE data: {satellite_id}")

        except requests.RequestException as error:
            print(
                f"Could not download {satellite_id}: {error}"
            )

    if not all_lines:
        raise RuntimeError(
            "Unable to download TLE data. "
            "Check your internet connection."
        )

    with open(TLE_FILE, "w", encoding="utf-8") as file:
        file.write("\n".join(all_lines) + "\n")

    print(f"TLE data saved to: {TLE_FILE}")


# --------------------------------------------------
# LOAD SATELLITES
# --------------------------------------------------

def load_satellites():

    if not os.path.exists(TLE_FILE):
        download_tle_data()

    satellites = {}

    with open(TLE_FILE, "r", encoding="utf-8") as file:
        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    for index in range(0, len(lines) - 2, 3):

        name = lines[index]
        line1 = lines[index + 1]
        line2 = lines[index + 2]

        try:
            satellite = EarthSatellite(
                line1,
                line2,
                name,
                ts
            )

            satellites[name.upper()] = satellite

        except ValueError as error:
            print(f"Invalid satellite data for {name}: {error}")

    if not satellites:
        raise RuntimeError(
            "No valid satellites found in TLE file."
        )

    return satellites


# --------------------------------------------------
# FIND SATELLITE
# --------------------------------------------------

def find_satellite(satellites, search_name):

    search_name = search_name.upper()

    for name, satellite in satellites.items():

        if search_name in name:
            return satellite

    raise ValueError(
        f"Satellite '{search_name}' was not found."
    )


# --------------------------------------------------
# DATE HANDLING
# --------------------------------------------------

def get_time(date_string=None):

    if date_string:

        try:
            date = datetime.fromisoformat(
                date_string.replace("Z", "+00:00")
            )

            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)

            date = date.astimezone(timezone.utc)

        except ValueError:
            raise ValueError(
                "Use date format YYYY-MM-DDTHH:MM:SS"
            )

    else:
        date = datetime.now(timezone.utc)

    return ts.from_datetime(date)


# --------------------------------------------------
# SATELLITE POSITION
# --------------------------------------------------

def get_satellite_information(satellite, t):

    geocentric = satellite.at(t)

    subpoint = geocentric.subpoint()

    latitude = subpoint.latitude.degrees
    longitude = subpoint.longitude.degrees
    altitude = subpoint.elevation.km

    position = geocentric.position.km

    # TLE epoch age
    epoch_age_days = (
        t.utc_datetime() - satellite.epoch.utc_datetime()
    ).total_seconds() / 86400

    return {
        "name": satellite.name,
        "latitude": latitude,
        "longitude": longitude,
        "altitude": altitude,
        "position": position,
        "epoch_age_days": epoch_age_days
    }


# --------------------------------------------------
# DISPLAY INFORMATION
# --------------------------------------------------

def display_satellite_information(
    satellites,
    date_string=None,
    selected=None
):

    t = get_time(date_string)

    print("\n========================================")
    print("          SOLARVISION 3D")
    print("        SATELLITE TRACKER")
    print("========================================")

    print(f"Date (UTC): {t.utc_iso()}")

    for name, satellite in satellites.items():

        if selected and selected.upper() not in name:
            continue

        info = get_satellite_information(satellite, t)

        print("\n----------------------------------------")
        print(f"Satellite: {info['name']}")

        print(
            f"Latitude:  {info['latitude']:.4f} degrees"
        )

        print(
            f"Longitude: {info['longitude']:.4f} degrees"
        )

        print(
            f"Altitude:  {info['altitude']:.2f} km"
        )

        print(
            f"TLE epoch age: {info['epoch_age_days']:.2f} days"
        )

        if abs(info["epoch_age_days"]) > 14:
            print(
                "WARNING: TLE is more than 14 days from its epoch. "
                "Position accuracy may be poor."
            )

    print("\n========================================\n")


# --------------------------------------------------
# 3D EARTH VISUALIZATION
# --------------------------------------------------

def plot_satellites(satellites, date_string=None):

    t = get_time(date_string)

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")

    # Earth sphere
    radius = 6371

    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)

    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))

    ax.plot_surface(
        x, y, z,
        color="royalblue",
        alpha=0.35,
        linewidth=0
    )

    # Satellite positions
    for name, satellite in satellites.items():

        info = get_satellite_information(satellite, t)

        px, py, pz = info["position"]

        ax.scatter(
            px, py, pz,
            s=70,
            label=name
        )

        ax.text(
            px, py, pz,
            name,
            fontsize=8
        )

    ax.set_title(
        "SolarVision 3D - Satellite Positions Around Earth"
    )

    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_zlabel("Z (km)")

    ax.set_box_aspect((1, 1, 1))
    ax.legend()

    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="SolarVision 3D Satellite Tracker"
    )

    parser.add_argument(
        "--satellite",
        type=str,
        default=None,
        help="Satellite name: ISS, HUBBLE or TIANGONG"
    )

    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="UTC date, e.g. 2026-12-08T12:00:00"
    )

    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display 3D satellite visualization"
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download fresh TLE data"
    )

    args = parser.parse_args()

    try:

        if args.refresh:
            download_tle_data()

        satellites = load_satellites()

        display_satellite_information(
            satellites,
            args.date,
            args.satellite
        )

        if args.plot:
            plot_satellites(
                satellites,
                args.date
            )

    except (RuntimeError, ValueError, requests.RequestException) as error:
        print(f"\nERROR: {error}")


if __name__ == "__main__":
    main()