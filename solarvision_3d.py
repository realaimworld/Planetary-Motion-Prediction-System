"""
SolarVision 3D - 3D Eclipse Prediction Visualizer
Works with the user's existing eclipse_predictor.py.

Install:
    python -m pip install skyfield numpy matplotlib vpython

Keep this file in the SAME folder as eclipse_predictor.py.
Run:
    python solarvision_3d.py
    python solarvision_3d.py --type solar
    python solarvision_3d.py --type lunar
    python solarvision_3d.py --start 2027-01-01 --end 2030-12-31

This is a 3D educational visualization. Distances and body sizes are
compressed for visibility; it is not a precision ephemeris renderer.
"""

import argparse
import math
from datetime import datetime, timedelta, timezone

import eclipse_predictor as predictor
from vpython import (
    canvas, sphere, vector, color, rate, curve, label, distant_light,
    local_light, box, cylinder, button, menu, cone
)


# ---------------------------- Visual theme ----------------------------

BG = vector(0.012, 0.018, 0.045)
GOLD = vector(1.0, 0.72, 0.18)
EARTH_BLUE = vector(0.12, 0.42, 0.95)
MOON_GREY = vector(0.72, 0.75, 0.82)
MUTED = vector(0.55, 0.66, 0.82)

scene = canvas(
    title="<b>SOLARVISION 3D</b>  |  Eclipse Prediction & Visualization",
    width=1200,
    height=760,
    background=BG,
    center=vector(0, 0, 0),
    range=15,
    fov=0.75
)
scene.caption = (
    "\nDrag to rotate | Scroll to zoom | Shift-drag to pan\n"
    "Prediction data is calculated by your eclipse_predictor.py file.\n\n"
)

distant_light(direction=vector(-1, -0.4, -0.2), color=vector(0.8, 0.8, 0.8))


# ---------------------------- Scene objects ---------------------------

sun = sphere(
    pos=vector(-11, 0, 0), radius=2.0,
    color=GOLD, emissive=True, shininess=0.9
)
sun_glow = sphere(
    pos=sun.pos, radius=2.35,
    color=GOLD, opacity=0.10, emissive=True
)
local_light(pos=sun.pos, color=GOLD)

earth = sphere(
    pos=vector(0, 0, 0), radius=0.82,
    color=EARTH_BLUE, shininess=0.8
)
earth_clouds = sphere(
    pos=earth.pos, radius=0.845,
    color=vector(0.8, 0.9, 1.0), opacity=0.12
)
moon = sphere(
    pos=vector(-2.7, 0, 0), radius=0.23,
    color=MOON_GREY, shininess=0.35
)

# Stylized continents
land1 = sphere(pos=vector(-0.25, 0.34, 0.60), radius=0.20,
               color=vector(0.18, 0.55, 0.27))
land2 = sphere(pos=vector(0.35, -0.25, 0.63), radius=0.16,
               color=vector(0.18, 0.55, 0.27))
land3 = sphere(pos=vector(-0.48, -0.12, 0.52), radius=0.12,
               color=vector(0.18, 0.55, 0.27))

# Moon's orbit ring
orbit_points = []
for i in range(121):
    a = 2 * math.pi * i / 120
    orbit_points.append(vector(2.7 * math.cos(a), 0.65 * math.sin(a), 0))
orbit = curve(pos=orbit_points, color=vector(0.28, 0.38, 0.58), radius=0.012)

# Direction / labels
label(pos=sun.pos + vector(0, 2.7, 0), text="SUN",
      color=GOLD, box=False, opacity=0, height=18)
label(pos=earth.pos + vector(0, 1.35, 0), text="EARTH",
      color=vector(0.35, 0.68, 1), box=False, opacity=0, height=16)
label(pos=vector(0, -1.65, 0), text="MOON ORBIT (illustrative)",
      color=MUTED, box=False, opacity=0, height=12)

# A thin reference line from Sun through Earth
axis_line = curve(
    pos=[vector(-8.5, 0, 0), vector(5.5, 0, 0)],
    color=vector(0.28, 0.30, 0.42), radius=0.008
)

# Shadow visualization: transparent cones are schematic.
shadow = cone(
    pos=earth.pos + vector(0.78, 0, 0),
    axis=vector(5.5, 0, 0),
    radius=0.52,
    color=vector(0.18, 0.12, 0.28),
    opacity=0.22
)

# Text overlay
status_label = label(
    pos=vector(0, 5.2, 0), text="Loading eclipse predictions...",
    height=18, color=color.white, box=True,
    background=vector(0.04, 0.07, 0.14), opacity=0.78
)
date_label = label(
    pos=vector(0, 4.25, 0), text="",
    height=14, color=vector(0.75, 0.84, 1),
    box=False, opacity=0
)
detail_label = label(
    pos=vector(0, -4.7, 0), text="",
    height=13, color=vector(0.76, 0.82, 0.92),
    box=False, opacity=0
)


# ---------------------------- Prediction data -------------------------

def parse_event_date(value):
    # Predictor emits: YYYY-MM-DD HH:MM UTC
    return datetime.strptime(value, "%Y-%m-%d %H:%M UTC").replace(
        tzinfo=timezone.utc
    )


def get_predictions(start_date, end_date, event_type):
    solar, lunar = [], []
    if event_type in ("solar", "all"):
        solar = predictor.predict_solar_eclipses(start_date, end_date)
    if event_type in ("lunar", "all"):
        lunar = predictor.predict_lunar_eclipses(start_date, end_date)

    events = []
    for item in solar:
        events.append({**item, "kind": "solar"})
    for item in lunar:
        events.append({**item, "kind": "lunar"})
    events.sort(key=lambda item: parse_event_date(item["date"]))
    return events


def eclipse_category(item):
    return item["type"].replace("Possible ", "")


def moon_position_for_event(kind, angle):
    # Earth-centred, deliberately compressed 3D orbit.
    # New Moon (solar): Moon is on Sun-facing side, x negative.
    # Full Moon (lunar): Moon is opposite the Sun, x positive.
    if kind == "solar":
        base = math.pi
    else:
        base = 0.0

    a = base + angle
    return vector(
        2.7 * math.cos(a),
        0.65 * math.sin(a),
        0.55 * math.sin(a * 1.13)
    )


def set_moon_lighting(item, angle):
    # Visual cue only: reddish Moon during the lunar umbra passage.
    if item["kind"] == "lunar" and abs(angle) < 0.48:
        moon.color = vector(0.62, 0.16, 0.12)
    else:
        moon.color = MOON_GREY


def update_shadow(item):
    if item["kind"] == "solar":
        # Moon shadow is shown between Moon and Earth.
        shadow.visible = False
        solar_shadow.visible = True
        solar_shadow.pos = moon.pos
        direction = earth.pos - moon.pos
        if direction.mag > 0:
            solar_shadow.axis = direction.norm() * 1.25
        solar_shadow.radius = 0.13
    else:
        solar_shadow.visible = False
        shadow.visible = True


solar_shadow = cone(
    pos=moon.pos, axis=vector(1, 0, 0),
    radius=0.13, color=vector(0.05, 0.05, 0.10), opacity=0.55
)


# ---------------------------- User interface --------------------------

events = []
selected = 0
playing = True
animation_speed = 1.0
frame_angle = -0.95
current_event = None


def choose_event(index):
    global selected, current_event, frame_angle
    if not events:
        return
    selected = max(0, min(index, len(events) - 1))
    current_event = events[selected]
    frame_angle = -0.95
    scene.center = vector(-3.8, 0, 0)
    scene.range = 15
    kind_name = "SOLAR ECLIPSE" if current_event["kind"] == "solar" else "LUNAR ECLIPSE"
    status_label.text = f"{kind_name}  |  {eclipse_category(current_event)}"
    date_label.text = f"Predicted maximum alignment: {current_event['date']}"
    detail_label.text = (
        f"Angular separation: {current_event['separation']:.5f}°   |   "
        f"Sun angular radius: {current_event['sun_radius']:.5f}°   |   "
        f"Moon angular radius: {current_event['moon_radius']:.5f}°"
    )


def next_event(_=None):
    if events:
        choose_event((selected + 1) % len(events))


def previous_event(_=None):
    if events:
        choose_event((selected - 1) % len(events))


def toggle_play(_=None):
    global playing
    playing = not playing
    play_button.text = "Pause animation" if playing else "Play animation"


def slower(_=None):
    global animation_speed
    animation_speed = max(0.2, animation_speed / 1.5)
    speed_button.text = f"Animation speed: {animation_speed:.1f}x"


def faster(_=None):
    global animation_speed
    animation_speed = min(5.0, animation_speed * 1.5)
    speed_button.text = f"Animation speed: {animation_speed:.1f}x"


scene.append_to_caption("\n<b>Prediction controls</b>\n")
play_button = button(text="Pause animation", bind=toggle_play)
scene.append_to_caption("   ")
button(text="Previous event", bind=previous_event)
scene.append_to_caption("   ")
button(text="Next event", bind=next_event)
scene.append_to_caption("   ")
speed_button = button(
    text="Animation speed: 1.0x",
    bind=reset_speed
)
scene.append_to_caption("\n<b>Prediction controls</b>")
# Bind speed controls as separate compact buttons
scene.append_to_caption("   ")
button(text="Slower", bind=slower)
scene.append_to_caption("   ")
button(text="Faster", bind=faster)
scene.append_to_caption("\n\n<b>Predicted events</b>\n")
event_menu = menu(choices=["Loading..."], bind=lambda m: choose_event(m.index))
scene.append_to_caption("\n\n")


def refresh_event_menu():
    if not events:
        event_menu.choices = ["No candidates found"]
        return
    choices = [
        f"{e['date']} | {e['kind'].upper()} | {eclipse_category(e)}"
        for e in events
    ]
    event_menu.choices = choices
    event_menu.index = 0


# ---------------------------- Animation loop --------------------------

def run_visualization():
    global frame_angle

    if not events:
        status_label.text = "NO ECLIPSE CANDIDATES FOUND"
        date_label.text = "Try a wider date range or another event type."
        detail_label.text = "Predictions are supplied by eclipse_predictor.py."
        while True:
            rate(30)
        return

    choose_event(0)
    refresh_event_menu()

    while True:
        rate(60)
        if not playing or current_event is None:
            continue

        frame_angle += 0.009 * animation_speed
        if frame_angle > 0.95:
            frame_angle = -0.95

        moon.pos = moon_position_for_event(
            current_event["kind"], frame_angle
        )
        set_moon_lighting(current_event, frame_angle)
        update_shadow(current_event)

        # Slowly rotate Earth and its cloud layer for a polished 3D effect.
        earth.rotate(angle=0.0018, axis=vector(0, 1, 0))
        earth_clouds.rotate(angle=0.0022, axis=vector(0, 1, 0))
        land1.rotate(angle=0.0018, axis=vector(0, 1, 0))
        land2.rotate(angle=0.0018, axis=vector(0, 1, 0))
        land3.rotate(angle=0.0018, axis=vector(0, 1, 0))


def main():
    parser = argparse.ArgumentParser(
        description="SolarVision 3D eclipse visualization"
    )
    parser.add_argument("--start", default="2027-01-01")
    parser.add_argument("--end", default="2030-12-31")
    parser.add_argument("--type", choices=["solar", "lunar", "all"], default="all")
    args = parser.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d")
    end = datetime.strptime(args.end, "%Y-%m-%d")
    if start > end:
        raise SystemExit("ERROR: --start must be earlier than --end.")

    print("\nSOLARVISION 3D")
    print("Calculating eclipse candidates using eclipse_predictor.py...")
    global events
    events = get_predictions(args.start, args.end, args.type)

    print(f"\nFound {len(events)} candidate(s).")
    for i, event in enumerate(events, 1):
        print(f"{i}. {event['date']} | {event['kind'].upper()} | {event['type']}")

    run_visualization()


if __name__ == "__main__":
    main()