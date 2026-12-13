#!/usr/bin/env python3
"""
Planetary Motion Prediction System
==================================
Predicts past and future positions of the 8 planets.

Methods
-------
1. Keplerian ephemeris (JPL "Approximate Positions of the Planets", Standish)
   - Orbital elements + secular rates, Kepler's equation solved by Newton's method
   - Heliocentric + geocentric positions, RA/Dec, light-time correction
   - Valid 1800-2050 AD (arcminute-level accuracy); degrades gracefully outside
2. N-body numerical integrator (Sun + 8 planets, Newtonian gravity, symplectic
   leapfrog). Independent physics model for cross-checking / long spans.
3. Optional verification against JPL DE421 via `skyfield` (pip install skyfield).

Requirements: Python 3.8+, numpy.  Optional: matplotlib (plots), skyfield (verify)

Usage examples
--------------
  python planetary_motion.py pos    --date 2030-06-15 --planet mars
  python planetary_motion.py pos    --date 1969-07-20T20:17 --planet all
  python planetary_motion.py track  --start 2025-01-01 --end 2026-01-01 --step 10 --planet mars --csv mars.csv
  python planetary_motion.py events --start 2025-01-01 --end 2035-01-01 --planet mars
  python planetary_motion.py nbody  --date 2000-01-01 --years 50
  python planetary_motion.py plot   --date 2030-01-01 --out orbits.png
  python planetary_motion.py verify --date 2030-06-15 --planet jupiter

Dates are treated as TDB/TT (difference from UTC is ~1 minute: negligible here).
Coordinates are J2000 (ICRS-aligned), no precession/nutation to date.
"""
import argparse
import csv
import math
import re
import sys

import numpy as np

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
J2000 = 2451545.0
AU_KM = 149597870.7
C_AU_DAY = 173.1446326846693          # speed of light, AU/day
OBLIQUITY = math.radians(23.43928)    # mean obliquity at J2000
GM_SUN = 2.959122082855911e-4         # AU^3 / day^2 (Gaussian k^2)

PLANETS = ["mercury", "venus", "earth", "mars",
           "jupiter", "saturn", "uranus", "neptune"]

# a0, da, e0, de, I0, dI, L0, dL, varpi0, dvarpi, Omega0, dOmega
# (AU, deg; rates per Julian century)  Source: JPL/SSD Table 1 (1800-2050 AD)
ELEMENTS = {
    "mercury": (0.38709927, 0.00000037, 0.20563593, 0.00001906, 7.00497902, -0.00594749,
                252.25032350, 149472.67411175, 77.45779628, 0.16047689, 48.33076593, -0.12534081),
    "venus":   (0.72333566, 0.00000390, 0.00677672, -0.00004107, 3.39467605, -0.00078890,
                181.97909950, 58517.81538729, 131.60246718, 0.00268329, 76.67984255, -0.27769418),
    "earth":   (1.00000261, 0.00000562, 0.01671123, -0.00004392, -0.00001531, -0.01294668,
                100.46457166, 35999.37244981, 102.93768193, 0.32327364, 0.0, 0.0),  # Earth-Moon barycenter
    "mars":    (1.52371034, 0.00001847, 0.09339410, 0.00007882, 1.84969142, -0.00813131,
                -4.55343205, 19140.30268499, -23.94362959, 0.44441088, 49.55953891, -0.29257343),
    "jupiter": (5.20288700, -0.00011607, 0.04838624, -0.00013253, 1.30439695, -0.00183714,
                34.39644051, 3034.74612775, 14.72847983, 0.21252668, 100.47390909, 0.20469106),
    "saturn":  (9.53667594, -0.00125060, 0.05386179, -0.00050991, 2.48599187, 0.00193609,
                49.95424423, 1222.49362201, 92.59887831, -0.41897216, 113.66242448, -0.28867794),
    "uranus":  (19.18916464, -0.00196176, 0.04725744, -0.00004397, 0.77263783, -0.00242939,
                313.23810451, 428.48202785, 170.95427630, 0.40805281, 74.01692503, 0.04240589),
    "neptune": (30.06992276, 0.00026291, 0.00859048, 0.00005105, 1.77004347, 0.00035372,
                -55.12002969, 218.45945325, 44.96476227, -0.32241464, 131.78422574, -0.00508664),
}

# Sun mass / planet mass (Earth entry = Earth+Moon)
MASS_RATIO = {
    "mercury": 6023600.0, "venus": 408523.71, "earth": 328900.56, "mars": 3098708.0,
    "jupiter": 1047.3486, "saturn": 3497.898, "uranus": 22902.98, "neptune": 19412.24,
}


# ----------------------------------------------------------------------------
# Calendar <-> Julian Date (Meeus; Julian calendar before 1582-10-15)
# ----------------------------------------------------------------------------
def jd_from_date(y, m, d, hour=0, minute=0):
    day = d + (hour + minute / 60.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    gregorian = (y, m, d) >= (1582, 10, 15) or y > 1582
    A = math.floor(y / 100)
    B = 2 - A + math.floor(A / 4) if gregorian else 0
    return (math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1))
            + day + B - 1524.5)


def date_from_jd(jd):
    jd += 0.5
    Z = math.floor(jd)
    F = jd - Z
    if Z < 2299161:
        A = Z
    else:
        alpha = math.floor((Z - 1867216.25) / 36524.25)
        A = Z + 1 + alpha - math.floor(alpha / 4)
    B = A + 1524
    C = math.floor((B - 122.1) / 365.25)
    D = math.floor(365.25 * C)
    E = math.floor((B - D) / 30.6001)
    day = B - D - math.floor(30.6001 * E) + F
    month = E - 1 if E < 14 else E - 13
    year = C - 4716 if month > 2 else C - 4715
    d = int(day)
    mins = round((day - d) * 1440)
    h, mi = divmod(mins, 60)
    if h == 24:
        h, mi = 23, 59
    return year, month, d, h, mi


def fmt_date(jd):
    y, m, d, h, mi = date_from_jd(jd)
    return f"{y:04d}-{m:02d}-{d:02d} {h:02d}:{mi:02d}"


def parse_date(s):
    """'YYYY-MM-DD[THH:MM]' (negative years allowed) or 'JD:2451545.0'."""
    if s.upper().startswith("JD:"):
        return float(s[3:])
    mt = re.match(r"^(-?\d+)-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2}):(\d{2}))?$", s.strip())
    if not mt:
        raise ValueError(f"Bad date '{s}'. Use YYYY-MM-DD, YYYY-MM-DDTHH:MM or JD:<number>")
    y, m, d = int(mt[1]), int(mt[2]), int(mt[3])
    h, mi = int(mt[4] or 0), int(mt[5] or 0)
    return jd_from_date(y, m, d, h, mi)


# ----------------------------------------------------------------------------
# Keplerian ephemeris
# ----------------------------------------------------------------------------
def solve_kepler(M, e, tol=1e-13):
    """Solve E - e*sin(E) = M (radians) with Newton-Raphson."""
    M = (M + math.pi) % (2 * math.pi) - math.pi
    E = M + e * math.sin(M) if e < 0.8 else math.pi
    for _ in range(50):
        dE = (E - e * math.sin(E) - M) / (1 - e * math.cos(E))
        E -= dE
        if abs(dE) < tol:
            break
    return E


def orbital_elements(name, jd):
    p = ELEMENTS[name]
    T = (jd - J2000) / 36525.0
    a = p[0] + p[1] * T
    e = p[2] + p[3] * T
    I = p[4] + p[5] * T
    L = p[6] + p[7] * T
    varpi = p[8] + p[9] * T
    Om = p[10] + p[11] * T
    return a, e, I, L, varpi, Om


def helio_pos(name, jd):
    """Heliocentric ecliptic (J2000) position in AU. 'earth' = Earth-Moon barycenter."""
    a, e, I, L, varpi, Om = orbital_elements(name, jd)
    w = math.radians(varpi - Om)           # argument of perihelion
    M = math.radians(L - varpi)            # mean anomaly
    I, Om = math.radians(I), math.radians(Om)
    E = solve_kepler(M, e)
    xp = a * (math.cos(E) - e)
    yp = a * math.sqrt(1 - e * e) * math.sin(E)
    cw, sw, cO, sO, cI, sI = (math.cos(w), math.sin(w), math.cos(Om),
                              math.sin(Om), math.cos(I), math.sin(I))
    x = (cw * cO - sw * sO * cI) * xp + (-sw * cO - cw * sO * cI) * yp
    y = (cw * sO + sw * cO * cI) * xp + (-sw * sO + cw * cO * cI) * yp
    z = (sw * sI) * xp + (cw * sI) * yp
    return np.array([x, y, z])


def helio_velocity_2body(name, jd, gm):
    """Two-body velocity (AU/day) for the element set, consistent with gravity gm."""
    a, e, I, L, varpi, Om = orbital_elements(name, jd)
    w = math.radians(varpi - Om)
    M = math.radians(L - varpi)
    I, Om = math.radians(I), math.radians(Om)
    E = solve_kepler(M, e)
    n = math.sqrt(gm / a ** 3)
    den = 1 - e * math.cos(E)
    vxp = -a * n * math.sin(E) / den
    vyp = a * n * math.sqrt(1 - e * e) * math.cos(E) / den
    cw, sw, cO, sO, cI, sI = (math.cos(w), math.sin(w), math.cos(Om),
                              math.sin(Om), math.cos(I), math.sin(I))
    return np.array([(cw * cO - sw * sO * cI) * vxp + (-sw * cO - cw * sO * cI) * vyp,
                     (cw * sO + sw * cO * cI) * vxp + (-sw * sO + cw * cO * cI) * vyp,
                     (sw * sI) * vxp + (cw * sI) * vyp])


def ecl_to_eq(v):
    c, s = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
    return np.array([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]])


def geocentric_ecl(name, jd, light_time=True):
    """Geocentric ecliptic vector (AU). Iterates light-time correction."""
    earth = helio_pos("earth", jd)
    if name == "sun":
        return -earth
    v = helio_pos(name, jd) - earth
    if light_time:
        for _ in range(3):
            v = helio_pos(name, jd - np.linalg.norm(v) / C_AU_DAY) - earth
    return v


def to_angles(v):
    r = float(np.linalg.norm(v))
    lon = math.degrees(math.atan2(v[1], v[0])) % 360
    lat = math.degrees(math.asin(v[2] / r))
    return lon, lat, r


def hms(deg_val):
    h = deg_val / 15.0
    hh = int(h)
    mm = int((h - hh) * 60)
    ss = ((h - hh) * 60 - mm) * 60
    return f"{hh:02d}h {mm:02d}m {ss:04.1f}s"


def dms(deg_val):
    sign = "-" if deg_val < 0 else "+"
    d = abs(deg_val)
    dd = int(d)
    mm = int((d - dd) * 60)
    ss = ((d - dd) * 60 - mm) * 60
    return f"{sign}{dd:02d}\u00b0 {mm:02d}' {ss:04.1f}\""


def observe(name, jd):
    """Full set of derived quantities for one planet at one instant."""
    h = helio_pos(name, jd)
    hlon, hlat, hr = to_angles(h)
    g = geocentric_ecl(name, jd)
    glon, glat, gd = to_angles(g)
    eq = ecl_to_eq(g)
    ra = math.degrees(math.atan2(eq[1], eq[0])) % 360
    dec = math.degrees(math.asin(eq[2] / gd))
    sun = geocentric_ecl("sun", jd)
    cosel = float(np.dot(g, sun) / (gd * np.linalg.norm(sun)))
    elong = math.degrees(math.acos(max(-1.0, min(1.0, cosel))))
    return dict(name=name, jd=jd, helio=h, helio_r=hr, helio_lon=hlon, helio_lat=hlat,
                geo=g, dist=gd, ecl_lon=glon, ecl_lat=glat, ra=ra, dec=dec, elong=elong)


# ----------------------------------------------------------------------------
# Events: conjunctions / oppositions
# ----------------------------------------------------------------------------
def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


def sun_relative_lon(name, jd):
    p = to_angles(geocentric_ecl(name, jd))[0]
    s = to_angles(geocentric_ecl("sun", jd))[0]
    return wrap180(p - s)


def find_events(name, jd0, jd1, step=2.0):
    events = []
    outer = ELEMENTS[name][0] > 1.0
    jd = jd0
    f_prev = sun_relative_lon(name, jd)
    g_prev = wrap180(f_prev - 180.0)
    while jd < jd1:
        jn = jd + step
        f = sun_relative_lon(name, jn)
        g = wrap180(f - 180.0)
        for label, a, b in (("conjunction", f_prev, f), ("opposition", g_prev, g)):
            if label == "opposition" and not outer:
                continue
            if a * b < 0 and abs(a - b) < 90:
                lo, hi = jd, jn
                fn = (lambda t: sun_relative_lon(name, t)) if label == "conjunction" \
                    else (lambda t: wrap180(sun_relative_lon(name, t) - 180.0))
                flo = fn(lo)
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    fm = fn(mid)
                    if flo * fm <= 0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                t = 0.5 * (lo + hi)
                extra = ""
                if label == "conjunction" and not outer:
                    extra = " (inferior)" if np.linalg.norm(geocentric_ecl(name, t)) < 1.0 \
                        else " (superior)"
                events.append((t, label + extra, observe(name, t)["dist"]))
        jd, f_prev, g_prev = jn, f, g
    return events


# ----------------------------------------------------------------------------
# N-body integrator (Sun + 8 planets, Newtonian, symplectic leapfrog)
# ----------------------------------------------------------------------------
def _gm_array():
    gm = [GM_SUN] + [GM_SUN / MASS_RATIO[p] for p in PLANETS]
    return np.array(gm)


def _accel(r, gm):
    d = r[None, :, :] - r[:, None, :]                 # d[i,j] = r_j - r_i
    dist2 = np.sum(d * d, axis=2)
    np.fill_diagonal(dist2, np.inf)
    inv3 = dist2 ** -1.5
    return np.einsum("ij,ijk,j->ik", inv3, d, gm)


def initial_state(jd):
    """Barycentric state vectors seeded from the Keplerian model."""
    gm = _gm_array()
    r = np.zeros((9, 3))
    v = np.zeros((9, 3))
    for i, p in enumerate(PLANETS, start=1):
        r[i] = helio_pos(p, jd)
        v[i] = helio_velocity_2body(p, jd, gm[0] + gm[i])             # AU/day
    M = gm.sum()
    # shift to barycentric frame: zero total momentum and centre of mass at origin
    v_cm = np.sum(gm[:, None] * v, axis=0) / M
    r_cm = np.sum(gm[:, None] * r, axis=0) / M
    return r - r_cm, v - v_cm, gm


def nbody_run(jd0, days, dt=0.5, sample=30.0, v_corr=None):
    """Integrate from jd0 over `days` (negative = backwards). Returns (jds, helio[N,8,3]).
    v_corr: optional (8,3) correction added to the initial planet velocities."""
    r, v, gm = initial_state(jd0)
    if v_corr is not None:
        v[1:] += v_corr
    dt = math.copysign(abs(dt), days)
    nsteps = int(abs(days) / abs(dt))
    every = max(1, int(round(sample / abs(dt))))
    jds, out = [jd0], [r[1:] - r[0]]
    a = _accel(r, gm)
    for n in range(1, nsteps + 1):
        v += 0.5 * dt * a
        r += dt * v
        a = _accel(r, gm)
        v += 0.5 * dt * a
        if n % every == 0:
            jds.append(jd0 + n * dt)
            out.append(r[1:] - r[0])
    return np.array(jds), np.array(out)


def calibrate_nbody(jd0, days, dt=1.0, sample=60.0, iters=4):
    """Differential correction: adjust the 24 initial velocity components so the N-body
    track matches the Keplerian ephemeris over [jd0, jd0+days] (Gauss-Newton)."""
    def residual(vc):
        jds, h = nbody_run(jd0, days, dt, sample, vc)
        ref = np.array([[helio_pos(p, t) for p in PLANETS] for t in jds])
        return (h - ref)                                   # (N, 8, 3)

    vc = np.zeros((8, 3))
    for _ in range(iters):
        res = residual(vc)
        J = []
        eps = 1e-7
        for i in range(8):
            for k in range(3):
                vp = vc.copy()
                vp[i, k] += eps
                J.append(((residual(vp) - res) / eps)[:, i, :].reshape(-1))   # only planet i matters
        # solve each planet separately (cross-coupling is weak)
        for i in range(8):
            Ji = np.array([J[3 * i + k] for k in range(3)]).T
            dv, *_ = np.linalg.lstsq(Ji, -res[:, i, :].reshape(-1), rcond=None)
            vc[i] += dv
    return vc


# ----------------------------------------------------------------------------
# Optional: verification against JPL DE421 through skyfield
# ----------------------------------------------------------------------------
def jpl_radec(name, jd):
    from skyfield.api import load  # pip install skyfield (downloads de421.bsp once)
    ts = load.timescale()
    eph = load("de421.bsp")
    key = {"mercury": "mercury barycenter", "venus": "venus barycenter",
           "mars": "mars barycenter", "jupiter": "jupiter barycenter",
           "saturn": "saturn barycenter", "uranus": "uranus barycenter",
           "neptune": "neptune barycenter"}[name]
    t = ts.tt_jd(jd)
    ra, dec, dist = eph["earth"].at(t).observe(eph[key]).radec()
    return ra._degrees, dec.degrees, dist.au


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def plot_orbits(jd, out=None, outer=False):
    import matplotlib
    if out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = PLANETS if outer else PLANETS[:4]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(0, 0, "yo", ms=12)
    for p in names:
        period = 36525.0 * 360.0 / ELEMENTS[p][7]
        ts = np.linspace(jd, jd + period, 400)
        pts = np.array([helio_pos(p, t) for t in ts])
        ax.plot(pts[:, 0], pts[:, 1], lw=0.8, alpha=0.6)
        cur = helio_pos(p, jd)
        ax.plot(cur[0], cur[1], "o")
        ax.annotate(p.title(), cur[:2], textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (AU, ecliptic J2000)")
    ax.set_ylabel("y (AU)")
    ax.set_title(f"Planet positions on {fmt_date(jd)}")
    ax.grid(alpha=0.3)
    if out:
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print("Saved", out)
    else:
        plt.show()


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def planet_list(arg):
    arg = arg.lower()
    if arg == "all":
        return [p for p in PLANETS if p != "earth"]
    if arg not in PLANETS or arg == "earth":
        raise SystemExit(f"Planet must be one of: {', '.join(p for p in PLANETS if p != 'earth')}, all")
    return [arg]


def cmd_pos(a):
    jd = parse_date(a.date)
    print()
    print(f"Date: {fmt_date(jd)}  (JD {jd:.5f})")
    for p in planet_list(a.planet):
        o = observe(p, jd)
        print()
        print(p.upper())
        print(f"  Heliocentric : x={o['helio'][0]:+.6f} y={o['helio'][1]:+.6f} z={o['helio'][2]:+.6f} AU"
              f"  r={o['helio_r']:.6f} AU")
        print(f"  Helio. ecl.  : lon={o['helio_lon']:.4f}\u00b0  lat={o['helio_lat']:+.4f}\u00b0")
        print(f"  Geocentric   : dist={o['dist']:.6f} AU ({o['dist'] * AU_KM:,.0f} km)")
        print(f"  Ecliptic     : lon={o['ecl_lon']:.4f}\u00b0  lat={o['ecl_lat']:+.4f}\u00b0")
        print(f"  RA / Dec     : {hms(o['ra'])}  /  {dms(o['dec'])}")
        print(f"  Elongation   : {o['elong']:.2f}\u00b0 from Sun")


def cmd_track(a):
    jd0, jd1 = parse_date(a.start), parse_date(a.end)
    names = planet_list(a.planet)
    rows = []
    n = int(abs(jd1 - jd0) / a.step) + 1
    sgn = 1 if jd1 >= jd0 else -1
    for k in range(n):
        jd = jd0 + sgn * k * a.step
        for p in names:
            o = observe(p, jd)
            rows.append([fmt_date(jd), f"{jd:.4f}", p, *[f"{x:.6f}" for x in o["helio"]],
                         f"{o['helio_r']:.6f}", f"{o['ra']:.5f}", f"{o['dec']:.5f}",
                         f"{o['dist']:.6f}", f"{o['ecl_lon']:.5f}", f"{o['ecl_lat']:.5f}"])
    header = ["date", "jd", "planet", "x_au", "y_au", "z_au", "r_au", "ra_deg", "dec_deg",
              "geo_dist_au", "ecl_lon_deg", "ecl_lat_deg"]
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f"Wrote {len(rows)} rows to {a.csv}")
    else:
        print(",".join(header))
        for r in rows:
            print(",".join(r))


def cmd_events(a):
    jd0, jd1 = parse_date(a.start), parse_date(a.end)
    for p in planet_list(a.planet):
        print()
        print(p.upper())
        for t, label, d in find_events(p, jd0, jd1):
            print(f"  {fmt_date(t)}  {label:<24} distance {d:.4f} AU")


def cmd_nbody(a):
    jd0 = parse_date(a.date)
    days = a.years * 365.25
    vc = None
    if a.calibrate:
        print("Calibrating initial velocities against the Keplerian model (takes a moment)...")
        vc = calibrate_nbody(jd0, days, dt=a.dt, sample=60.0)
    jds, helio = nbody_run(jd0, days, dt=a.dt, sample=a.sample, v_corr=vc)
    print(f"N-body vs Keplerian model, start {fmt_date(jd0)}, span {a.years} yr, dt={a.dt} d")
    print(f"{'planet':<9}{'max |dr| (AU)':>15}{'max |dr| (km)':>18}")
    for i, p in enumerate(PLANETS):
        err = max(np.linalg.norm(helio[k, i] - helio_pos(p, jds[k])) for k in range(len(jds)))
        print(f"{p:<9}{err:>15.6f}{err * AU_KM:>18,.0f}")
        # ----------------------------------------------------------------------------
# Remaining commands and command-line interface
# ----------------------------------------------------------------------------

def cmd_plot(a):
    jd = parse_date(a.date)
    plot_orbits(jd, out=a.out, outer=a.outer)


def cmd_verify(a):
    jd = parse_date(a.date)

    for p in planet_list(a.planet):
        try:
            jra, jdec, jdist = jpl_radec(p, jd)
        except ImportError as exc:
            raise SystemExit(
                "Skyfield is required. Install it using: pip install skyfield"
            ) from exc

        o = observe(p, jd)

        ra_error = wrap180(o["ra"] - jra)
        dec_error = o["dec"] - jdec
        dist_error = o["dist"] - jdist

        print()
        print(p.upper())
        print(f"  Model RA:       {o['ra']:.6f} deg")
        print(f"  JPL RA:         {jra:.6f} deg")
        print(f"  RA difference:  {ra_error:.6f} deg")
        print(f"  Model Dec:      {o['dec']:.6f} deg")
        print(f"  JPL Dec:        {jdec:.6f} deg")
        print(f"  Dec difference: {dec_error:.6f} deg")
        print(f"  Distance error: {dist_error:.8f} AU")


def positive_float(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Enter a valid number.")

    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be greater than zero.")

    return number


def build_parser():
    parser = argparse.ArgumentParser(
        description="Planetary Motion Prediction System"
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True
    )

    # POS command
    p = sub.add_parser("pos", help="Show planetary positions")
    p.add_argument("--date", required=True)
    p.add_argument("--planet", default="all")
    p.set_defaults(func=cmd_pos)

    # TRACK command
    p = sub.add_parser("track", help="Track planetary motion")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--step", type=positive_float, default=10)
    p.add_argument("--planet", default="all")
    p.add_argument("--csv", default=None)
    p.set_defaults(func=cmd_track)

    # EVENTS command
    p = sub.add_parser("events", help="Find conjunctions and oppositions")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--planet", default="all")
    p.set_defaults(func=cmd_events)

    # NBODY command
    p = sub.add_parser("nbody", help="Run N-body simulation")
    p.add_argument("--date", required=True)
    p.add_argument("--years", type=positive_float, default=1.0)
    p.add_argument("--dt", type=positive_float, default=0.5)
    p.add_argument("--sample", type=positive_float, default=30.0)
    p.add_argument("--calibrate", action="store_true")
    p.set_defaults(func=cmd_nbody)

    # PLOT command
    p = sub.add_parser("plot", help="Plot planetary orbits")
    p.add_argument("--date", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--outer", action="store_true")
    p.set_defaults(func=cmd_plot)

    # VERIFY command
    p = sub.add_parser("verify", help="Compare positions with JPL DE421")
    p.add_argument("--date", required=True)
    p.add_argument("--planet", default="jupiter")
    p.set_defaults(func=cmd_verify)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        args.func(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main() 