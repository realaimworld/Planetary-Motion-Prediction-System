"""
Solar System Simulation - textured Pygame edition
Install: pip install pygame
Run: python solar_system.py

Controls:
  Click planet / table row: zoom in
  Mouse wheel, + / -: zoom
  Left / Right arrows: previous / next planet
  Drag mouse: pan
  R: reset view       SPACE: pause
  Up / Down arrows: speed up / slow down
"""

import math
import random
import pygame

W, H = 1180, 720
PANEL_W = 400
TILT = 0.5
VMAX = 48.0
MOON_ANIMATION_SCALE = 0.10  # Visual-only: moons animate 10x slower than planet-time.

# name, semi-major axis (AU), period (days), display radius, color, moons, ring
# moon: name, orbit (1000 km), period (days; negative = retrograde), size, color
PLANETS = [
    ("Mercury", .387, 87.97, 2.6, (183, 178, 171), [], 0),
    ("Venus", .723, 224.7, 4, (230, 192, 122), [], 0),
    ("Earth", 1.0, 365.25, 4.2, (61, 123, 217),
     [("Moon", 384.4, 27.32, .6, (204, 204, 204))], 0),
    ("Mars", 1.524, 687, 3.2, (210, 86, 58),
     [("Phobos", 9.4, .319, .35, (170, 170, 170)),
      ("Deimos", 23.5, 1.263, .35, (187, 187, 187))], 0),
    ("Jupiter", 5.203, 4333, 9, (217, 166, 121),
     [("Io", 421.8, 1.769, .7, (232, 211, 106)),
      ("Europa", 671, 3.551, .65, (217, 203, 176)),
      ("Ganymede", 1070, 7.155, 1, (168, 155, 140)),
      ("Callisto", 1883, 16.69, .9, (111, 98, 88))], 0),
    ("Saturn", 9.537, 10759, 7.5, (209, 169, 138),
     [("Enceladus", 238, 1.37, .4, (255, 255, 255)),
      ("Tethys", 295, 1.888, .5, (221, 221, 221)),
      ("Dione", 377, 2.737, .5, (204, 204, 204)),
      ("Rhea", 527, 4.518, .6, (187, 187, 187)),
      ("Titan", 1222, 15.945, 1, (224, 162, 74))], 1),
    ("Uranus", 19.19, 30687, 5.5, (143, 211, 224),
     [("Ariel", 191, 2.52, .5, (204, 204, 204)),
      ("Umbriel", 266, 4.144, .5, (136, 136, 136)),
      ("Titania", 436, 8.706, .7, (187, 187, 187)),
      ("Oberon", 584, 13.46, .65, (170, 153, 153))], 0),
    ("Neptune", 30.07, 60190, 5.5, (63, 95, 217),
     [("Triton", 354.8, -5.877, .8, (230, 201, 201))], 0),
]


# NASA/NSSDC planetary fact-sheet orbital eccentricities.
# The listed moons retain circular-orbit approximations because their
# individual eccentricities are not included in this compact moon dataset.
ORBIT_ECCENTRICITY = {
    "Mercury": 0.206, "Venus": 0.007, "Earth": 0.017, "Mars": 0.094,
    "Jupiter": 0.049, "Saturn": 0.052, "Uranus": 0.047, "Neptune": 0.010,
}


def make_planet_texture(name, base_color, size=192):
    """Create a deterministic procedural texture with directional shading."""
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    rng = random.Random(name)
    craters = [
        (rng.uniform(-.85, .85), rng.uniform(-.85, .85),
         rng.uniform(.025, .10)) for _ in range(35)
    ]
    light = (-.45, -.35, .82)
    ll = math.sqrt(sum(v * v for v in light))
    light = tuple(v / ll for v in light)

    for py in range(size):
        for px in range(size):
            nx = (px - size / 2) / (size / 2)
            ny = (py - size / 2) / (size / 2)
            rr = nx * nx + ny * ny
            if rr >= 1:
                continue

            nz = math.sqrt(1 - rr)
            lat = math.asin(-ny)
            lon = math.atan2(nx, nz)
            noise = (
                math.sin(lon * 17 + lat * 11) *
                math.sin(lat * 23 - lon * 7) * .5 +
                math.sin(lon * 39 + lat * 31) * .25
            )
            r, g, b = base_color

            if name == "Mercury":
                variation = noise * 24
                for cx, cy, radius in craters:
                    d = math.hypot(nx - cx, ny - cy)
                    if abs(d - radius) < .012:
                        variation += 24
                    elif d < radius:
                        variation -= 13
                r, g, b = (r + variation, g + variation, b + variation)

            elif name == "Venus":
                variation = math.sin(lat * 22 + math.sin(lon * 5) * 2) * 15
                r, g, b = (r + variation, g + variation, b + variation * .6)

            elif name == "Earth":
                continent = (
                    math.sin(lon * 3 + math.sin(lat * 5)) * math.cos(lat * 4)
                    + math.sin(lon * 7 + lat * 8) * .35
                    + math.cos(lon * 11 - lat * 6) * .2
                )
                if continent > .38:
                    r, g, b = 64, 130, 65
                else:
                    r, g, b = 22, 85, 175
                clouds = math.sin(lon * 28 + lat * 19) + noise
                if clouds > .95:
                    r, g, b = min(255, r + 105), min(255, g + 105), min(255, b + 100)

            elif name == "Mars":
                variation = noise * 32
                r, g, b = (r + variation, g + variation * .65, b + variation * .45)

            elif name == "Jupiter":
                variation = math.sin(lat * 38 + math.sin(lat * 9) * 2) * 27 + noise * 9
                r, g, b = (r + variation, g + variation * .85, b + variation * .65)
                spot = ((lon - 2.5) / .32) ** 2 + ((lat + .12) / .16) ** 2
                if spot < 1:
                    r, g, b = 190, 75, 48

            elif name == "Saturn":
                variation = math.sin(lat * 32 + math.sin(lat * 7)) * 20 + noise * 6
                r, g, b = (r + variation, g + variation, b + variation * .8)

            elif name == "Uranus":
                variation = math.sin(lat * 30) * 8 + noise * 5
                r, g, b = (r + variation, g + variation, b + variation)

            elif name == "Neptune":
                variation = math.sin(lat * 35 + noise * 3) * 18
                r, g, b = (r + variation * .5, g + variation, b + variation)

            diffuse = max(0, nx * light[0] + ny * light[1] + nz * light[2])
            illumination = min(1.15, .13 + .87 * diffuse + (1 - nz) ** 5 * .18)
            color = tuple(max(0, min(255, int(c * illumination))) for c in (r, g, b))
            surf.set_at((px, py), (*color, 255))

    return surf


class Moon:
    def __init__(self, d, idx):
        self.name, self.a, self.T, self.size, self.color = d
        self.v = 2 * math.pi * self.a * 1e3 / (abs(self.T) * 86400)
        self.phase = idx * 2.1 + 1

    def angle(self, t):
        return self.phase + math.copysign(1, self.T) * 2 * math.pi * t / abs(self.T)


class Planet:
    def __init__(self, d, idx):
        self.name, self.a, self.T, self.r, self.color, md, self.ring = d
        self.R = 90 * math.sqrt(self.a)
        self.mu = 1.32712440018e11  # Sun GM, km^3/s^2 (JPL)
        self.e = ORBIT_ECCENTRICITY[self.name]
        self.a_km = self.a * 149597870.7
        self.n = 2 * math.pi / (self.T * 86400.0)
        self.v = 2 * math.pi * self.a_km / (self.T * 86400.0)
        self.th0 = (idx + 1) * 1.15
        self.moons = [Moon(m, j) for j, m in enumerate(md)]
        self.texture = make_planet_texture(self.name, self.color)
        self.texture_cache = {}

    def orbital_state(self, t):
        # Solve Kepler's equation M = E - e sin(E) by Newton iteration.
        mean_anomaly = (2 * math.pi * t / self.T) % (2 * math.pi)
        E = mean_anomaly
        for _ in range(8):
            E -= (E - self.e * math.sin(E) - mean_anomaly) / (1 - self.e * math.cos(E))
        root = math.sqrt(1 - self.e * self.e)
        x_orbit = self.a_km * (math.cos(E) - self.e)
        y_orbit = self.a_km * root * math.sin(E)
        factor = self.n / (1 - self.e * math.cos(E))
        vx_orbit = -self.a_km * math.sin(E) * factor
        vy_orbit = self.a_km * root * math.cos(E) * factor
        # Rotate the orbit so each planet starts at its own visual phase.
        c, s = math.cos(self.th0), math.sin(self.th0)
        x = (x_orbit * c - y_orbit * s) / self.a_km * self.R
        y = (x_orbit * s + y_orbit * c) / self.a_km * self.R
        vx = vx_orbit * c - vy_orbit * s
        vy = vx_orbit * s + vy_orbit * c
        return x, y, vx, vy

    def angle(self, t):
        x, y, _, _ = self.orbital_state(t)
        return math.atan2(y, x)

    def pos(self, t):
        x, y, _, _ = self.orbital_state(t)
        return x, y

    def velocity(self, t):
        _, _, vx, vy = self.orbital_state(t)
        return vx, vy, math.hypot(vx, vy)


class Sim:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Solar System Simulation")
        self.clock = pygame.time.Clock()
        self.f = pygame.font.SysFont("arial", 13)
        self.fs = pygame.font.SysFont("arial", 11)
        self.fb = pygame.font.SysFont("arial", 14, bold=True)
        self.planets = [Planet(d, i) for i, d in enumerate(PLANETS)]
        self.stars = [
            (random.random() * W, random.random() * H,
             random.random() * 1.4 + .4, random.randint(90, 255))
            for _ in range(260)
        ]
        self.t = 0.0
        self.playing = True
        self.speed = 10.0
        self.focus = -1
        self.cam = [0.0, 0.0, 1.0]
        self.tgt = [0.0, 0.0, 1.0]
        self.prev_tgt = [0.0, 0.0]
        self.hits = {}
        self.dragging = False
        self.moved = 0
        self.rows = []
        self.buttons = {}
        labels = [("prev", "<"), ("zout", "-"), ("zin", "+"),
                  ("next", ">"), ("reset", "R"), ("pause", "||")]
        x0 = PANEL_W + (W - PANEL_W) // 2 - 3 * 50
        for i, (k, txt) in enumerate(labels):
            self.buttons[k] = (pygame.Rect(x0 + i * 50, H - 54, 44, 40), txt)
        self.tgt[2] = self.cam[2] = self.fit()

    @property
    def cx(self):
        return PANEL_W + (W - PANEL_W) / 2

    @property
    def cy(self):
        return H / 2 - 25

    def fit(self):
        rn = self.planets[-1].R
        return min((W - PANEL_W) / 2 / (rn * 1.12),
                   (H - 150) / 2 / (rn * TILT * 1.12))

    def focus_zoom(self, i):
        if i == 0:
            return 2.5
        p = self.planets[i - 1]
        mr = p.r * 1.8 + 5 * len(p.moons) if p.moons else p.r * 2.4
        return min(40, (W - PANEL_W) / 2 * .85 / mr,
                   (H - 150) / 2 * .85 / (mr * TILT))

    def to_screen(self, x, y):
        z = self.cam[2]
        return self.cx + (x - self.cam[0]) * z, self.cy + (y - self.cam[1]) * z * TILT

    def set_focus(self, i):
        self.focus = i
        if i < 0:
            self.tgt[:] = [0, 0, self.fit()]
        else:
            self.tgt[2] = self.focus_zoom(i)

    def zoom(self, k):
        self.tgt[2] = max(.12, min(80, self.tgt[2] * k))

    def rate(self):
        return self.speed * (.1 if self.focus > 0 else 1.0)

    def ball(self, x, y, r, color):
        r = max(1, int(round(r)))
        pygame.draw.circle(self.screen, color, (int(x), int(y)), r)
        if r > 3:
            shade = tuple(int(c * .55) for c in color)
            pygame.draw.circle(self.screen, shade, (int(x), int(y)), r, max(1, r // 4))
            hi = tuple(min(255, c + 70) for c in color)
            pygame.draw.circle(self.screen, hi, (int(x - r * .3), int(y - r * .3)), max(1, r // 3))

    def ring(self, x, y, r, front):
        rx, ry = r * 2.25, r * .48
        rect = pygame.Rect(int(x - rx), int(y - ry), int(2 * rx), int(2 * ry))
        colors = [(100, 82, 65), (170, 145, 115), (220, 195, 160),
                  (130, 110, 90), (195, 175, 145)]
        for i, color in enumerate(colors):
            inset = i * max(1, int(r * .13))
            ring_rect = rect.inflate(-inset * 2, -inset)
            if ring_rect.width > 0 and ring_rect.height > 0:
                start, end = ((math.pi, 2 * math.pi) if front else (0, math.pi))
                pygame.draw.arc(self.screen, color, ring_rect, start, end,
                                max(1, int(r * .12)))

    def orbit(self, x, y, R, color):
        rx = R * self.cam[2]
        if rx < 2 or rx > 6000:
            return
        pygame.draw.ellipse(self.screen, color,
                            (x - rx, y - rx * TILT, 2 * rx, 2 * rx * TILT), 1)

    def text(self, s, pos, font=None, color=(232, 236, 255), center=False):
        img = (font or self.f).render(s, True, color)
        rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        self.screen.blit(img, rect)

    def draw_planet(self, i):
        p = self.planets[i - 1]
        wx, wy = p.pos(self.t)
        x, y = self.to_screen(wx, wy)
        z = self.cam[2]
        r = p.r * max(z, .8)
        self.hits[i] = (x, y, max(r, 14))

        if p.ring:
            self.ring(x, y, r, False)

        diameter = max(2, int(round(r * 2)))
        if diameter not in p.texture_cache:
            p.texture_cache[diameter] = pygame.transform.smoothscale(
                p.texture, (diameter, diameter)
            )
        self.screen.blit(p.texture_cache[diameter],
                         (int(x - diameter / 2), int(y - diameter / 2)))

        # Atmospheric rim for Earth, Venus and the ice giants.
        if p.name in ("Earth", "Venus", "Uranus", "Neptune") and r >= 3:
            glow_radius = max(1, int(r + max(1, r * .12)))
            glow = pygame.Surface((glow_radius * 2 + 4, glow_radius * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(glow, (100, 170, 255, 45),
                               (glow_radius + 2, glow_radius + 2), glow_radius,
                               max(1, int(r * .12)))
            self.screen.blit(glow, (int(x - glow_radius - 2), int(y - glow_radius - 2)))

        if p.ring:
            self.ring(x, y, r, True)

        self.text(p.name, (x, y + r * (1.7 if p.ring else 1) + 12),
                  self.fs, center=True)

        if p.moons and z * (p.r * 1.8 + 5 * len(p.moons)) > 45:
            for j, m in enumerate(p.moons):
                ro = p.r * 1.8 + 5 * (j + 1)
                self.orbit(x, y, ro, (60, 64, 90))
                a = m.angle(self.t * MOON_ANIMATION_SCALE)
                mx = x + math.cos(a) * ro * z
                my = y + math.sin(a) * ro * z * TILT
                ms = max(1.5, m.size * z)
                self.ball(mx, my, ms, m.color)
                if i == self.focus:
                    self.text(m.name, (mx, my - ms - 8), self.fs,
                              (255, 210, 63), True)

    def draw_world(self):
        scr = self.screen
        scr.fill((4, 5, 13))
        for sx, sy, s, b in self.stars:
            scr.fill((b, b, b), (sx, sy, s, s))

        ox, oy = self.to_screen(0, 0)
        for i, p in enumerate(self.planets, 1):
            self.orbit(ox, oy, p.R,
                       (95, 100, 130) if i == self.focus else (50, 54, 78))

        self.hits = {}
        back = [i for i in range(1, 9) if self.planets[i - 1].pos(self.t)[1] < 0]
        front = [i for i in range(1, 9) if i not in back]
        for i in back:
            self.draw_planet(i)

        sr = 14 * max(self.cam[2], .8)
        glow_size = max(8, int(sr * 7))
        glow = pygame.Surface((glow_size, glow_size), pygame.SRCALPHA)
        for k in range(8, 0, -1):
            pygame.draw.circle(glow, (255, 170, 40, 12), glow.get_rect().center,
                               max(1, int(sr * (1 + k * .28))))
        scr.blit(glow, glow.get_rect(center=(int(ox), int(oy))))
        pygame.draw.circle(scr, (255, 216, 63), (int(ox), int(oy)), max(1, int(sr)))
        pygame.draw.circle(scr, (255, 245, 180), (int(ox - sr * .25), int(oy - sr * .25)),
                           max(1, int(sr * .25)))
        self.hits[0] = (ox, oy, max(sr, 16))

        for i in front:
            self.draw_planet(i)

    def draw_panel(self):
        scr = self.screen
        pygame.draw.rect(scr, (8, 11, 28), (0, 0, PANEL_W, H))
        pygame.draw.line(scr, (50, 56, 100), (PANEL_W, 0), (PANEL_W, H))
        self.rows = []
        y = 10
        self.text("PLANETS: POSITION & VELOCITY", (10, y), self.fb, (142, 152, 196))
        y += 26
        heads = ["Body", "x, y (AU)", "vx, vy (km/s)", "speed"]
        cols = [10, 90, 192, 305]
        for h, cxp in zip(heads, cols):
            self.text(h, (cxp, y), self.fs, (142, 152, 196))
        y += 18

        for i, p in enumerate(self.planets, 1):
            px, py, pvx, pvy = p.orbital_state(self.t)
            rect = pygame.Rect(4, y - 2, PANEL_W - 8, 22)
            if i == self.focus:
                pygame.draw.rect(scr, (60, 52, 20), rect)
            self.rows.append((rect, i))
            current_speed = math.hypot(pvx, pvy)
            bar = pygame.Rect(300, y - 2, int(90 * current_speed / VMAX), 22)
            pygame.draw.rect(scr, tuple(int(q * .45) for q in p.color), bar)
            pygame.draw.circle(scr, p.color, (16, y + 9), 4)
            self.text(p.name, (24, y + 2), self.fs)
            self.text(f"{px / p.R * p.a:6.2f}, {py / p.R * p.a:6.2f}", (cols[1], y + 2), self.fs)
            self.text(f"{pvx:6.1f}, {pvy:6.1f}", (cols[2], y + 2), self.fs)
            self.text(f"{current_speed:.1f}", (cols[3] + 2, y + 2), self.fs)
            y += 24

        y += 12
        if self.focus > 0:
            p = self.planets[self.focus - 1]
            self.text(f"MOONS OF {p.name.upper()} ({len(p.moons)})",
                      (10, y), self.fb, (142, 152, 196))
            y += 26
            if not p.moons:
                self.text(f"{p.name} has no moons.", (10, y), self.f, (142, 152, 196))
            else:
                for h, cxp in zip(["Moon", "x, y (10^3 km)", "vx, vy (km/s)", "speed"], cols):
                    self.text(h, (cxp, y), self.fs, (142, 152, 196))
                y += 18
                mv = max(m.v for m in p.moons)
                for m in p.moons:
                    sg = math.copysign(1, m.T)
                    a = m.angle(self.t * MOON_ANIMATION_SCALE)
                    c, s = math.cos(a), math.sin(a)
                    pygame.draw.rect(scr, tuple(int(q * .45) for q in m.color),
                                     (300, y - 2, int(90 * m.v / mv), 22))
                    pygame.draw.circle(scr, m.color, (16, y + 9), 4)
                    self.text(m.name, (24, y + 2), self.fs)
                    self.text(f"{m.a * c:6.0f}, {m.a * s:6.0f}", (cols[1], y + 2), self.fs)
                    self.text(f"{-sg * m.v * s:6.2f}, {sg * m.v * c:6.2f}",
                              (cols[2], y + 2), self.fs)
                    self.text(f"{m.v:.2f}", (cols[3] + 2, y + 2), self.fs)
                    y += 24
                y += 6
                self.text("(orbit sizes not to scale)", (10, y), self.fs, (142, 152, 196))

        self.text("Click a row/planet to zoom. Elliptical planet orbits; moon speeds are mean estimates.",
                  (10, H - 22), self.fs, (142, 152, 196))

    def draw_ui(self):
        scr = self.screen
        for k, (rect, txt) in self.buttons.items():
            if k == "pause":
                txt = "||" if self.playing else ">"
            pygame.draw.rect(scr, (20, 24, 52), rect, border_radius=8)
            pygame.draw.rect(scr, (70, 78, 130), rect, 1, border_radius=8)
            self.text(txt, rect.center, self.fb, center=True)

        if self.focus < 0:
            info = "Overview"
        elif self.focus == 0:
            info = "Sun"
        else:
            p = self.planets[self.focus - 1]
            info = f"{p.name}  |  {len(p.moons)} moon(s)  |  {p.velocity(self.t)[2]:.1f} km/s"
        chip = f"Day {int(self.t)}   |   {info}   |   speed {self.rate():.2f} d/s"
        self.text(chip, (W - 12 - self.f.size(chip)[0], 12),
                  self.f, (255, 210, 63))

    def click(self, pos):
        mx, my = pos
        for k, (rect, _) in self.buttons.items():
            if rect.collidepoint(pos):
                self.press(k)
                return
        if mx < PANEL_W:
            for rect, i in self.rows:
                if rect.collidepoint(pos):
                    self.set_focus(i)
            return

        best, bd = None, 1e9
        for i, (x, y, r) in self.hits.items():
            d = math.hypot(x - mx, y - my)
            if d < r + 8 and d < bd:
                best, bd = i, d
        if best is not None:
            self.set_focus(best)

    def press(self, k):
        if k == "zin":
            self.zoom(1.5)
        elif k == "zout":
            self.zoom(1 / 1.5)
        elif k == "prev":
            self.set_focus(8 if self.focus <= -1 else self.focus - 1)
        elif k == "next":
            self.set_focus(-1 if self.focus >= 8 else self.focus + 1)
        elif k == "reset":
            self.set_focus(-1)
        elif k == "pause":
            self.playing = not self.playing

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            self.dragging, self.moved = True, 0
        elif e.type == pygame.MOUSEMOTION and self.dragging and e.pos[0] > PANEL_W:
            dx, dy = e.rel
            self.moved += abs(dx) + abs(dy)
            if self.moved > 6:
                self.focus = -1
                z = self.cam[2]
                self.tgt[0] -= dx / z
                self.tgt[1] -= dy / (z * TILT)
                self.cam[0], self.cam[1] = self.tgt[0], self.tgt[1]
                self.prev_tgt = [self.tgt[0], self.tgt[1]]
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            if self.moved <= 6:
                self.click(e.pos)
            self.dragging = False
        elif e.type == pygame.MOUSEWHEEL:
            self.zoom(1.15 if e.y > 0 else 1 / 1.15)
        elif e.type == pygame.KEYDOWN:
            k = e.key
            if k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.zoom(1.5)
            elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.zoom(1 / 1.5)
            elif k == pygame.K_LEFT:
                self.press("prev")
            elif k == pygame.K_RIGHT:
                self.press("next")
            elif k == pygame.K_r:
                self.press("reset")
            elif k == pygame.K_SPACE:
                self.press("pause")
            elif k == pygame.K_UP:
                self.speed = min(1000, self.speed * 1.5)
            elif k == pygame.K_DOWN:
                self.speed = max(.1, self.speed / 1.5)

    def update(self, dt):
        if self.playing:
            self.t += self.rate() * dt
        if self.focus == 0:
            self.tgt[0] = self.tgt[1] = 0
        elif self.focus > 0:
            self.tgt[0], self.tgt[1] = self.planets[self.focus - 1].pos(self.t)

        d = math.exp(-dt * 8)
        ox, oy = self.cam[0] - self.prev_tgt[0], self.cam[1] - self.prev_tgt[1]
        self.cam[0] = self.tgt[0] + ox * d
        self.cam[1] = self.tgt[1] + oy * d
        self.prev_tgt = [self.tgt[0], self.tgt[1]]
        self.cam[2] = math.exp(
            math.log(self.cam[2]) +
            (math.log(self.tgt[2]) - math.log(self.cam[2])) * (1 - d)
        )

    def run(self):
        running = True
        while running:
            dt = min(.05, self.clock.tick(60) / 1000)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                else:
                    self.handle(e)
            self.update(dt)
            self.draw_world()
            self.draw_panel()
            self.draw_ui()
            pygame.display.flip()
        pygame.quit()


if __name__ == "__main__":
    Sim().run()