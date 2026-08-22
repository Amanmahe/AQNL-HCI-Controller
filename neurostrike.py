#!/usr/bin/env python3
"""
NEUROSTRIKE - Graveyard Defense (Lightweight Python/pygame edition)

Built to run comfortably on modest Linux hardware such as the
Arduino UNO Q (quad-core Cortex-A53, 2-4GB RAM). Pure 2D drawing
with simple shapes -- no 3D engine, no external assets, no GPU
requirement -- so it stays light on CPU/RAM and starts instantly.

Controls:
  LEFT / RIGHT  - move
  UP            - fire
  DOWN          - heavy power shot (costs more ammo, more damage)
  C             - cycle gun (Pistol / Shotgun / Rifle)
  R             - reload
  ESC           - quit
"""

import math
import random
import sys
import pygame

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
WIDTH, HEIGHT = 900, 560
FPS = 45  # capped low on purpose -- plenty smooth, easy on weaker CPUs

BG_TOP = (8, 18, 12)
BG_BOTTOM = (2, 6, 4)
GREEN_TEXT = (169, 255, 176)
GREEN_BRIGHT = (77, 255, 122)
GREEN_DIM = (125, 216, 138)

GUNS = [
    {
        "name": "PISTOL", "color": (143, 214, 255),
        "dmg": 14, "mag": 12, "fire_delay": 260, "reload_time": 900,
        "power_mult": 2.2, "power_cost": 3, "spread": 4, "bullets": 1, "speed": 11,
    },
    {
        "name": "SHOTGUN", "color": (255, 207, 107),
        "dmg": 9, "mag": 6, "fire_delay": 520, "reload_time": 1300,
        "power_mult": 1.8, "power_cost": 3, "spread": 26, "bullets": 4, "speed": 10,
    },
    {
        "name": "RIFLE", "color": (255, 143, 143),
        "dmg": 8, "mag": 30, "fire_delay": 110, "reload_time": 1600,
        "power_mult": 2.0, "power_cost": 5, "spread": 8, "bullets": 1, "speed": 14,
    },
]

pygame.init()
pygame.display.set_caption("NEUROSTRIKE - Graveyard Defense")
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()

font_title = pygame.font.SysFont("couriernew", 26, bold=True)
font_small = pygame.font.SysFont("couriernew", 12)
font_med = pygame.font.SysFont("couriernew", 15, bold=True)
font_big = pygame.font.SysFont("couriernew", 34, bold=True)
font_hud = pygame.font.SysFont("couriernew", 20, bold=True)


# ---------------------------------------------------------------------------
# BACKGROUND (precomputed once -- cheap to blit every frame)
# ---------------------------------------------------------------------------
def build_background():
    bg = pygame.Surface((WIDTH, HEIGHT))
    for y in range(HEIGHT):
        t = y / HEIGHT
        r = int(BG_TOP[0] + (BG_BOTTOM[0] - BG_TOP[0]) * t)
        g = int(BG_TOP[1] + (BG_BOTTOM[1] - BG_TOP[1]) * t)
        b = int(BG_TOP[2] + (BG_BOTTOM[2] - BG_TOP[2]) * t)
        pygame.draw.line(bg, (r, g, b), (0, y), (WIDTH, y))
    # stars
    rng = random.Random(7)
    for _ in range(80):
        x = rng.randint(0, WIDTH)
        y = rng.randint(0, 140)
        s = rng.choice([1, 1, 2])
        pygame.draw.rect(bg, (200, 220, 200), (x, y, s, s))
    return bg


STATIC_BG = build_background()


def draw_moon(surf):
    pygame.draw.circle(surf, (150, 170, 150), (WIDTH // 2, 62), 40)
    pygame.draw.circle(surf, (240, 244, 235), (WIDTH // 2, 60), 33)


def draw_ground(surf):
    horizon = 130
    ground_rect = pygame.Rect(0, horizon, WIDTH, HEIGHT - horizon)
    pygame.draw.rect(surf, (10, 22, 14), ground_rect)
    cx = WIDTH // 2
    for i in range(-3, 4):
        top_x = cx + i * 34
        bot_x = cx + i * 140
        color = (18, 34, 20) if i % 2 == 0 else (13, 27, 16)
        pygame.draw.polygon(
            surf, color,
            [(top_x, horizon), (top_x + 26, horizon), (bot_x + 90, HEIGHT), (bot_x - 30, HEIGHT)]
        )


def draw_tombstone(surf, x, y, w, h, alpha_scale=1.0):
    color = (36, 54, 38)
    rect = pygame.Rect(int(x - w / 2), int(y), int(w), int(h))
    pygame.draw.rect(surf, color, rect, border_radius=int(w * 0.4))


# ---------------------------------------------------------------------------
# GAME STATE
# ---------------------------------------------------------------------------
class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.running = True
        self.game_over = False
        self.score = 0
        self.lives = 3
        self.level = 1
        self.player_x = WIDTH / 2
        self.gun_index = 0
        self.ammo = GUNS[0]["mag"]
        self.reloading = False
        self.reload_start = 0
        self.last_fire = 0
        self.bullets = []   # dict: x,y,vx,vy,dmg,power,color
        self.enemies = []   # dict: x,y,speed,hp,maxhp,bob
        self.particles = [] # dict: x,y,vx,vy,life,color
        self.spawn_timer = 0
        self.spawn_interval = 1500
        self.flash_msg = ""
        self.flash_timer = 0
        self.tombstones = [
            (random.uniform(30, WIDTH - 30), random.uniform(150, HEIGHT - 120),
             random.uniform(22, 34), random.uniform(30, 48))
            for _ in range(9)
        ]

    # ---------------- gun handling ----------------
    def gun(self):
        return GUNS[self.gun_index]

    def switch_gun(self):
        self.gun_index = (self.gun_index + 1) % len(GUNS)
        self.reloading = False
        self.ammo = min(self.ammo, self.gun()["mag"])
        self.flash(f"WEAPON: {self.gun()['name']}")

    def reload(self):
        g = self.gun()
        if self.reloading or self.ammo == g["mag"]:
            return
        self.reloading = True
        self.reload_start = pygame.time.get_ticks()
        self.flash("RELOADING...")

    def flash(self, msg):
        self.flash_msg = msg
        self.flash_timer = 900

    def fire(self, power):
        g = self.gun()
        now = pygame.time.get_ticks()
        if self.reloading:
            return
        if now - self.last_fire < g["fire_delay"]:
            return
        cost = g["power_cost"] if power else 1
        if self.ammo < cost:
            self.reload()
            return
        self.ammo -= cost
        self.last_fire = now

        shots = g["bullets"]
        for i in range(shots):
            spread = random.uniform(-g["spread"], g["spread"])
            if shots > 1:
                spread += (i - (shots - 1) / 2) * 10
            angle = math.radians(spread)
            speed = g["speed"] * (1.3 if power else 1.0)
            self.bullets.append({
                "x": self.player_x, "y": HEIGHT - 118,
                "vx": math.sin(angle) * speed,
                "vy": -math.cos(angle) * speed,
                "dmg": g["dmg"] * g["power_mult"] if power else g["dmg"],
                "power": power,
                "color": g["color"],
            })
        if self.ammo <= 0:
            self.reload()

    # ---------------- enemies ----------------
    def spawn_enemy(self):
        hp = 4 + random.randint(0, 3) + self.level
        self.enemies.append({
            "x": random.uniform(90, WIDTH - 90),
            "y": -40.0,
            "speed": 0.35 + random.uniform(0, 0.3) + self.level * 0.05,
            "hp": hp, "maxhp": hp,
            "bob": random.uniform(0, math.pi * 2),
        })

    def spawn_particles(self, x, y, color, n):
        for _ in range(n):
            ang = random.uniform(0, math.pi * 2)
            spd = random.uniform(1, 4)
            self.particles.append({
                "x": x, "y": y,
                "vx": math.cos(ang) * spd, "vy": math.sin(ang) * spd,
                "life": random.uniform(300, 550), "color": color,
            })

    # ---------------- update ----------------
    def update(self, dt, keys):
        if not self.running:
            return
        speed = 7 * (dt / 16.0)
        if keys[pygame.K_LEFT]:
            self.player_x -= speed
        if keys[pygame.K_RIGHT]:
            self.player_x += speed
        self.player_x = max(60, min(WIDTH - 60, self.player_x))

        if keys[pygame.K_UP]:
            self.fire(False)
        if keys[pygame.K_DOWN]:
            self.fire(True)

        if self.reloading:
            g = self.gun()
            if pygame.time.get_ticks() - self.reload_start >= g["reload_time"]:
                self.ammo = g["mag"]
                self.reloading = False

        self.spawn_timer += dt
        if self.spawn_timer > self.spawn_interval:
            self.spawn_timer = 0
            self.spawn_enemy()
            self.spawn_interval = max(550, self.spawn_interval - 15)

        # bullets
        for b in self.bullets:
            b["x"] += b["vx"] * (dt / 16.0)
            b["y"] += b["vy"] * (dt / 16.0)
        self.bullets = [b for b in self.bullets if -20 < b["y"] < HEIGHT + 20 and -20 < b["x"] < WIDTH + 20]

        # enemies move
        for en in self.enemies:
            en["y"] += en["speed"] * (dt / 16.0)
            en["bob"] += 0.05

        # collisions
        for en in self.enemies:
            if en.get("dead"):
                continue
            for b in self.bullets:
                if b.get("hit"):
                    continue
                dx, dy = b["x"] - en["x"], b["y"] - en["y"]
                if dx * dx + dy * dy < 26 * 26:
                    b["hit"] = True
                    en["hp"] -= b["dmg"]
                    self.spawn_particles(b["x"], b["y"], b["color"], 10 if b["power"] else 5)
        self.bullets = [b for b in self.bullets if not b.get("hit")]

        for en in self.enemies:
            if en.get("dead"):
                continue
            if en["hp"] <= 0:
                en["dead"] = True
                self.score += 10 * self.level
                self.spawn_particles(en["x"], en["y"], (125, 255, 138), 16)
                self.level = 1 + self.score // 300
            elif en["y"] > HEIGHT - 100:
                en["dead"] = True
                self.lives -= 1
                self.spawn_particles(en["x"], en["y"], (255, 90, 90), 18)
                if self.lives <= 0:
                    self.running = False
                    self.game_over = True
        self.enemies = [en for en in self.enemies if not en.get("dead")]

        # particles
        for p in self.particles:
            p["x"] += p["vx"] * (dt / 16.0)
            p["y"] += p["vy"] * (dt / 16.0)
            p["vy"] += 0.12 * (dt / 16.0)
            p["life"] -= dt
        self.particles = [p for p in self.particles if p["life"] > 0]

        if self.flash_timer > 0:
            self.flash_timer -= dt


# ---------------------------------------------------------------------------
# DRAW
# ---------------------------------------------------------------------------
def draw_player(surf, g: Game):
    x, y = g.player_x, HEIGHT - 95
    pygame.draw.ellipse(surf, (92, 214, 92), (x - 52, y - 40, 104, 100))
    gun = g.gun()
    pygame.draw.rect(surf, gun["color"], (x - 4, y - 90, 8, 40), border_radius=3)


def draw_enemy(surf, en):
    bob = math.sin(en["bob"]) * 3
    x, y = en["x"], en["y"] + bob
    pygame.draw.rect(surf, (43, 43, 56), (x - 20, y - 8, 40, 50), border_radius=4)
    pygame.draw.circle(surf, (217, 230, 184), (int(x), int(y - 22)), 20)
    pygame.draw.circle(surf, (20, 20, 20), (int(x - 7), int(y - 24)), 3)
    pygame.draw.circle(surf, (20, 20, 20), (int(x + 7), int(y - 24)), 3)
    # health bar
    pct = max(0.0, en["hp"] / en["maxhp"])
    bar_w = 44
    pygame.draw.rect(surf, (15, 15, 15), (x - bar_w / 2, y - 50, bar_w, 5))
    col = (109, 255, 109) if pct > 0.5 else (255, 211, 109) if pct > 0.25 else (255, 109, 109)
    pygame.draw.rect(surf, col, (x - bar_w / 2, y - 50, bar_w * pct, 5))


def draw_bullet(surf, b):
    r = 6 if b["power"] else 3
    pygame.draw.circle(surf, b["color"], (int(b["x"]), int(b["y"])), r)


def draw_particles(surf, particles):
    for p in particles:
        a = max(0, min(255, int(255 * p["life"] / 500)))
        col = (*p["color"], )
        s = pygame.Surface((4, 4), pygame.SRCALPHA)
        s.fill((*col, a))
        surf.blit(s, (p["x"] - 2, p["y"] - 2))


def draw_hud(surf, g: Game):
    surf.blit(font_title.render("NEURO", True, GREEN_TEXT), (16, 10))
    w = font_title.size("NEURO")[0]
    surf.blit(font_title.render("STRIKE", True, GREEN_BRIGHT), (16 + w, 10))
    surf.blit(font_small.render("TRAINING PROTOCOL - PYTHON EDITION", True, GREEN_DIM), (16, 40))

    lvl_surf = font_small.render(f"LEVEL {g.level}", True, GREEN_DIM)
    surf.blit(lvl_surf, (WIDTH / 2 - lvl_surf.get_width() / 2, 14))

    score_lbl = font_small.render("SCORE", True, GREEN_TEXT)
    surf.blit(score_lbl, (WIDTH - 16 - score_lbl.get_width(), 8))
    score_val = font_hud.render(str(g.score).zfill(6), True, (234, 255, 234))
    surf.blit(score_val, (WIDTH - 16 - score_val.get_width(), 24))

    hearts = "\u2665 " * g.lives if g.lives > 0 else "-"
    hp_surf = font_med.render(hearts, True, (255, 109, 109))
    surf.blit(hp_surf, (WIDTH - 16 - hp_surf.get_width(), 50))

    focus = font_small.render("* FOCUS, THEN STRIKE", True, GREEN_DIM)
    surf.blit(focus, (WIDTH / 2 - focus.get_width() / 2, HEIGHT - 178))

    box_w, gap = 150, 12
    total = box_w * 3 + gap * 2
    start_x = WIDTH / 2 - total / 2
    panel_y = HEIGHT - 66
    for i, gun in enumerate(GUNS):
        bx = start_x + i * (box_w + gap)
        active = i == g.gun_index
        rect = pygame.Rect(bx, panel_y, box_w, 46)
        bg_col = (30, 60, 38) if active else (30, 30, 30)
        pygame.draw.rect(surf, bg_col, rect, border_radius=6)
        border_col = gun["color"] if active else (44, 82, 54)
        pygame.draw.rect(surf, border_col, rect, width=2 if active else 1, border_radius=6)
        name_surf = font_med.render(gun["name"], True, gun["color"])
        surf.blit(name_surf, (bx + 10, panel_y + 6))
        if active:
            txt = "RELOADING..." if g.reloading else f"AMMO {g.ammo}/{gun['mag']}"
        else:
            txt = f"MAG {gun['mag']}"
        ammo_surf = font_small.render(txt, True, (155, 230, 165))
        surf.blit(ammo_surf, (bx + 10, panel_y + 26))

    if g.flash_timer > 0:
        alpha = max(0, min(255, int(255 * g.flash_timer / 500)))
        fmsg = font_med.render(g.flash_msg, True, (234, 255, 234))
        fmsg.set_alpha(alpha)
        surf.blit(fmsg, (WIDTH / 2 - fmsg.get_width() / 2, HEIGHT / 2 - 140))


def draw_scene(surf, g: Game):
    surf.blit(STATIC_BG, (0, 0))
    draw_moon(surf)
    draw_ground(surf)
    for (x, y, w, h) in g.tombstones:
        draw_tombstone(surf, x, y, w, h)
    for en in g.enemies:
        draw_enemy(surf, en)
    for b in g.bullets:
        draw_bullet(surf, b)
    draw_particles(surf, g.particles)
    draw_player(surf, g)
    draw_hud(surf, g)


def draw_start_screen(surf):
    surf.fill((0, 0, 0))
    title = font_big.render("NEUROSTRIKE", True, GREEN_TEXT)
    surf.blit(title, (WIDTH / 2 - title.get_width() / 2, HEIGHT / 2 - 140))
    sub = font_small.render("TRAINING PROTOCOL - GRAVEYARD DEFENSE", True, GREEN_DIM)
    surf.blit(sub, (WIDTH / 2 - sub.get_width() / 2, HEIGHT / 2 - 95))

    lines = [
        "LEFT / RIGHT  - move",
        "UP            - fire",
        "DOWN          - heavy power shot",
        "C             - switch weapon (3 guns)",
        "R             - reload",
    ]
    for i, line in enumerate(lines):
        s = font_small.render(line, True, GREEN_DIM)
        surf.blit(s, (WIDTH / 2 - s.get_width() / 2, HEIGHT / 2 - 40 + i * 20))

    prompt = font_med.render("PRESS ENTER TO START", True, GREEN_BRIGHT)
    surf.blit(prompt, (WIDTH / 2 - prompt.get_width() / 2, HEIGHT / 2 + 90))


def draw_gameover_screen(surf, g: Game):
    surf.fill((0, 0, 0))
    title = font_big.render("MISSION FAILED", True, (255, 130, 130))
    surf.blit(title, (WIDTH / 2 - title.get_width() / 2, HEIGHT / 2 - 60))
    score_s = font_med.render(f"FINAL SCORE: {g.score}", True, GREEN_DIM)
    surf.blit(score_s, (WIDTH / 2 - score_s.get_width() / 2, HEIGHT / 2 - 10))
    prompt = font_med.render("PRESS ENTER TO RETRY", True, GREEN_BRIGHT)
    surf.blit(prompt, (WIDTH / 2 - prompt.get_width() / 2, HEIGHT / 2 + 40))


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
def main():
    game = Game()
    game.running = False
    started = False

    while True:
        dt = clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                if event.key == pygame.K_RETURN:
                    if not started or game.game_over:
                        game.reset()
                        game.running = True
                        started = True
                if started and game.running:
                    if event.key == pygame.K_c:
                        game.switch_gun()
                    if event.key == pygame.K_r:
                        game.reload()

        keys = pygame.key.get_pressed()

        if not started:
            draw_start_screen(screen)
        elif game.game_over:
            draw_gameover_screen(screen, game)
        else:
            game.update(dt, keys)
            draw_scene(screen, game)

        pygame.display.flip()


if __name__ == "__main__":
    main()
