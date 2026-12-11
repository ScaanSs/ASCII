import math
import os
import sys
import time

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

W, H = 960, 760
FONT_SIZE = 10
FPS_RECORD = 30
DURATION = 13.0
TYPED = "vibecoders.win"
MESSAGE = "vibecoders "
RAMP = np.array(list(" .,:;-~=+*x#%@"))
GLITCH = "01<>{}[]#$%&*+=?!ABXZ"
HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "logo.png")
CROP = (48, 43, 166, 166)

SWIRL = ((131.5 - 48) / 166, (128 - 43) / 166, 0.165)
T_REV, T_END = 1.4, 10.0

RECORD = "--record" in sys.argv
OUT_DIR = "frames"
if RECORD:
    os.makedirs(OUT_DIR, exist_ok=True)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("vibecoders.win")
font = pygame.font.SysFont("consolas,menlo,dejavusansmono,liberationmono,couriernew", FONT_SIZE, bold=True)
cw, ch = font.size("M")
COLS, ROWS = W // cw, H // ch

src = pygame.image.load(IMG).convert().subsurface(CROP)
side = H * 0.92
x0, y0 = (W - side) / 2, (H - side) / 2
tex = pygame.transform.smoothscale(src, (int(side / cw * 2), int(side / ch * 2)))
TEX = np.transpose(pygame.surfarray.array3d(tex), (1, 0, 2)).astype(float) / 255
U, V = np.meshgrid(((np.arange(COLS) + 0.5) * cw - x0) / side, ((np.arange(ROWS) + 0.5) * ch - y0) / side)
INSIDE = (U >= 0) & (U <= 1) & (V >= 0) & (V <= 1)
RAD = np.hypot(U - SWIRL[0], V - SWIRL[1])

rng = np.random.default_rng(7)
RND, R2, R3 = rng.random((3, ROWS, COLS))
PH = rng.random((ROWS, COLS)) * 6.28
SETTLE = 0.12 + rng.random((ROWS, COLS)) * 0.4
TR = T_REV + 2.2 * np.clip(RAD / 0.7, 0, 1) + 0.25 * RND
DLY = T_END + 1.2 * (1 - V) + 0.4 * RND
MSG_GRID = np.array([[MESSAGE[(r * COLS + c) % len(MESSAGE)] for c in range(COLS)] for r in range(ROWS)])
LETTERS = [c for c in MESSAGE if c != " "]
ND = 90
D_P = rng.random((ND, 2))
D_V = rng.uniform(8, 26, ND)
D_PH = rng.uniform(0, 6.28, ND)

def ss(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)

def samp(A, u, v):
    h, w = A.shape[:2]
    x, y = np.clip(u, 0, 1) * (w - 1), np.clip(v, 0, 1) * (h - 1)
    xa, ya = np.floor(x).astype(int), np.floor(y).astype(int)
    xb, yb = np.minimum(xa + 1, w - 1), np.minimum(ya + 1, h - 1)
    fx, fy = (x - xa)[..., None], (y - ya)[..., None]
    return (A[ya, xa] * (1 - fx) * (1 - fy) + A[ya, xb] * fx * (1 - fy)
            + A[yb, xa] * (1 - fx) * fy + A[yb, xb] * fx * fy)

def blur5(a):
    p = np.pad(a, 2, mode="edge")
    h = sum(p[:, i:i + a.shape[1]] for i in range(5)) / 5
    return sum(h[i:i + a.shape[0]] for i in range(5)) / 5

def make(t):

    spin = 2 * math.pi * float(ss(3.6, 5.2, t) + ss(7.0, 8.6, t))
    ang = spin * (1 - ss(SWIRL[2] * 0.85, SWIRL[2] * 1.05, RAD))
    breath = 1 + 0.012 * math.sin(t * 1.7)
    du, dv = (U - SWIRL[0]) * breath, (V - SWIRL[1]) * breath
    ca, sa = np.cos(ang), np.sin(ang)
    u2 = SWIRL[0] + du * ca - dv * sa
    v2 = SWIRL[1] + du * sa + dv * ca
    rgb = samp(TEX, u2, v2)
    L = rgb @ np.array([0.299, 0.587, 0.114])
    La = np.clip((L - 0.07) / 0.55, 0, 1) ** 0.7
    La = np.clip(La + 1.2 * (La - blur5(La)), 0, 1)

    P = np.pad(La, 1, mode="edge")
    gx = (P[1:-1, 2:] - P[1:-1, :-2]) / cw
    gu = -(P[2:, 1:-1] - P[:-2, 1:-1]) / ch
    a = np.degrees(np.arctan2(gx, -gu)) % 180
    ech = np.select([(a < 22.5) | (a >= 157.5), a < 67.5, a < 112.5], ["-", "/", "|"], "\\")
    edge = np.hypot(gx, gu) * cw > 0.32

    chars = RAMP[np.clip((La * (len(RAMP) - 1) + 0.5).astype(int), 0, len(RAMP) - 1)]
    chars = np.where(La > 0.93, MSG_GRID, chars)
    chars = np.where(edge & (La > 0.15), ech, chars)

    k = La[..., None]
    col = (np.array([0.42, 0.26, 0.95]) * (1 - k) + np.array([0.74, 0.56, 1.0]) * k) * (0.35 + 0.65 * k)
    band = (U + V) * 0.5 - ((t - 5.4) * 0.45)
    shine = np.exp(-(band / 0.05) ** 2) * float(ss(5.2, 5.6, t) * (1 - ss(7.6, 8.0, t)))
    ring_r = (t - 8.7) * 0.55
    ring = np.exp(-((RAD - ring_r) / 0.025) ** 2) * float(ss(8.7, 8.8, t) * (1 - ss(9.6, 10.0, t)))
    glow = np.clip(shine + ring * 0.8, 0, 1)[..., None]
    col = col * (1 - glow) + np.array([1.0, 0.97, 1.0]) * glow
    col = np.where(edge[..., None], np.clip(col * 1.2 + np.array([0.08, 0.04, 0.14]), 0, 1), col)
    filled = ((La > 0.08) | (ring > 0.3)) & INSIDE
    chars = np.where((ring > 0.3) & (La <= 0.08), "o", chars)
    return chars, col, filled

def text_layer(t, gen):
    row, out = ROWS // 2, []
    blink = (t * 2.2) % 1 < 0.55
    c0 = COLS // 2 - len(TYPED) // 2
    col = (215, 200, 255)
    if t < 0.3:
        if blink:
            out.append(("_", COLS // 2, row, col))
    elif t < 1.0:
        n = int((t - 0.3) / 0.6 * len(TYPED)) + 1
        for i, c in enumerate(TYPED[:n] + "_"):
            out.append((c, c0 + i, row, col))
    elif t < 1.4:
        f = 1 - (t - 1.0) / 0.4
        for i, c in enumerate(TYPED):
            if gen.random() < 0.6:
                c = GLITCH[gen.integers(len(GLITCH))]
            if gen.random() < f:
                v = int(255 * f)
                out.append((c, c0 + i, row, (int(v * 0.75), int(v * 0.6), v)))
    elif t > 12.3 and blink:
        out.append(("_", COLS // 2, row, col))
    return out

glyph_cache = {}

def glyph(c, rgb):
    key = (c, rgb)
    s = glyph_cache.get(key)
    if s is None:
        s = glyph_cache[key] = font.render(c, True, rgb)
    return s

def draw(t, gen):
    screen.fill((0, 0, 0))
    blits = []
    chars, col, filled = make(t)
    state = t - TR
    vis = filled & (state >= 0)
    glitch = vis & (state < SETTLE)
    age = t - DLY
    moving = vis & (age > 0)
    still = vis & ~moving
    cq = (np.clip(col, 0, 1) * 255 // 10 * 10).astype(int)
    for rr, cc in zip(*(a.tolist() for a in np.nonzero(still))):
        rgb = tuple(cq[rr, cc].tolist())
        if glitch[rr, cc]:
            c = GLITCH[gen.integers(len(GLITCH))]
            rgb = (min(255, rgb[0] // 2 + 140), min(255, rgb[1] // 2 + 120), min(255, rgb[2] // 2 + 170))
        else:
            c = str(chars[rr, cc])
        if c == " " or rgb == (0, 0, 0):
            continue
        blits.append((glyph(c, rgb), (cc * cw, rr * ch)))

    if moving.any():
        rr, cc = np.nonzero(moving)
        a = age[rr, cc]
        px = cc * cw + np.sin(a * 3 + PH[rr, cc]) * (4 + 12 * R3[rr, cc])
        py = rr * ch - a * a * (60 + 160 * R2[rr, cc])
        f = 1 - ss(0.4, 1.3, a)
        cm = (np.clip(col[rr, cc] * f[:, None], 0, 1) * 255 // 10 * 10).astype(int)
        for i in range(len(rr)):
            if f[i] < 0.08 or py[i] < -10:
                continue
            rgb = tuple(cm[i].tolist())
            if rgb != (0, 0, 0):
                blits.append((glyph(LETTERS[(rr[i] * 7 + cc[i]) % len(LETTERS)], rgb), (int(px[i]), int(py[i]))))

    kd = float(ss(2.2, 3.4, t)) * (1 - float(ss(T_END + 0.5, T_END + 1.8, t)))
    if kd > 0:
        for i in range(ND):
            px = (D_P[i, 0] * W + 12 * math.sin(t * 0.8 + D_PH[i])) % W
            py = (D_P[i, 1] * H - D_V[i] * t) % H
            v = int(150 * kd * (0.4 + 0.6 * math.sin(t * 1.3 + D_PH[i]) ** 2)) // 10 * 10
            if v > 0:
                blits.append((glyph("." if i % 3 else "+", (min(255, v + 30), v, min(255, v + 70))), (int(px), int(py))))

    for c, cc, rr, rgb in text_layer(t, gen):
        blits.append((glyph(c, rgb), (cc * cw, rr * ch)))
    screen.blits(blits, doreturn=False)
    for div in (5, 18):
        small = pygame.transform.smoothscale(screen, (W // div, H // div))
        screen.blit(pygame.transform.smoothscale(small, (W, H)), (0, 0), special_flags=pygame.BLEND_ADD)

def main():
    gen = np.random.default_rng(5)
    start = time.perf_counter()
    frame = 0
    clock = pygame.time.Clock()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                start = time.perf_counter()
        t = frame / FPS_RECORD if RECORD else (time.perf_counter() - start) % DURATION
        draw(t, gen)
        pygame.display.flip()
        if RECORD:
            pygame.image.save(screen, f"{OUT_DIR}/f_{frame:04d}.png")
            if frame + 1 >= int(DURATION * FPS_RECORD):
                pygame.quit()
                return
        else:
            clock.tick(60)
        frame += 1

if __name__ == "__main__":
    main()
