"""Generate the README header banner (figures/banner.png).

Abstract data-art: complaint vocabulary drifts left to right toward a
threshold; specific high-risk words are held back (blue), vague words pass
through, some tinted red to suggest being released when they should not be.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "banner.png"

W, H, DPI = 16.0, 4.0, 100
BG = "#f6f8fb"
GREY = "#6b7280"
RED = "#c0504d"
BLUE = "#4a6fa5"
X_LINE = 9.6

rng = np.random.default_rng(7)

CLOUD = ["pain", "chest", "fever", "cough", "vomiting", "abd", "rash", "fall",
         "dizzy", "syncope", "swelling", "injury", "headache", "fatigue",
         "sob", "palpitations", "lethargy", "flank", "wound", "eval",
         "numbness", "weakness", "nausea", "back", "leg", "arm", "chills",
         "confusion", "seizure", "bleeding", "altered", "dysuria", "cp",
         "neck", "hip", "eye", "laceration", "anxiety", "malaise", "knee",
         "shoulder", "throat", "abdominal", "diarrhea", "ams", "uti"]
CAUGHT = ["ich", "sah", "cva", "hypotension", "droop", "overdose", "dyspnea",
          "stemi", "sepsis", "aphasia", "hematemesis", "stridor"]
PASSED = ["pain", "dizziness", "headache", "back", "leg", "weakness", "fall",
          "nausea", "fatigue", "arm", "abd", "malaise", "cough", "neck"]
RED_PASSED = {"dizziness", "headache", "weakness", "fall", "nausea"}

placed = []  # bounding boxes (x0, y0, x1, y1) in inches


def bbox(x, y, word, size):
    w = len(word) * size * 0.60 / 72 + 0.08
    h = size * 1.15 / 72 + 0.06
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def free(b):
    return all(b[2] < p[0] or b[0] > p[2] or b[3] < p[1] or b[1] > p[3]
               for p in placed)


def place(word, xr, yr, size, tries=400, ysampler=None):
    for _ in range(tries):
        x = rng.uniform(*xr)
        y = ysampler() if ysampler else rng.uniform(*yr)
        b = bbox(x, y, word, size)
        if b[0] > xr[0] - 0.4 and b[2] < xr[1] + 0.4 and b[1] > 0.35 \
                and b[3] < H - 0.35 and free(b):
            placed.append(b)
            return x, y
    return None


fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
ax.set_facecolor(BG)

# quiet dot grid
gx, gy = np.meshgrid(np.arange(0.4, W, 0.4), np.arange(0.4, H, 0.4))
ax.scatter(gx, gy, s=1.2, c="#d5dbe5", lw=0, zorder=0)

# faint flow curves
xs = np.linspace(0.3, W - 0.3, 400)
for i in range(14):
    y0 = rng.uniform(0.7, H - 0.7)
    amp = rng.uniform(0.05, 0.18)
    ph = rng.uniform(0, 2 * np.pi)
    ys = y0 + amp * np.sin(xs / rng.uniform(1.6, 3.0) + ph)
    fade = np.clip(np.minimum(xs - 0.3, W - 0.3 - xs) / 2.5, 0, 1)
    for j in range(0, len(xs) - 20, 20):
        ax.plot(xs[j:j + 21], ys[j:j + 21], color="#9aa5b5", lw=0.7,
                alpha=0.16 * fade[j + 10], zorder=1, solid_capstyle="round")

# threshold membrane plus fainter stage echoes
yy = np.linspace(0.45, H - 0.45, 200)
bend = 0.06 * np.sin((yy - 0.45) / (H - 0.9) * np.pi)
for dx, a, lw in [(-0.55, 0.18, 0.9), (-0.28, 0.3, 0.9), (0.0, 0.95, 1.8)]:
    ax.plot(X_LINE + dx + bend, yy, color=RED, lw=lw, alpha=a, zorder=3,
            solid_capstyle="round")
# reserve the line corridor
placed.append((X_LINE - 0.15, 0, X_LINE + 0.25, H))


def draw(word, x, y, size, color, alpha, weight="normal"):
    ax.text(x, y, word, ha="center", va="center", fontsize=size,
            color=color, alpha=alpha, family="DejaVu Sans",
            fontweight=weight, zorder=4)


# caught cluster (blue), hugging the line
for w in CAUGHT:
    size = rng.uniform(9, 13)
    pos = place(w, (7.75, 8.85), None, size,
                ysampler=lambda: np.clip(rng.normal(H / 2, 0.75), 0.6, H - 0.6))
    if pos:
        draw(w, *pos, size, BLUE, rng.uniform(0.75, 0.95), "bold"
             if size > 11.5 else "normal")
        # short motion streak behind
        x1 = bbox(*pos, w, size)[0] - 0.05
        ax.plot([x1 - 0.7, x1], [pos[1]] * 2, color=BLUE, lw=0.6, alpha=0.12, zorder=2)

# drifting cloud (grey), density fading toward the left edge
for w in CLOUD[:36]:
    size = rng.uniform(8, 12)
    pos = place(w, (1.4, 7.2), None, size,
                ysampler=lambda: np.clip(rng.normal(H / 2, 0.85), 0.5, H - 0.5))
    if pos:
        a = 0.2 + 0.5 * (pos[0] - 1.4) / 5.8 * rng.uniform(0.6, 1.0)
        draw(w, *pos, size, GREY, a)

# passed tokens on the right
for w in PASSED:
    size = rng.uniform(9, 12.5)
    pos = place(w, (10.5, 14.4), None, size,
                ysampler=lambda: np.clip(rng.normal(H / 2, 0.8), 0.6, H - 0.6))
    if pos:
        red = w in RED_PASSED
        fade = 1 - 0.35 * (pos[0] - 10.5) / 3.9
        draw(w, *pos, size, RED if red else GREY,
             (0.95 if red else 0.5) * fade)
        x1 = bbox(*pos, w, size)[0] - 0.05
        ax.plot([x1 - 0.8, x1], [pos[1]] * 2, color=RED if red else GREY,
                lw=0.6, alpha=0.14, zorder=2)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=DPI, facecolor=BG)
print(OUT)
