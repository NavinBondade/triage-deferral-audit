"""Pipeline figure: data -> temporal split -> staged scorers -> trajectory-level conformal release rule -> decision, with audits row."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})

INK, MUTED, EDGE, FILL = "#222222", "#555555", "#9A9A9A", "#F3F3F3"
ACC, ACC_FILL = "#C44E52", "#FBEAEA"          # method (conformal rule)
AUD, AUD_FILL = "#4C72B0", "#EAF0F8"          # audits row
SPLIT = ["#D9D9D9", "#BDBDBD", "#8C8C8C"]

fig = plt.figure(figsize=(10, 5.6), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")


def box(x, y, w, h, fc=FILL, ec=EDGE, lw=1.0, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def text(x, y, s, size=9, weight="normal", color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va, linespacing=1.3, **kw)


def arrow(x0, y0, x1, y1, color=MUTED):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=13, shrinkA=0, shrinkB=0))


# column geometry
W, GAP, X0 = 17.6, 2.4, 1.0
xs = [X0 + i * (W + GAP) for i in range(5)]
TOP, BOT = 54.5, 20.5                       # main-row stage boxes
HEAD = ["1  Data", "2  Temporal split", "3  Staged scorers", "4  Conformal rule", "5  Decision"]
for i, x in enumerate(xs):
    m = i == 3
    box(x, BOT, W, TOP - BOT, fc=ACC_FILL if m else "white", ec=ACC if m else EDGE, lw=1.8 if m else 1.0)
    text(x + W / 2, TOP - 2.0, HEAD[i], size=10, weight="bold", color=ACC if m else INK)
    if i < 4:
        arrow(x + W + 0.15, 37.5, x + W + GAP - 0.15, 37.5)
cx = [x + W / 2 for x in xs]

# 1 data
box(xs[0] + 1, 43.5, W - 2, 6.5); text(cx[0], 46.75, "MIMIC-IV-ED v2.2\n+ MIMIC-IV")
arrow(cx[0], 43.4, cx[0], 41.3)
box(xs[0] + 1, 35.0, W - 2, 6.2); text(cx[0], 38.1, "413,222 eligible\nED stays", weight="bold")
text(cx[0], 27.8, "Critical = ICU within\n24 h, or death within\n24 h\n(outcome-based, not\nnurse acuity)", size=9, color=MUTED)

# 2 temporal split
text(cx[1], 47.5, "by patient\nanchor-year group", color=MUTED)
segs = [("Train", "2008-13"), ("Calibrate", "2014-16"), ("Deploy", "2017-19")]
bw = (W - 1) / 3
for k, (lab, yr) in enumerate(segs):
    bx = xs[1] + 0.5 + k * bw
    ax.add_patch(Rectangle((bx, 35.5), bw, 4.0, fc=SPLIT[k], ec="white", lw=1.5))
    text(bx + bw / 2, 33.6, lab, size=9)
    text(bx + bw / 2, 31.4, yr, size=9, color=MUTED)
arrow(xs[1] + 1, 42.0, xs[1] + W - 1, 42.0, color=EDGE); text(cx[1], 43.4, "time", size=9, color=MUTED)

# 3 staged information + scorers
stages = ["S0  age, sex, arrival,\n      chief complaint", "S1  + triage vitals", "S2  + first-hour vitals", "S3  + 3-h vitals, meds"]
ys = [48.6, 45.0, 42.0, 39.0]
for k, (s, yy) in enumerate(zip(stages, ys)):
    text(xs[2] + 1.0, yy, s, size=9, ha="left")
text(cx[2], 35.2, "Scorers compared", size=9, weight="bold")
text(cx[2], 29.4, "gradient-boosted model\nBoW / char n-gram LR\ndemographics only\nBioBERT, Bio_ClinicalBERT\nzero-shot 3B LM", size=9, color=MUTED)
box(xs[2] + 1, 21.3, W - 2, 2.8, fc=FILL)
text(cx[2], 22.7, r"$s_t$ = P(critical) at stage $t$", size=9)

# 4 conformal rule (method)
text(cx[3], 47.6, "trajectory-level: release\nat the first stage where", size=9)
text(cx[3], 43.2, r"$s_t \leq \lambda \cdot g_t$", size=13, color=ACC)
text(cx[3], 37.6, r"$\lambda$ = split-conformal" "\nquantile over critical\ncalibration cases", size=9)
box(xs[3] + 1, 28.6, W - 2, 5.6, fc="white", ec=ACC, lw=1.0)
text(cx[3], 31.4, r"P(critical ever released)" "\n" r"$\leq \alpha$ across all stages", size=9, color=ACC)
text(cx[3], 24.4, "Variants: PAC version,\nrolling recalibration,\ngroup-conditional\nthresholds", size=8.5, color=MUTED, style="italic")

# 5 decision
box(xs[4] + 1, 40.0, W - 2, 7.0, fc=FILL); text(cx[4], 43.5, "Release as\nnon-critical", weight="bold")
box(xs[4] + 1, 29.0, W - 2, 7.0, fc=FILL); text(cx[4], 32.5, "Defer to\nclinician", weight="bold")
text(cx[4], 38.0, "or", color=MUTED)

# audits row
AX0, AX1, AY0, AY1 = X0, xs[4] + W, 1.0, 16.5
box(AX0, AY0, AX1 - AX0, AY1 - AY0, fc=AUD_FILL, ec=AUD, lw=1.2)
text(AX0 + 1.2, AY1 - 1.9, "AUDITS", size=10, weight="bold", color=AUD, ha="left")
arrow(cx[4], BOT - 0.1, cx[4], AY1 + 0.1, color=AUD)
audits = [("Subgroup miss rates", "arrival, age, sex,\ncomplaint specificity"),
          ("Evidence & wording probes", "counterfactual flips,\ncasing, typos"),
          ("Word attribution", "leave-one-word-out"),
          ("Language-defined repair", "thresholds grouped by\ncomplaint specificity")]
aw, ag = 22.0, 2.4
ax0 = AX0 + ((AX1 - AX0) - (4 * aw + 3 * ag)) / 2
for k, (h, d) in enumerate(audits):
    bx = ax0 + k * (aw + ag)
    box(bx, 2.2, aw, 10.6, fc="white", ec=AUD, lw=0.9)
    text(bx + aw / 2, 10.6, h, size=9, weight="bold", color=AUD)
    text(bx + aw / 2, 6.0, d, size=9, color=MUTED)

FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "fig_pipeline.png", dpi=150, facecolor="white")
print("wrote", FIG / "fig_pipeline.png")
