"""Regenerate the result figures from the committed reports in results/.

No patient data is needed: every plotted number is parsed from the text/JSON
reports in results/ and printed so it can be checked against them.
Requires matplotlib and numpy.
"""
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

RED, BLUE, GREY, DARK = "#c0504d", "#4a6fa5", "#8c8c8c", "#4d4d4d"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": DARK, "axes.labelcolor": "#222222",
    "xtick.color": DARK, "ytick.color": DARK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
})
MODELS = ["GBM", "Bio_ClinicalBERT"]
MCOL = {"GBM": DARK, "Bio_ClinicalBERT": BLUE}
NUM = r"([-+]?\d*\.\d+|[-+]?\d+)"


def read(name):
    return (RES / name).read_text(encoding="utf-8")


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"  -> wrote figures/{name}")


def model_sections(text, names=MODELS):
    """Split a report into blocks headed by a line that is exactly a model name."""
    out, cur = {}, None
    for line in text.splitlines():
        s = line.strip()
        if s in names:
            cur = s
            out[cur] = []
        elif cur:
            out[cur].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def mlabel(m):
    return m + (" (seed 0)" if m == "Bio_ClinicalBERT" else "")


# ------------------------------------------------------------------ parsers
def parse_hardening2():
    sec = model_sections(read("hardening2_report.txt"))
    sub, ors = {}, {}
    for m, t in sec.items():
        sub[m], ors[m] = {}, {}
        for g in re.finditer(r"^\s+(arrival|age band|sex|specificity)\s+(.+?)\s+" + NUM + r" \[" + NUM + ", " + NUM + r"\]\s*$", t, re.M):
            sub[m][(g.group(1), g.group(2).strip())] = tuple(float(g.group(i)) for i in (3, 4, 5))
        for g in re.finditer(r"^\s+(.+?)\s+OR\s+" + NUM + r"\s+CI \[" + NUM + ", " + NUM + r"\]", t, re.M):
            ors[m][g.group(1).strip()] = tuple(float(g.group(i)) for i in (2, 3, 4))
    return sub, ors


def parse_review_fixes():
    """Complaint-specificity miss rates with the term list WITHOUT transfer/code (point estimates)."""
    t = read("review_fixes_report.txt")
    out = {}
    for m in MODELS:
        blk = re.search(re.escape(m) + r": miss by specificity.*?WITHOUT transfer/code: (.*?)$", t, re.S | re.M).group(1)
        d = {}
        for g in re.finditer(r"([^;:]+?): " + NUM + r" \(n_crit (\d+)\)", blk):
            name = g.group(1).strip()
            name = "named" if name.startswith("named") else name
            d[name] = (float(g.group(2)), int(g.group(3)))
        out[m] = d
    return out


def pm(s):
    a, b = s.split("+-")
    return float(a), float(b)


def parse_probe_seeds():
    t = read("probe_seeds_report.txt")
    ev = {}
    for g in re.finditer(r"stage (\d): .*?dlogit\(bad\) (\S+)\s+dlogit\(good\) (\S+)", t):
        ev[int(g.group(1))] = (pm(g.group(2)), pm(g.group(3)))
    rob = {}
    for g in re.finditer(r"^\s+(clean|upper|abbr_expand|abbr_contract|typo|reorder)\s+(\S+)\s+(\S+)\s+(\S+)", t, re.M):
        rob[g.group(1)] = pm(g.group(3))
    return ev, rob


def parse_probe_gbm():
    t = read("probe_report.txt")
    blk = t.split("GBM:  variant")[1].split("biobert:")[0]
    return {g.group(1): float(g.group(3)) for g in
            re.finditer(r"^\s+(clean|upper|abbr_expand|abbr_contract|typo|reorder)\s+" + NUM + r"\s+" + NUM, blk, re.M)}


def parse_language_groups():
    t = read("language_groups_report.txt")
    out = {}
    for i, m in enumerate(MODELS):
        blk = t.split(m + ": columns")[1]
        if i + 1 < len(MODELS):
            blk = blk.split(MODELS[i + 1] + ": columns")[0]
        rows = {}
        for g in re.finditer(r"^(.+?)\s+(0\.0|0\.5|1\.0)\s+" + r"\s+".join([NUM] * 6) + r"\s*$", blk, re.M):
            rows.setdefault(g.group(1).strip(), []).append((float(g.group(2)), float(g.group(7)), float(g.group(8))))
        out[m] = rows
    return out


def parse_pac():
    t = read("pac_report.txt")
    out = {}
    for blk in re.split(r"=== alpha=", t)[1:]:
        a = float(blk.split()[0])
        d = {}
        st = re.search(r"static 2014-16, standard conformal\s+" + NUM + r".*?" + NUM + r"\s*$", blk, re.M)
        d["static"] = (float(st.group(1)), float(st.group(2)))
        for g in re.finditer(r"recent m=(\d+), (standard|pac)\s+" + r"\s+".join([NUM] * 4), blk):
            d[(int(g.group(1)), g.group(2))] = tuple(float(g.group(i)) for i in (3, 4, 5, 6))
        out[a] = d
    return out


def parse_attribution():
    t = read("attribution_report.txt")
    rho = float(re.search(r"rho=" + NUM, t).group(1))
    up = t.split("RAISE risk")[1].split("LOWER risk")[0]
    lo = t.split("LOWER risk")[1].split("generic symptom words:")[0]
    gen = t.split("generic symptom words:")[1]
    rx = r"^\s+([a-z]+)\s+" + NUM + r"\s+n=(\d+)"

    def f(s):
        return [(g.group(1), float(g.group(2))) for g in re.finditer(rx, s, re.M)]
    return rho, f(up), f(lo), {w for w, _ in f(gen)}


# ------------------------------------------------------------------ figure 1
def fig1():
    print("\n[fig1_subgroup_miss] hardening2_report.txt (arrival/age/sex) + review_fixes_report.txt (complaint groups)")
    h2, _ = parse_hardening2()
    rf = parse_review_fixes()
    boot = [("arrival", "WALK IN", "Walk-in"), ("arrival", "AMBULANCE", "Ambulance"),
            ("age band", "<40", "Age <40"), ("age band", "80+", "Age 80+"),
            ("sex", "Female", "Female"), ("sex", "Male", "Male")]
    comp = [("named", "Names\nhigh-risk\nterm*"), ("3+ words, no named term", "3+ words,\nno term*"),
            ("2 words", "2 words*"), ("1 word / empty", "1 word /\nempty*")]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    nb = len(boot)
    x = np.arange(nb + len(comp)).astype(float)
    x[nb:] += .4  # small visual break before the complaint groups
    w = .38
    for i, m in enumerate(MODELS):
        v = np.array([h2[m][k[:2]] for k in boot]) * 100
        for k, r in zip(boot, v):
            print(f"  {m:17s} {k[2]:12s} {r[0] / 100:.3f} [{r[1] / 100:.3f}, {r[2] / 100:.3f}]  (hardening2)")
        ax.bar(x[:nb] + (i - .5) * w, v[:, 0], w, color=MCOL[m], label=mlabel(m), zorder=2,
               yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=2.5, error_kw={"lw": .9, "ecolor": "#222222"})
        c = [rf[m][k][0] * 100 for k, _ in comp]
        for (k, _), val in zip(comp, c):
            print(f"  {m:17s} {k:24s} {val / 100:.3f}  n_crit {rf[m][k][1]}  (review_fixes, without transfer/code)")
        ax.bar(x[nb:] + (i - .5) * w, c, w, color="white", edgecolor=MCOL[m], hatch="///", lw=1.1, zorder=2)
        ax.plot(x[nb:] + (i - .5) * w, c, "o" if i == 0 else "s", c=MCOL[m], ms=5, ls="none", zorder=3)
    ax.axvline((x[nb - 1] + x[nb]) / 2, c="#bbbbbb", lw=.8)
    ax.axhline(5, ls="--", c=RED, lw=1.1, zorder=3, label="5% target")
    ax.set_xticks(x); ax.set_xticklabels([g[2] for g in boot] + [g[1] for g in comp])
    ax.set_xlim(-.6, x[-1] + .6)
    ax.set_ylabel("critical patients released (%)")
    ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.text(.01, .015, "* complaint groups: term list without 'transfer'/'code'; point estimate over 100 half splits, "
             "no interval.  Other groups: 95% bootstrap interval.", fontsize=8.5, color=DARK)
    fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, "fig1_subgroup_miss.png")


# ------------------------------------------------------------------ figure 3
def fig3():
    print("\n[fig3_probes] probe_seeds_report.txt + probe_report.txt (GBM line)")
    ev, rob = parse_probe_seeds()
    gbm = parse_probe_gbm()
    for s, v in ev.items():
        print(f"  stage {s}: dlogit(bad) {v[0]}, dlogit(good) {v[1]}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
    st = np.array(sorted(ev)); w = .36
    bad = np.array([ev[s][0] for s in st]); good = np.array([ev[s][1] for s in st])
    a1.bar(st - w / 2, bad[:, 0], w, yerr=bad[:, 1], color=RED, capsize=2.5, label="abnormal vitals", zorder=2)
    a1.bar(st + w / 2, good[:, 0], w, yerr=good[:, 1], color=GREY, capsize=2.5, label="normal vitals", zorder=2)
    for s, b, g in zip(st, bad[:, 0], good[:, 0]):
        a1.text(s - w / 2, b + .3, f"{b:+.2f}", ha="center", fontsize=9)
        a1.text(s + w / 2, g - .2, f"{g:+.2f}", ha="center", va="top", fontsize=9)
    a1.axhline(0, c=DARK, lw=.8)
    a1.set_xticks(st); a1.set_xticklabels([f"stage {s}" for s in st])
    a1.set_ylabel("change in logit (newest stage)"); a1.set_ylim(-1.6, 7.6)
    a1.yaxis.grid(True); a1.set_axisbelow(True)
    a1.legend(frameon=False, loc="upper right")
    a1.text(-.2, 1.02, "A", transform=a1.transAxes, fontsize=12, fontweight="bold")

    keys = ["clean", "upper", "abbr_expand", "abbr_contract", "typo", "reorder"]
    labs = ["clean", "upper-case", "abbr.\nexpanded", "abbr.\ncontracted", "typos", "reordered"]
    for k in keys:
        print(f"  {k:14s} Bio_ClinicalBERT miss {rob[k][0]:.3f} +- {rob[k][1]:.3f} | GBM {gbm[k]:.3f}")
    xs = np.arange(len(keys))
    mu = np.array([rob[k][0] for k in keys]) * 100; sd = np.array([rob[k][1] for k in keys]) * 100
    a2.bar(xs, mu, .6, yerr=sd, capsize=2.5, color=[GREY] + [BLUE] * 5, zorder=2)
    for xi, v in zip(xs, mu):
        a2.text(xi, v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
    a2.plot(xs, [gbm[k] * 100 for k in keys], ls="--", c=GREY, lw=1, marker="o", ms=3, label="GBM", zorder=3)
    a2.axhline(5, ls=":", c=RED, lw=1.1)
    a2.set_xticks(xs); a2.set_xticklabels(labs)
    a2.set_ylabel("critical patients released (%)"); a2.set_ylim(0, 9.8)
    a2.yaxis.grid(True); a2.set_axisbelow(True)
    a2.legend(handles=[Patch(color=BLUE, label="Bio_ClinicalBERT (3 seeds)"),
                       Line2D([], [], ls="--", c=GREY, marker="o", ms=3, label="GBM"),
                       Line2D([], [], ls=":", c=RED, label="5% target")],
              frameon=False, loc="upper left", ncol=3, fontsize=9)
    a2.text(-.12, 1.02, "B", transform=a2.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_probes.png")


# ------------------------------------------------------------------ figure 2
def fig2():
    print("\n[fig2_frontier] language_groups_report.txt")
    lg = parse_language_groups()
    parts = [("arrival", "arrival mode", BLUE, "-", "o"),
             ("specificity", "specificity (hand-listed)", RED, "-", "s"),
             ("specificity (learned vocab)", "specificity (learned vocab.)", RED, "--", "D"),
             ("S0 risk quintiles (model score)", "S0 risk quintiles", DARK, "-", "^"),
             ("word count", "word count", GREY, "-", "v"),
             ("text clusters k=8", "text clusters (k=8)", GREY, ":", "P")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True)
    for ax, m in zip(axes, MODELS):
        rows = lg[m]
        g0 = rows["arrival"][0]
        print(f"  {m} global threshold (tau=0): sum gaps {g0[1]:.3f}, released {g0[2]:.3f}")
        for key, lab, c, ls, mk in parts:
            r = sorted(rows[key])
            print(f"  {m:17s} {lab:30s} " + "  ".join(f"tau={t}: {s:.3f}/{rl:.3f}" for t, s, rl in r))
            ax.plot([p[2] for p in r], [p[1] for p in r], ls=ls, c=c, marker=mk, ms=4.5, lw=1.4, label=lab)
        ax.plot(g0[2], g0[1], "o", ms=12, mfc="none", mec="#222222", mew=1.3, zorder=5)
        ax.annotate("global threshold\n(tau = 0)", (g0[2], g0[1]), xytext=(12, 6),
                    textcoords="offset points", ha="left", fontsize=9)
        ax.set_xlabel("non-critical patients released")
        ax.text(.02, .97, m, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        ax.grid(True); ax.set_axisbelow(True)
        ax.set_xlim(.35, .74)
    axes[0].set_ylim(0, .85)
    axes[0].set_ylabel("sum of three subgroup gaps")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(.5, 0))
    fig.tight_layout(rect=(0, .13, 1, 1))
    save(fig, "fig2_frontier.png")


# ------------------------------------------------------------------ drift
def fig_drift():
    print("\n[fig_drift] pac_report.txt (alpha=0.05)")
    d = parse_pac()[0.05]
    ms = [100, 250, 500, 1000]
    for m in ms:
        print(f"  m={m}: standard {d[(m, 'standard')]} | pac {d[(m, 'pac')]}  (mean, p95, P(>alpha), released)")
    print(f"  static 2014-16 standard: miss {d['static'][0]}, released {d['static'][1]}")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.0))
    x = np.arange(len(ms))
    std = np.array([d[(m, "standard")] for m in ms]); pac = np.array([d[(m, "pac")] for m in ms])
    for ax, j in ((a1, 0), (a2, 3)):
        ax.plot(x, std[:, j] * 100, "-o", c=BLUE, ms=5, label="standard conformal")
        ax.plot(x, pac[:, j] * 100, "-s", c=RED, ms=5, label="PAC (delta = 0.1)")
        ax.set_xticks(x); ax.set_xticklabels([str(m) for m in ms])
        ax.set_xlabel("recent critical cases used, m")
        ax.yaxis.grid(True); ax.set_axisbelow(True); ax.set_xlim(-.4, 3.4)
    a1.axhline(5, ls="--", c=DARK, lw=1)
    a1.text(3.4, 5.08, "alpha = 5%", ha="right", va="bottom", fontsize=9, color=DARK)
    a1.axhline(d["static"][0] * 100, ls=":", c=GREY, lw=1.2)
    a1.text(-.35, d["static"][0] * 100 + .08, f"static 2014-16 calibration ({d['static'][0] * 100:.1f}%)",
            fontsize=9, color=DARK, va="bottom")
    for xi, v, p in zip(x, pac[:, 0] * 100, pac[:, 2]):
        a1.annotate(f"P(miss>alpha)\n= {p:.2f}", (xi, v), xytext=(0, -9), textcoords="offset points",
                    ha="center", va="top", fontsize=9, color=RED)
    a1.set_ylim(0, 7.4); a1.set_ylabel("critical patients released, mean (%)")
    a1.legend(frameon=False, loc="lower right")
    a2.axhline(d["static"][1] * 100, ls=":", c=GREY, lw=1.2)
    a2.text(3.4, d["static"][1] * 100 + .6, f"static 2014-16 ({d['static'][1] * 100:.1f}%)",
            fontsize=9, color=DARK, ha="right")
    a2.set_ylim(35, 72); a2.set_ylabel("non-critical patients released (%)")
    for ax, lab in ((a1, "A"), (a2, "B")):
        ax.text(-.14, 1.02, lab, transform=ax.transAxes, fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_drift.png")


# ------------------------------------------------------------------ stagewise
def fig_stagewise():
    print("\n[fig_stagewise] baseline_results.json")
    b = json.loads(read("baseline_results.json"))
    al = ["0.05", "0.1"]
    sw = [b[a]["naive_stagewise_later_period"]["miss_rate"] for a in al]
    tr = [b[a]["flat_later_period"]["miss_rate"] for a in al]
    print(f"  stagewise {sw}  trajectory {tr}")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    x, w = np.arange(2), .34
    ax.bar(x - w / 2, np.array(sw) * 100, w, color=GREY, label="stage-by-stage calibration", zorder=2)
    ax.bar(x + w / 2, np.array(tr) * 100, w, color=RED, label="trajectory-level rule", zorder=2)
    for xi, s, t, a in zip(x, sw, tr, al):
        ax.text(xi - w / 2, s * 100 + .3, f"{s * 100:.1f}%", ha="center", fontsize=9)
        ax.text(xi + w / 2, t * 100 + .3, f"{t * 100:.1f}%", ha="center", fontsize=9)
        ax.hlines(float(a) * 100, xi - .42, xi + .42, colors=DARK, linestyles="--", lw=1, zorder=3)
        ax.text(xi - .42, float(a) * 100 + .25, f"target {float(a) * 100:.0f}%", ha="left", va="bottom",
                fontsize=9, color=DARK)
    ax.set_xticks(x); ax.set_xticklabels(["alpha = 0.05", "alpha = 0.10"])
    ax.set_ylabel("critical patients released, 2017-19 (%)"); ax.set_ylim(0, 21)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_stagewise.png")


# ------------------------------------------------------------------ forest
def fig_forest():
    print("\n[fig_forest] hardening2_report.txt (cross-fit OR, nested bootstrap CI)")
    _, ors = parse_hardening2()
    terms = ["walk-in", "age <40", "age 65-79", "age 80+", "female", "no named term"]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    y = np.arange(len(terms))[::-1].astype(float)
    for i, m in enumerate(MODELS):
        off = .17 if i == 0 else -.17
        v = np.array([ors[m][t] for t in terms])
        for t, r in zip(terms, v):
            print(f"  {m:17s} {t:14s} OR {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]")
        ax.errorbar(v[:, 0], y + off, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o" if i == 0 else "s",
                    c=MCOL[m], ms=5, lw=1.2, capsize=2.5, label=mlabel(m))
    ax.axvline(1, c=DARK, lw=.9)
    ax.set_xscale("log")
    ax.set_xticks([.25, .5, 1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlim(.2, 80)
    ax.set_yticks(y); ax.set_yticklabels(terms)
    ax.set_xlabel("adjusted odds ratio that a critical patient is released (log scale)")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_forest.png")


# ------------------------------------------------------------------ attribution
def fig_attribution():
    print("\n[fig_attribution] attribution_report.txt (top/bottom words; per-word LR coefficients are not listed)")
    rho, up, lo, generic = parse_attribution()
    n = 12
    words = (up[:n] + lo[:n][::-1])[::-1]
    for w_, e in words:
        print(f"  {w_:12s} {e:+.2f}")
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    y = np.arange(len(words))
    cols = [BLUE if w_ in generic else (DARK if e > 0 else GREY) for w_, e in words]
    ax.barh(y, [e for _, e in words], .7, color=cols, zorder=2)
    for yi, (w_, e) in zip(y, words):
        ax.text(e + (.03 if e > 0 else -.03), yi, f"{e:+.2f}", va="center", ha="left" if e > 0 else "right", fontsize=9)
    ax.axvline(0, c=DARK, lw=.8)
    ax.set_yticks(y); ax.set_yticklabels([w_ for w_, _ in words])
    ax.set_xlim(-1.55, 1.95)
    ax.set_xlabel("leave-one-word-out effect on Bio_ClinicalBERT logit")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.text(.98, .03, f"Spearman rho vs bag-of-words\nLR coefficient = {rho:.2f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.5)
    ax.legend(handles=[Patch(color=DARK, label="raises risk"), Patch(color=GREY, label="lowers risk"),
                       Patch(color=BLUE, label="generic symptom word")], frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_attribution.png")


if __name__ == "__main__":
    fig1(); fig3(); fig2(); fig_drift(); fig_stagewise(); fig_forest(); fig_attribution()
