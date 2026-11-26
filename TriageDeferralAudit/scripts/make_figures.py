"""Figures (CPU): F1 subgroup miss rates with bootstrap CIs; F2 equity-efficiency frontier of language-defined groups; F3 probes (3 seeds)."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seqtriage import audit, conformal as C  # noqa: E402
FIG, O, D = ROOT / "figures", ROOT / "outputs", ROOT / "data/processed"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = {"GBM": "#4C72B0", "Bio_ClinicalBERT": "#C44E52"}
ALPHA, flat, B = 0.05, np.ones(4), 300
p3, p4, A = audit.context(); SC = audit.staged_scores(); rng = np.random.default_rng(0)
SC = {k: v for k, v in SC.items() if k in COL}

# ---- F1
groups = [("arrival", "WALK IN", "Walk-in"), ("arrival", "AMBULANCE", "Ambulance"), ("age band", "<40", "Age <40"), ("age band", "80+", "Age 80+"),
          ("sex", "Female", "Female"), ("sex", "Male", "Male"), ("specificity", audit.SPEC_GROUPS[0], "Complaint names\nhigh-risk term"),
          ("specificity", "3+ words, no named term", "3+ words,\nno named term"), ("specificity", "2 words", "2 words"), ("specificity", "1 word / empty", "1 word / empty")]
res = {}
for name, (Sc, yc, S4, y4) in SC.items():
    m, n = C.trajectory_stat(S4, flat), len(y4); acc = {g[:2]: [] for g in groups}
    for _ in range(B):
        idx = rng.integers(0, n, n); mb, yb = m[idx], y4[idx]; h = rng.random(n) < 0.5
        lam = C.calibrate_threshold(mb[h & (yb == 1)], ALPHA)
        for a, g, _l in groups:
            e = ~h & (A[a][idx] == g) & (yb == 1)
            acc[(a, g)].append((mb[e] <= lam).mean() if e.sum() else np.nan)
    res[name] = {k: (np.nanmean(v), np.nanquantile(v, .025), np.nanquantile(v, .975)) for k, v in acc.items()}
fig, ax = plt.subplots(figsize=(10, 3.8)); x = np.arange(len(groups)); w = .38
for i, name in enumerate(SC):
    mu = np.array([res[name][g[:2]][0] for g in groups]); lo = np.array([res[name][g[:2]][1] for g in groups]); hi = np.array([res[name][g[:2]][2] for g in groups])
    ax.bar(x + (i - .5) * w, mu * 100, w, yerr=[(mu - lo) * 100, (hi - mu) * 100], color=COL[name], label=name, capsize=2, error_kw={"lw": .8})
ax.axhline(5, ls="--", c="k", lw=.8); ax.text(2.5, 6.2, "target 5%", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([g[2] for g in groups], fontsize=7); ax.set_ylabel("critical patients released (%)"); ax.legend(frameon=False)
ax.set_title("One global threshold: miss rate by subgroup (2017-19, 95% bootstrap CI)"); fig.tight_layout(); fig.savefig(FIG / "fig1_subgroup_miss.png"); plt.close(fig)

# ---- F2 frontier
sp = A["specificity"]
parts = {"global": np.zeros(len(sp), int), "arrival mode": pd.factorize(A["arrival"])[0], "complaint specificity": pd.factorize(sp)[0]}
gap_defs = [(A["arrival"] == "WALK IN", A["arrival"] == "AMBULANCE"), (A["age band"] == "<40", A["age band"] == "80+"), (A["specificity"] == "2 words", A["specificity"] == audit.SPEC_GROUPS[0])]
fig, ax = plt.subplots(figsize=(5.6, 3.8)); mk = {"global": "o", "arrival mode": "s", "complaint specificity": "^"}
rng2 = np.random.default_rng(0)
for name, (Sc, yc, S4, y4) in SC.items():
    m = C.trajectory_stat(S4, flat); halves = [rng2.random(len(y4)) < .5 for _ in range(60)]
    for pn, g in parts.items():
        pts = []
        for tau in (0, .25, .5, .75, 1):
            gaps, rel = [], []
            for h in halves:
                la = C.calibrate_threshold(m[h & (y4 == 1)], ALPHA); ng = g.max() + 1
                lg = np.array([C.calibrate_threshold(m[h & (y4 == 1) & (g == k)], ALPHA) if (h & (y4 == 1) & (g == k)).sum() >= 40 else la for k in range(ng)])
                r = m <= ((1 - tau) * la + tau * lg)[g]; ev = ~h
                gaps.append(sum(abs(r[ev & a & (y4 == 1)].mean() - r[ev & b & (y4 == 1)].mean()) for a, b in gap_defs)); rel.append(r[ev & (y4 == 0)].mean())
            pts.append((np.mean(rel) * 100, np.mean(gaps)))
        if pn == "global": pts = pts[:1]
        ax.plot(*zip(*pts), marker=mk[pn], color=COL[name], ls="-" if name == "GBM" else "--", ms=5, lw=1, label=f"{name} / {pn}" if pn != "global" else None)
        if pn == "global": ax.scatter(*pts[0], marker="o", color=COL[name], s=40, zorder=3, label=f"{name} / global")
ax.set_xlabel("non-critical patients released (%) = efficiency"); ax.set_ylabel("sum of three miss-rate gaps (lower = fairer)")
ax.set_title("Equity-efficiency frontier (tau 0 to 1 along each line)"); ax.legend(frameon=False, fontsize=6.5); fig.tight_layout(); fig.savefig(FIG / "fig2_frontier.png"); plt.close(fig)

# ---- F3 probes (Bio_ClinicalBERT, 3 seeds)
import importlib.util, io, contextlib
spec = importlib.util.spec_from_file_location("ps", ROOT / "scripts/probe_seeds.py"); ps = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(ps)
R = list(ps.runs.values()); mean = lambda k: np.mean([r[k] for r in R]); sd = lambda k: np.std([r[k] for r in R], ddof=1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2))
st = [1, 2, 3]; a1.bar(np.array(st) - .2, [mean(f"cf{s}|dbad") for s in st], .4, yerr=[sd(f"cf{s}|dbad") for s in st], color="#C44E52", label="abnormal vitals")
a1.bar(np.array(st) + .2, [mean(f"cf{s}|dgood") for s in st], .4, yerr=[sd(f"cf{s}|dgood") for s in st], color="#4C72B0", label="normal vitals")
a1.axhline(0, c="k", lw=.6); a1.set_xticks(st); a1.set_xticklabels(["S1", "S2", "S3"]); a1.set_ylabel("mean change in logit"); a1.set_title("Evidence asymmetry"); a1.legend(frameon=False)
ks = ps.KINDS; a2.bar(range(len(ks)), [mean(f"{k}|miss") * 100 for k in ks], yerr=[sd(f"{k}|miss") * 100 for k in ks], color="#8172B2")
a2.set_xticks(range(len(ks))); a2.set_xticklabels(ks, rotation=30, ha="right"); a2.set_ylabel("critical released (%)"); a2.set_title("Wording edits, threshold fixed on clean text"); a2.set_ylim(0, 8)
fig.suptitle("Bio_ClinicalBERT, staged, 3 seeds (mean +- sd)", fontsize=9); fig.tight_layout(); fig.savefig(FIG / "fig3_probes.png"); plt.close(fig)
print("figures written")
