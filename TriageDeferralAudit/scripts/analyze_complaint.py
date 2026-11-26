"""Complaint-only (real free text) analysis: what does the language itself add, where does it fail, how robust is it?
1. AUROC at S0 (2017-19)           2. conformal release at S0, alpha=0.05 (recent-label calibration)
3. graded specificity of the complaint vs miss rate (one global threshold) and within-group AUROC
4. robustness to meaning-preserving wording edits (threshold calibrated on CLEAN 2014-16)."""
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import conformal as C  # noqa: E402

O, D, ALPHA = ROOT / "outputs", ROOT / "data/processed", 0.05
KINDS = ["clean", "upper", "abbr_expand", "abbr_contract", "typo", "reorder"]
meta = pd.read_csv(D / "meta_probe.csv.gz")
ym = meta["y"].to_numpy()
df = pd.read_pickle(D / "cohort.pkl")
p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)
F = pickle.load(open(D / "walkforward_scores.pkl", "rb"))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def load(name):
    z = np.load(O / f"complaint_scores_{name}.npz")
    return {k: z[k] for k in z.files}


M = {"demographics only (no text)": [load("demo_gbm")], "bag-of-words LR": [load("bow_lr")], "char n-gram LR": [load("char_lr")]}
for fam, label in (("biobert", "BioBERT, complaint text only"), ("clinicalbert", "Bio_ClinicalBERT, complaint text only")):
    lst = [load(f"{fam}_c{s}") for s in (0, 1, 2) if (O / f"complaint_scores_{fam}_c{s}.npz").exists()]
    if lst:
        M[label] = lst
ref, gp = [], np.load(O / "probe_scores_gbm.npz")
for s in (0, 1, 2):
    if s == 0:
        (Sc, yc), (S4, y4) = F["B"]["cal"], F["B"]["p4"]
        r = dict(S_cal=Sc[:, 0], y_cal=yc, S_p4=S4[:, 0], y_p4=y4, **{f"probe_{k}": gp[k][:, 0] for k in KINDS})
    else:
        z = np.load(O / f"scores_gbm_s{s}.npz")
        r = dict(S_cal=z["S_cal"][:, 0], y_cal=z["y_cal"], S_p4=z["S_p4"][:, 0], y_p4=z["y_p4"])
    ref.append(r)
M["structured GBM at S0 (demographics + words)"] = ref
y4 = M["bag-of-words LR"][0]["y_p4"]
ms = lambda x: f"{np.mean(x):.4f}" + (f"+-{np.std(x, ddof=1):.4f}" if len(x) > 1 else "       ")

print("=" * 110 + "\n1. AUROC AT S0 (2017-19), mean +- sd over training seeds where available\n" + "=" * 110)
for k, lst in M.items():
    print(f"{k:46s} n={len(lst)}   AUROC {ms([roc_auc_score(r['y_p4'], r['S_p4']) for r in lst])}")

rng = np.random.default_rng(0)
halves = [rng.random(len(y4)) < 0.5 for _ in range(150)]
print("\n" + "=" * 110 + f"\n2. SAFETY AT S0 ONLY (alpha={ALPHA}; recent-label calibration, 150 half/half splits): miss on critical, share of non-critical released\n" + "=" * 110)
for k, lst in M.items():
    mi, re_ = [], []
    for r in lst:
        a, b = [], []
        for h in halves:
            lam = C.calibrate_threshold(r["S_p4"][h & (y4 == 1)], ALPHA)
            a.append((r["S_p4"][~h & (y4 == 1)] <= lam).mean()); b.append((r["S_p4"][~h & (y4 == 0)] <= lam).mean())
        mi.append(np.mean(a)); re_.append(np.mean(b))
    print(f"{k:46s} miss {ms(mi)}   released {ms(re_)}")

NAMED = re.compile(r"\b(?:cva|sah|ich|sdh|arrest|stemi|nstemi|dka|sepsis|stroke|hemorrhage|bleed|gib|overdose|gunshot|stab|seizure|"
                   r"unresponsive|transfer|intubat\w*|hypox\w*|bradycardia|tachycardia|respiratory|code)\b", re.I)
txt = p4["chiefcomplaint"].fillna("").str.lower()
nw = txt.str.findall(r"[a-z]+").str.len().to_numpy()
named = txt.str.contains(NAMED).to_numpy()
grp = np.where(named, "named emergency term", np.where(nw >= 3, "3+ words, no named term", np.where(nw == 2, "2 words", "1 word / empty")))
G = ["named emergency term", "3+ words, no named term", "2 words", "1 word / empty"]
print("\n" + "=" * 110 + "\n3. GRADED SPECIFICITY OF THE COMPLAINT (2017-19)\n" + "=" * 110)
for g in G:
    m = grp == g
    print(f"{g:26s} share of visits {m.mean():.3f}   critical rate {y4[m].mean():.3f}")
print(f"\nmiss rate per group under ONE global threshold (alpha={ALPHA}, recent-label, 100 splits), then within-group AUROC")
print(f"{'model':46s}" + "".join(f"{g[:17]:>19s}" for g in G))
for k, lst in M.items():
    row_m, row_a = [], []
    for g in G:
        sel = grp == g
        vals = []
        for r in lst:
            v = []
            for h in halves[:100]:
                lam = C.calibrate_threshold(r["S_p4"][h & (y4 == 1)], ALPHA)
                e = ~h & sel & (y4 == 1)
                v.append((r["S_p4"][e] <= lam).mean())
            vals.append(np.mean(v))
        row_m.append(np.mean(vals)); row_a.append(np.mean([roc_auc_score(y4[sel], r["S_p4"][sel]) for r in lst]))
    print(f"{k:46s}" + "".join(f"{x:19.3f}" for x in row_m) + "   (miss)")
    print(f"{'':46s}" + "".join(f"{x:19.3f}" for x in row_a) + "   (within-group AUROC)")

print("\n" + "=" * 110 + f"\n4. ROBUSTNESS TO MEANING-PRESERVING WORDING EDITS (threshold calibrated on CLEAN 2014-16 critical cases, alpha={ALPHA})\n" + "=" * 110)
print(f"{'model':46s}{'variant':>15s}{'AUROC':>8s}{'miss':>8s}{'released':>10s}{'mean|dlogit|':>14s}")
for k, lst in M.items():
    if "probe_clean" not in lst[0]:
        continue
    for kind in KINDS:
        au, mi, rl, dl = [], [], [], []
        for r in lst:
            if f"probe_{kind}" not in r:
                continue
            lam = C.calibrate_threshold(r["S_cal"][r["y_cal"] == 1], ALPHA)
            s, c = r[f"probe_{kind}"], r["probe_clean"]
            au.append(roc_auc_score(ym, s)); mi.append((s[ym == 1] <= lam).mean()); rl.append((s[ym == 0] <= lam).mean())
            dl.append(np.mean(np.abs(logit(s) - logit(c))))
        if au:
            print(f"{(k if kind == 'clean' else ''):46s}{kind:>15s}{np.mean(au):8.3f}{np.mean(mi):8.3f}{np.mean(rl):10.3f}{np.mean(dl):14.3f}")
