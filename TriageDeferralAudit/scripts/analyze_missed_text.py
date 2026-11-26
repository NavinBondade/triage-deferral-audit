"""Language analysis of safety failures: which chief-complaint words go with critical patients the rule RELEASES (misses)?

GBM scores, 2017-19, one global threshold calibrated on a random half of the critical cases (alpha=0.05), analysed on the
other half. Weighted log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008): positive = more
typical of MISSED critical patients, negative = more typical of CAUGHT critical patients.
Also lists complaints with the highest miss rates. Light CPU only.
"""
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import conformal as C  # noqa: E402

ALPHA = 0.05
df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
S4, y4 = F["B"]["p4"]
p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)
assert (p4.critical.to_numpy() == y4).all()
m4 = C.trajectory_stat(S4, np.ones(4))
rng = np.random.default_rng(0)
half = rng.random(len(y4)) < 0.5
lam = C.calibrate_threshold(m4[half & (y4 == 1)], ALPHA)
p4["missed"] = (m4 <= lam)
p4["age_band"] = pd.cut(p4["age"], [0, 40, 65, 80, 200], right=False, labels=["<40", "40-64", "65-79", "80+"]).astype(str)
ev = p4[~half & (p4.critical == 1)].copy()
ev["text"] = ev["chiefcomplaint"].fillna("").str.lower()
tokens = lambda s: re.findall(r"[a-z]{3,}", s)
background = Counter(t for s in p4.loc[p4.critical == 1, "chiefcomplaint"].fillna("").str.lower() for t in tokens(s))


def log_odds(df_a, df_b, top=12, min_count=8):
    ca = Counter(t for s in df_a["text"] for t in tokens(s)); cb = Counter(t for s in df_b["text"] for t in tokens(s))
    a0 = 0.5 * sum(background.values()) / len(background) * 0 + 1.0
    prior = {t: background[t] * 0.1 + 0.01 for t in set(ca) | set(cb)}
    A, B, P = sum(ca.values()), sum(cb.values()), sum(prior.values())
    rows = []
    for t in prior:
        if ca[t] + cb[t] < min_count:
            continue
        la = np.log((ca[t] + prior[t]) / (A + P - ca[t] - prior[t])); lb = np.log((cb[t] + prior[t]) / (B + P - cb[t] - prior[t]))
        var = 1 / (ca[t] + prior[t]) + 1 / (cb[t] + prior[t])
        rows.append((t, (la - lb) / np.sqrt(var), ca[t], cb[t]))
    rows.sort(key=lambda r: r[1])
    fmt = lambda rs: ", ".join(f"{t}({a}/{b})" for t, _, a, b in rs)
    return fmt(rows[::-1][:top]), fmt(rows[:top])


print(f"threshold lambda={lam:.4f}; evaluation half: {len(ev)} critical patients, {int(ev.missed.sum())} missed ({ev.missed.mean():.1%})\n")
for name, mask in [("ALL critical", np.ones(len(ev), bool)), ("WALK-IN critical", (ev.arrival_transport == "WALK IN").to_numpy()),
                   ("UNDER-40 critical", (ev.age_band == "<40").to_numpy())]:
    sub = ev[mask]
    miss, caught = sub[sub.missed], sub[~sub.missed]
    up, down = log_odds(miss, caught)
    print(f"=== {name}: {len(miss)} missed vs {len(caught)} caught (miss rate {len(miss)/len(sub):.1%})")
    print("  words typical of MISSED  (count missed/caught):", up)
    print("  words typical of CAUGHT :", down, "\n")

ev["first"] = ev["text"].str.split(",").str[0].str.strip()
g = ev.groupby("first").agg(n=("missed", "size"), miss_rate=("missed", "mean")).query("n >= 15").sort_values("miss_rate", ascending=False)
print("Complaints (first listed) with >=15 critical cases, highest miss rate:")
print(g.head(12).round(2).to_string())
print("\nlowest miss rate:")
print(g.tail(6).round(2).to_string())
