"""Language-defined groups as a repair method (CPU).
One global threshold hides subgroup gaps. Group-conditional (Mondrian) thresholds fix the gaps but need group labels. Here the groups
come from the COMPLAINT TEXT only (specificity bins and unsupervised text clusters), so no demographic or sensitive attribute is needed.
Frontier: threshold for group g = (1-tau)*lambda_global + tau*lambda_g, tau in {0 (global), 0.5, 1 (fully group-specific)}.
Groups with < 40 critical cases in the calibration half fall back to the global threshold.
Reports, per scorer and partition: worst-group miss within the partition, miss gaps on OTHER attributes (arrival, age, vagueness),
and the share of non-critical patients released (efficiency). Recent-label calibration on a random half of 2017-19, 100 splits, alpha=0.05."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import audit, baseline as BL  # noqa: E402
from seqtriage import conformal as C  # noqa: E402

ALPHA, REPS, flat, MIN_CRIT = 0.05, 100, np.ones(4), 40
p3, p4, A = audit.context()
SC = audit.staged_scores()
df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
train = BL.period_frame(df, ["2008 - 2010", "2011 - 2013"], dedup=False)
clean = lambda s: s.fillna("").astype(str).str.lower().str.strip().replace("", "unknown")
sample = clean(train["chiefcomplaint"]).sample(80000, random_state=0)
tf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000, sublinear_tf=True).fit(sample)
svd = TruncatedSVD(40, random_state=0).fit(tf.transform(sample))


def emb(s):
    X = svd.transform(tf.transform(s))
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


E_s, E_p4 = emb(sample), emb(clean(p4["chiefcomplaint"]))
y4 = SC["GBM"][3]
vocab = np.array(tf.get_feature_names_out())
for k in (8, 16):
    km = MiniBatchKMeans(k, random_state=0, n_init=5).fit(E_s)
    A[f"text clusters k={k}"] = km.predict(E_p4).astype(str)
    if k == 8:
        X4 = tf.transform(clean(p4["chiefcomplaint"]))
        print("TEXT CLUSTERS (k=8) in 2017-19: top terms, share of visits, critical rate")
        for c in range(k):
            m = A["text clusters k=8"] == str(c)
            top = vocab[np.asarray(X4[m].mean(axis=0)).ravel().argsort()[::-1][:6]]
            print(f"  cluster {c}: {', '.join(top):55s} share {m.mean():.3f}  critical {y4[m].mean():.3f}")
# --- no-peeking variants: (a) word count only; (b) risk vocabulary LEARNED on the 2008-13 training stays only (not hand-picked)
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
cvx = CountVectorizer(binary=True, token_pattern=r"[a-z]{2,}", lowercase=True)
Xtr = cvx.fit_transform(clean(train["chiefcomplaint"]))
ytr = train["critical"].to_numpy()
n_w, n_c = np.asarray(Xtr.sum(0)).ravel(), np.asarray(Xtr[ytr == 1].sum(0)).ravel()
words = np.array(cvx.get_feature_names_out())
ok = n_w >= 300
rate = np.where(ok, n_c / np.maximum(n_w, 1), -1)
learned = set(words[np.argsort(rate)[::-1][:40]])
print("\nLEARNED risk vocabulary (top 40 words by 2008-13 critical rate, n>=300):", ", ".join(sorted(learned)))
txt4 = clean(p4["chiefcomplaint"])
nw4 = txt4.str.findall(r"[a-z]+").str.len().to_numpy()
has4 = txt4.apply(lambda t: any(w in learned for w in __import__("re").findall(r"[a-z]{2,}", t))).to_numpy()
A["word count"] = np.where(nw4 >= 3, "3+ words", np.where(nw4 == 2, "2 words", "1 word/empty"))
A["specificity (learned vocab)"] = np.where(has4, "learned risk term", np.where(nw4 >= 3, "3+ words, no term", np.where(nw4 == 2, "2 words", "1 word/empty")))
print(f"share of 2017-19 visits with a learned risk term: {has4.mean():.3f}; critical rate with / without: {y4[has4].mean():.3f} / {y4[~has4].mean():.3f}\n")
parts = ["arrival", "age band", "specificity", "word count", "specificity (learned vocab)", "text clusters k=8", "text clusters k=16"]
codes = {p: pd.factorize(A[p])[0] for p in parts}
rng = np.random.default_rng(0)
halves = [rng.random(len(y4)) < 0.5 for _ in range(REPS)]
gap_defs = {"walk-in minus ambulance": (A["arrival"] == "WALK IN", A["arrival"] == "AMBULANCE"),
            "age<40 minus 80+": (A["age band"] == "<40", A["age band"] == "80+"),
            "2-word minus named": (A["specificity"] == "2 words", A["specificity"] == audit.SPEC_GROUPS[0])}

for name, (Sc, yc, S4, y4_) in SC.items():
    m = C.trajectory_stat(S4, flat)
    print("\n" + "=" * 128 + f"\n{name}: columns = partition used for thresholds | tau | worst-group miss in that partition | gap walk-in-ambulance | gap age<40-80+ | gap 2word-named | sum |gaps| | released\n" + "=" * 128)
    rows = []
    cl = dict(codes)
    cl["S0 risk quintiles (model score)"] = pd.qcut(S4[:, 0], 5, labels=False, duplicates="drop")
    for part in parts + ["S0 risk quintiles (model score)"]:
        g, ng = cl[part], cl[part].max() + 1
        acc = {tau: {"worst": [], "w": [], "a": [], "s": [], "rel": []} for tau in (0.0, 0.5, 1.0)}
        for h in halves:
            lam_all = C.calibrate_threshold(m[h & (y4 == 1)], ALPHA)
            lam_g = np.array([C.calibrate_threshold(m[h & (y4 == 1) & (g == k)], ALPHA) if (h & (y4 == 1) & (g == k)).sum() >= MIN_CRIT else lam_all
                              for k in range(ng)])
            ev = ~h
            for tau in acc:
                thr = ((1 - tau) * lam_all + tau * lam_g)[g]
                rel = m <= thr
                worst = max((rel[ev & (g == k) & (y4 == 1)].mean() for k in range(ng) if (ev & (g == k) & (y4 == 1)).sum() >= MIN_CRIT), default=np.nan)
                acc[tau]["worst"].append(worst)
                for key, (a, b) in zip("was", gap_defs.values()):
                    acc[tau][key].append(rel[ev & a & (y4 == 1)].mean() - rel[ev & b & (y4 == 1)].mean())
                acc[tau]["rel"].append(rel[ev & (y4 == 0)].mean())
        for tau in (0.0, 0.5, 1.0):
            r = acc[tau]
            tot = abs(np.mean(r['w'])) + abs(np.mean(r['a'])) + abs(np.mean(r['s']))
            print(f"{part:32s}{tau:5.1f}{np.nanmean(r['worst']):12.3f}{np.mean(r['w']):12.3f}{np.mean(r['a']):12.3f}{np.mean(r['s']):12.3f}{tot:12.3f}{np.mean(r['rel']):11.3f}")
