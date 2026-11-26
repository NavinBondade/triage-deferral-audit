"""Complaint-only baselines on CPU (no GPU), scored on cal (2014-16), p4 (2017-19) and the wording-perturbation probe variants.

demo_gbm : age, sex, arrival mode only (NO text)             -> how much do the demographics alone give?
bow_lr   : logistic regression on binary complaint words      -> a classic bag-of-words text model
char_lr  : logistic regression on char 3-5-gram TF-IDF        -> a typo-tolerant non-neural text model
Output outputs/complaint_scores_<name>.npz with S_cal, y_cal, S_p4, y_p4 and probe_<variant> (7000 stays)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import probes  # noqa: E402

D = ROOT / "data/processed"
df = pd.read_pickle(D / "cohort.pkl")
train = BL.period_frame(df, ["2008 - 2010", "2011 - 2013"], dedup=False).reset_index(drop=True)
cal = BL.period_frame(df, ["2014 - 2016"], 4).reset_index(drop=True)
p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)
meta = pd.read_csv(D / "meta_probe.csv.gz")
base = p4.iloc[meta["p4_row"].to_numpy()].reset_index(drop=True)
txt = lambda s: pd.Series(s).fillna("").astype(str).str.strip().replace("", "unknown")
ytr = train["critical"].to_numpy()

cv = CountVectorizer(binary=True, token_pattern=r"[a-z]{2,}", lowercase=True, max_features=1500).fit(txt(train["chiefcomplaint"]))
ch = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, min_df=5, max_features=60000, sublinear_tf=True
                     ).fit(txt(train["chiefcomplaint"]))
demo = ["age", "is_male", "arr_ambulance", "arr_walkin", "arr_helicopter"]


def save(name, f_text, model, X=None):
    out = {}
    for k, fr in (("cal", cal), ("p4", p4)):
        out[f"S_{k}"] = model.predict_proba(f_text(fr["chiefcomplaint"]) if X is None else fr[demo])[:, 1]
        out[f"y_{k}"] = fr["critical"].to_numpy()
    for kind in probes.COMPLAINT_VARIANTS:
        out[f"probe_{kind}"] = (model.predict_proba(f_text(meta[f"cc_{kind}"]))[:, 1] if X is None
                                else model.predict_proba(base[demo])[:, 1])
    np.savez(ROOT / f"outputs/complaint_scores_{name}.npz", **out)
    print(f"{name:9s} AUROC 2017-19 = {roc_auc_score(out['y_p4'], out['S_p4']):.4f}   "
          f"upper-cased probe AUROC = {roc_auc_score(meta['y'], out['probe_upper']):.4f}   typo = {roc_auc_score(meta['y'], out['probe_typo']):.4f}", flush=True)


save("demo_gbm", None, HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0).fit(train[demo], ytr), X="demo")
save("bow_lr", lambda s: cv.transform(txt(s)), LogisticRegression(C=0.5, max_iter=400).fit(cv.transform(txt(train["chiefcomplaint"])), ytr))
save("char_lr", lambda s: ch.transform(txt(s)), LogisticRegression(C=2.0, max_iter=400).fit(ch.transform(txt(train["chiefcomplaint"])), ytr))
