"""What words does the complaint-only language model use? Leave-one-word-out attribution (GPU venv).
python scripts/attribution.py --ckpt outputs/ckpt_complaint_clinicalbert_c1
For each 2017-19 complaint with >= 2 words, drop each word and measure the change in the model's risk logit (positive = the word raises
risk). Aggregate per word, compare with a bag-of-words logistic regression's coefficients (Spearman), and contrast named-emergency terms
with generic symptom words. Writes outputs/attribution_report.txt."""
import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--n", type=int, default=8000)
args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/processed"
tok = AutoTokenizer.from_pretrained(args.ckpt)
model = AutoModelForSequenceClassification.from_pretrained(args.ckpt).to("cuda").eval()


@torch.no_grad()
def logit(texts, bs=256):
    order = np.argsort([len(t) for t in texts])
    out = np.zeros(len(texts), dtype=np.float32)
    for i in range(0, len(texts), bs):
        ix = order[i:i + bs]
        enc = tok([texts[j] for j in ix], truncation=True, max_length=48, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(**enc).logits.float()
        out[ix] = (lg[:, 1] - lg[:, 0]).cpu().numpy()
    return out


p4 = pd.read_csv(D / "complaint_p4.csv.gz")
words_of = lambda t: re.findall(r"[A-Za-z0-9/\.\-]+", str(t))
cand = [i for i, t in enumerate(p4["text"]) if len(words_of(t)) >= 2]
rng = np.random.default_rng(0)
sel = rng.choice(cand, min(args.n, len(cand)), replace=False)
base_t, var_t, owner, wd = [], [], [], []
for i in sel:
    w = words_of(p4.at[i, "text"])
    base_t.append(" ".join(w))
    for k in range(len(w)):
        var_t.append(" ".join(w[:k] + w[k + 1:]))
        owner.append(len(base_t) - 1)
        wd.append(w[k].lower())
base = logit(base_t)
var = logit(var_t)
delta = base[np.array(owner)] - var                     # > 0: removing the word lowers risk, i.e. the word raised it
tab = pd.DataFrame({"word": wd, "delta": delta}).groupby("word")["delta"].agg(["size", "mean"]).rename(columns={"size": "n", "mean": "lm_effect"})
tab = tab[tab["n"] >= 30]

tr = pd.read_csv(D / "complaint_train.csv.gz")
cv = CountVectorizer(binary=True, token_pattern=r"[a-z]{2,}", lowercase=True, max_features=1500).fit(tr["text"].astype(str))
lr = LogisticRegression(C=0.5, max_iter=400).fit(cv.transform(tr["text"].astype(str)), tr["y"])
coef = pd.Series(lr.coef_[0], index=cv.get_feature_names_out())
common = [w for w in tab.index if w in coef.index]
rho, pv = spearmanr(tab.loc[common, "lm_effect"], coef[common])

NAMED = re.compile(r"^(?:cva|sah|ich|sdh|arrest|stemi|nstemi|dka|sepsis|stroke|hemorrhage|bleed|gib|overdose|gunshot|stab|seizure|"
                   r"unresponsive|transfer|intubat\w*|hypox\w*|bradycardia|tachycardia|respiratory|code)$", re.I)
GENERIC = {"pain", "dizziness", "headache", "abdominal", "abd", "nausea", "weakness", "fall", "fever", "cough", "leg", "arm", "back", "neck", "chest"}
named_mask = np.array([bool(NAMED.match(w)) for w in tab.index])
gen_mask = np.array([w in GENERIC for w in tab.index])
lines = [f"model: {args.ckpt}", f"complaints analysed: {len(sel)} (>=2 words), variant texts: {len(var_t)}, words with n>=30: {len(tab)}",
         f"Spearman correlation between the language model's leave-one-out word effect and the bag-of-words LR coefficient: rho={rho:.3f} (p={pv:.1e}, {len(common)} words)",
         f"mean LM effect: named-emergency words {tab.loc[named_mask, 'lm_effect'].mean():+.2f} (n words={int(named_mask.sum())}) | generic symptom words {tab.loc[gen_mask, 'lm_effect'].mean():+.2f} (n words={int(gen_mask.sum())})",
         "", "top 20 words that RAISE risk (LM effect in logits, n):"]
t = tab.sort_values("lm_effect")
lines += [f"  {w:18s}{r.lm_effect:+.2f}  n={int(r.n)}" for w, r in t.iloc[::-1].head(20).iterrows()]
lines += ["", "top 20 words that LOWER risk:"] + [f"  {w:18s}{r.lm_effect:+.2f}  n={int(r.n)}" for w, r in t.head(20).iterrows()]
lines += ["", "generic symptom words:"] + [f"  {w:18s}{tab.at[w, 'lm_effect']:+.2f}  n={int(tab.at[w, 'n'])}" for w in sorted(GENERIC) if w in tab.index]
(ROOT / "outputs/attribution_report.txt").write_text("\n".join(lines))
print("\n".join(lines[:5]))
