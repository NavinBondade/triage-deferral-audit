"""Score every probe CSV with a fine-tuned checkpoint (GPU venv).  Usage: python scripts/score_probes.py --name biobert [--limit N]

Output outputs/probe_scores_<name>.npz with, per probe file <stem>: <stem>__p (P(critical)), <stem>__row, <stem>__stage.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--ckpt", default=None)
ap.add_argument("--max-len", type=int, default=224)
ap.add_argument("--eval-batch", type=int, default=64)
ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N rows of each file")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/processed"
ck = args.ckpt or str(ROOT / f"outputs/ckpt_{args.name}")
tok = AutoTokenizer.from_pretrained(ck)
model = AutoModelForSequenceClassification.from_pretrained(ck).to("cuda").eval()
out = {}
for f in sorted(D.glob("probe_*.csv.gz")):
    d = pd.read_csv(f)
    if args.limit:
        d = d.head(args.limit)
    t = d["text"].tolist()
    order = np.argsort([len(x) for x in t])
    p = np.zeros(len(t), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(t), args.eval_batch):
            ix = order[i:i + args.eval_batch]
            enc = tok([t[j] for j in ix], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits
            p[ix] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    stem = f.name.replace(".csv.gz", "")
    out[f"{stem}__p"], out[f"{stem}__row"], out[f"{stem}__stage"] = p, d["row"].to_numpy(), d["stage"].to_numpy()
    print(stem, len(t), "scored", flush=True)
np.savez(ROOT / f"outputs/probe_scores_{args.name}.npz", **out)
print("saved probe scores for", args.name)
