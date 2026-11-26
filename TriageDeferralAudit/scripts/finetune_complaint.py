"""Fine-tune a clinical language model on the chief-complaint TEXT ONLY (no demographics, no vitals). GPU venv.
python scripts/finetune_complaint.py --model emilyalsentzer/Bio_ClinicalBERT --cased --name clinicalbert_c0 --seed 0
Scores cal (2014-16), p4 (2017-19) and the 6 wording-perturbation probe variants; saves outputs/complaint_scores_<name>.npz."""
import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cased", action="store_true")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--max-len", type=int, default=48)
ap.add_argument("--eval-batch", type=int, default=256)
ap.add_argument("--save-ckpt", action="store_true")
args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/processed"
torch.manual_seed(args.seed)
assert torch.cuda.is_available()
tok = AutoTokenizer.from_pretrained(args.model, **({"do_lower_case": False} if args.cased else {}))
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to("cuda")
tr = pd.read_csv(D / "complaint_train.csv.gz")
texts, ys = tr["text"].astype(str).tolist(), tr["y"].to_numpy()
n = len(texts)
total = int(math.ceil(n / args.batch) * args.epochs)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.05 * total), total)
enc = lambda t: tok(t, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to("cuda")
rng = np.random.default_rng(args.seed)
order = np.concatenate([rng.permutation(n) for _ in range(math.ceil(args.epochs))])
model.train()
t0, step = time.time(), 0
for i in range(0, len(order), args.batch):
    ix = order[i:i + args.batch]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**enc([texts[j] for j in ix])).logits
    loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(ys[ix], device="cuda"))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 500 == 0:
        el = time.time() - t0
        print(f"step {step}/{total} loss {loss.item():.4f} {el/60:.1f} min eta {(total-step)*el/step/60:.1f} min", flush=True)
    if step >= total:
        break
model.eval()
if args.save_ckpt:
    model.save_pretrained(ROOT / f"outputs/ckpt_complaint_{args.name}")
    tok.save_pretrained(ROOT / f"outputs/ckpt_complaint_{args.name}")


@torch.no_grad()
def score(t):
    t = [str(x) if isinstance(x, str) and x.strip() else "unknown" for x in t]
    order = np.argsort([len(x) for x in t])
    p = np.zeros(len(t), dtype=np.float32)
    for i in range(0, len(t), args.eval_batch):
        ix = order[i:i + args.eval_batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(**enc([t[j] for j in ix])).logits
        p[ix] = torch.softmax(lg.float(), -1)[:, 1].cpu().numpy()
    return p


out = {}
for k in ("cal", "p4"):
    d = pd.read_csv(D / f"complaint_{k}.csv.gz")
    out[f"S_{k}"], out[f"y_{k}"] = score(d["text"].tolist()), d["y"].to_numpy()
meta = pd.read_csv(D / "meta_probe.csv.gz")
for kind in ("clean", "upper", "abbr_expand", "abbr_contract", "typo", "reorder"):
    out[f"probe_{kind}"] = score(meta[f"cc_{kind}"].tolist())
np.savez(ROOT / f"outputs/complaint_scores_{args.name}.npz", **out)
print("AUROC 2017-19:", round(roc_auc_score(out["y_p4"], out["S_p4"]), 4), flush=True)
print("total minutes:", round((time.time() - t0) / 60, 1), flush=True)
