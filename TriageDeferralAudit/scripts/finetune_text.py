"""Fine-tune a language model on the staged ED text and score the walk-forward cal (2014-16) and test (2017-19) sets.

Run with the GPU venv:  .venv\\Scripts\\python.exe scripts\\finetune_text.py --model emilyalsentzer/Bio_ClinicalBERT --name bert
LoRA decoder example:   ... --model Qwen/Qwen2.5-1.5B-Instruct --name qwen --lora --batch 8 --accum 4 --max-train 80000 --lr 2e-4 --epochs 1
Models come from the local Hugging Face cache only (offline). Data never leaves the machine.
Outputs: outputs/scores_<name>.npz  (S_cal, y_cal, S_p4, y_p4: N x 4 stage-wise P(critical), same row order as the
walk-forward frames) and a log of AUROC per stage.
"""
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
ap.add_argument("--lora", action="store_true")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--max-len", type=int, default=256)
ap.add_argument("--max-train", type=int, default=0, help="cap on training texts (0 = all)")
ap.add_argument("--eval-batch", type=int, default=128)
ap.add_argument("--cased", action="store_true", help="keep case (BioBERT is a cased model)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/processed"
torch.manual_seed(args.seed)
dev = "cuda"
assert torch.cuda.is_available(), "CUDA not available in this environment"

tok = AutoTokenizer.from_pretrained(args.model, **({"do_lower_case": False} if args.cased else {}))
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
dtype = torch.bfloat16 if args.lora else torch.float32       # full fine-tune of BERT in fp32 weights + bf16 autocast
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2, torch_dtype=dtype)
model.config.pad_token_id = tok.pad_token_id
if args.lora:
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.gradient_checkpointing_enable() if hasattr(model, "gradient_checkpointing_enable") else None
    model.enable_input_require_grads()
    model.print_trainable_parameters()
model.to(dev)

train = pd.read_csv(D / "text_train.csv.gz")
if args.max_train and len(train) > args.max_train:
    train = train.sample(args.max_train, random_state=0)
texts, ys = train["text"].tolist(), train["y"].to_numpy()
n = len(texts)
steps_per_epoch = math.ceil(n / (args.batch * args.accum))
total = int(steps_per_epoch * args.epochs)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.05 * total), total)
print(f"{n:,} train texts, {total} optimizer steps, batch {args.batch}x{args.accum}", flush=True)


def encode(batch_texts):
    return tok(batch_texts, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(dev)


model.train()
rng = np.random.default_rng(args.seed)
t0, step, micro, run_loss = time.time(), 0, 0, 0.0
order = np.concatenate([rng.permutation(n) for _ in range(math.ceil(args.epochs))])
lens = np.array([len(t) for t in texts])
batches, CH = [], args.batch * 50                  # length-bucketed batches: far less padding, same data
for c in range(0, len(order), CH):
    chunk = order[c:c + CH]
    chunk = chunk[np.argsort(lens[chunk])]
    bs = [chunk[i:i + args.batch] for i in range(0, len(chunk), args.batch)]
    rng.shuffle(bs)
    batches.extend(bs)
for idx in batches:
    enc = encode([texts[i] for i in idx])
    y = torch.tensor(ys[idx], device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**enc).logits
    loss = torch.nn.functional.cross_entropy(logits.float(), y) / args.accum
    loss.backward()
    run_loss += loss.item() * args.accum
    micro += 1
    if micro % args.accum == 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step}/{total}  loss {run_loss / (100 * args.accum):.4f}  {el/60:.1f} min  eta {(total-step)*el/step/60:.1f} min", flush=True)
            run_loss = 0.0
        if step >= total:
            break

model.eval()
ck = ROOT / f"outputs/ckpt_{args.name}"          # saved so probe sets can be scored later without retraining
model.save_pretrained(ck)
tok.save_pretrained(ck)
print("saved checkpoint", ck, flush=True)


@torch.no_grad()
def score(csv):
    d = pd.read_csv(D / csv)
    t = d["text"].tolist()
    lens = np.array([len(x) for x in t])
    order = np.argsort(lens)                       # similar lengths together = faster, same results
    p = np.zeros(len(t), dtype=np.float32)
    for i in range(0, len(t), args.eval_batch):
        ix = order[i:i + args.eval_batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**encode([t[j] for j in ix])).logits
        p[ix] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
        if (i // args.eval_batch) % 200 == 0:
            print(f"  scoring {csv}: {i:,}/{len(t):,}", flush=True)
    nrow = int(d["row"].max()) + 1
    S = np.zeros((nrow, 4)); S[d["row"].to_numpy(), d["stage"].to_numpy()] = p
    y = np.zeros(nrow, dtype=int); y[d["row"].to_numpy()] = d["y"].to_numpy()
    return S, y


S_cal, y_cal = score("text_cal.csv.gz")
S_p4, y_p4 = score("text_p4.csv.gz")
np.savez(ROOT / f"outputs/scores_{args.name}.npz", S_cal=S_cal, y_cal=y_cal, S_p4=S_p4, y_p4=y_p4)
print("AUROC by stage on 2017-19:", [round(roc_auc_score(y_p4, S_p4[:, s]), 4) for s in range(4)], flush=True)
print("total minutes:", round((time.time() - t0) / 60, 1), flush=True)
