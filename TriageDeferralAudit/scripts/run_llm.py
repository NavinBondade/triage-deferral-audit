"""Score a stratified sample of 2017-19 ED stays with the local LLM at each stage (resumable).

Usage: python scripts/run_llm.py --n-per-class 800 --workers 4 [--out outputs/llm_scores.jsonl]
Stratified (critical vs non-critical) because conformal bounds use only critical cases and the release
rate is measured among non-critical cases; both are class-conditional, so stratification is valid.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import llm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n-per-class", type=int, default=800)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--out", default=str(ROOT / "outputs/llm_scores.jsonl"))
ap.add_argument("--variant", choices=list(llm.SYSTEMS), default="base")
args = ap.parse_args()

df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
frame = BL.period_frame(df, ["2017 - 2019"], seed=5).reset_index(drop=True)  # same order as walk-forward fold B
rng = np.random.default_rng(0)
pos = rng.choice(np.where(frame.critical == 1)[0], args.n_per_class, replace=False)
neg = rng.choice(np.where(frame.critical == 0)[0], args.n_per_class, replace=False)
sample = np.concatenate([pos, neg])
rng.shuffle(sample)

out = Path(args.out)
out.parent.mkdir(exist_ok=True)
done = set()
if out.exists():
    for line in out.read_text().splitlines():
        j = json.loads(line)
        done.add((j["row"], j["stage"]))
jobs = [(int(i), s) for i in sample for s in range(4) if (int(i), s) not in done]
print(f"sample {len(sample)} stays; {len(jobs)} calls to do ({len(done)} cached)", flush=True)

sess = requests.Session()


def work(job):
    i, s = job
    return {"row": i, "stage": s, "stay_id": int(frame.at[i, "stay_id"]), "y": int(frame.at[i, "critical"]),
            "p": llm.score_prompt(llm.stage_text(frame.loc[i], s), session=sess, system=llm.SYSTEMS[args.variant])}


t0 = time.time()
with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
    for n, res in enumerate(ex.map(work, jobs), 1):
        f.write(json.dumps(res) + "\n")
        if n % 200 == 0:
            f.flush()
            rate = n / (time.time() - t0)
            print(f"{n}/{len(jobs)}  {rate:.1f} calls/s  eta {(len(jobs)-n)/rate/60:.1f} min", flush=True)
print("done", flush=True)
