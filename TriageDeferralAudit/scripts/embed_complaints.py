"""Embed the free-text chief complaints with a sentence-embedding model (CPU, local cached model only).

Unique complaint strings only (many visits share the same text). Saves data/processed/complaint_emb.npz
with `texts` (unique, lower-cased) and `emb` (float16, N x D).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["HF_HUB_OFFLINE"] = "1"          # use only models already cached locally
ROOT = Path(__file__).resolve().parents[1]
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Alibaba-NLP/gte-modernbert-base"
OUT = ROOT / "data/processed" / ("complaint_emb_%s.npz" % MODEL.split("/")[-1])

from sentence_transformers import SentenceTransformer  # noqa: E402

df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
texts = (df.loc[df["eligible"], "chiefcomplaint"].fillna("").str.lower().str.strip().replace("", "unknown"))
vc = texts.value_counts()
uniq = vc.index.to_numpy()
print(f"{len(texts):,} eligible visits, {len(uniq):,} unique complaints; top-1000 cover {vc.iloc[:1000].sum()/len(texts):.1%} of visits", flush=True)

model = SentenceTransformer(MODEL, device="cpu")
model.max_seq_length = 32
t0 = time.time()
chunks, B = [], 20000
for i in range(0, len(uniq), B):
    chunks.append(model.encode(list(uniq[i:i + B]), batch_size=128, normalize_embeddings=True,
                               show_progress_bar=False).astype(np.float16))
    el = time.time() - t0
    print(f"{min(i + B, len(uniq)):,}/{len(uniq):,}  {el/60:.1f} min  eta {(len(uniq)-i-B)/max((i+B)/el,1)/60:.1f} min", flush=True)
np.savez(OUT, texts=uniq, emb=np.vstack(chunks))
print("saved", OUT, flush=True)
