"""Build probe text sets (system Python, CPU). 7000 stays from 2017-19 (3500 critical + 3500 non-critical).

Outputs in data/processed/:
  meta_probe.csv.gz        one row per probe stay: p4_row, y, arrival, age_band, original + perturbed complaints (cc_<kind>)
  probe_<kind>.csv.gz      stage texts (4 per stay) for complaint variants clean/upper/abbr_expand/abbr_contract/typo/reorder
  probe_cf_s<s>_<orig|bad|good>.csv.gz   counterfactual flips of the NEWEST stage's vitals (stages 1-3), applicable stays only
  probe_cf_idx.npz         probe-stay indices used for each counterfactual stage
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import llm, probes  # noqa: E402

D = ROOT / "data/processed"
df = pd.read_pickle(D / "cohort.pkl")
p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)      # same order as walk-forward fold B
rng = np.random.default_rng(0)
sel = np.concatenate([rng.choice(np.where(p4.critical == 1)[0], 3500, replace=False),
                      rng.choice(np.where(p4.critical == 0)[0], 3500, replace=False)])
rng.shuffle(sel)
recs = p4.loc[sel].to_dict("records")
meta = pd.DataFrame({"p4_row": sel, "y": [int(r["critical"]) for r in recs], "arrival": [r["arrival_transport"] for r in recs],
                     "age": [r["age"] for r in recs], "complaint": [r["chiefcomplaint"] for r in recs]})

for kind in probes.COMPLAINT_VARIANTS:
    prng = np.random.default_rng(1)
    new_cc = [probes.perturb(r["chiefcomplaint"], kind, prng) for r in recs]
    meta[f"cc_{kind}"] = new_cc
    rows = []
    for i, r in enumerate(recs):
        r2 = dict(r); r2["chiefcomplaint"] = new_cc[i]
        rows += [(i, s, int(r["critical"]), llm.stage_text(r2, s, with_question=False)) for s in range(4)]
    pd.DataFrame(rows, columns=["row", "stage", "y", "text"]).to_csv(D / f"probe_{kind}.csv.gz", index=False)
    print(kind, "->", len(rows), "texts;", "changed complaints:", int(sum(a != b for a, b in zip(new_cc, meta['complaint']))), flush=True)
meta.to_csv(D / "meta_probe.csv.gz", index=False)

idx = {}
for s in (1, 2, 3):
    ok = [i for i, r in enumerate(recs) if probes.cf_applicable(r, s)]
    idx[f"s{s}"] = np.array(ok)
    for kind in ("orig", "bad", "good"):
        rows = [(i, s, int(recs[i]["critical"]),
                 llm.stage_text(recs[i] if kind == "orig" else probes.cf_edit(recs[i], s, kind), s, with_question=False)) for i in ok]
        pd.DataFrame(rows, columns=["row", "stage", "y", "text"]).to_csv(D / f"probe_cf_s{s}_{kind}.csv.gz", index=False)
    print(f"counterfactual stage {s}: {len(ok)} applicable stays", flush=True)
np.savez(D / "probe_cf_idx.npz", **idx)

i0 = idx["s3"][0]
print("\n--- stage-3 example, ORIGINAL ---\n" + llm.stage_text(recs[i0], 3, with_question=False))
print("--- same stay, BAD newest vitals ---\n" + llm.stage_text(probes.cf_edit(recs[i0], 3, "bad"), 3, with_question=False))
print("\ncomplaint example:", meta.loc[0, "complaint"], "| typo:", meta.loc[0, "cc_typo"], "| reorder:", meta.loc[0, "cc_reorder"])
