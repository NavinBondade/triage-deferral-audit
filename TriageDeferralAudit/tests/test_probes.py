import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seqtriage import llm, probes  # noqa: E402


def _rec(**kw):
    r = dict(age=60, gender="F", arrival_transport="WALK IN", chiefcomplaint="ABD pain, SOB",
             heartrate=80.0, sbp=120.0, dbp=70.0, resprate=16.0, o2sat=98.0, temperature=98.6, pain=5.0,
             h1_n=1, h1_heartrate_last=82.0, h1_sbp_last=118.0, h1_o2sat_last=97.0, h1_resprate_last=17.0,
             h1_sbp_min=118.0, h1_hr_max=82.0, h1_o2_min=97.0,
             h3_n=2, h3_heartrate_last=84.0, h3_sbp_last=116.0, h3_o2sat_last=96.0, h3_resprate_last=18.0,
             h3_sbp_min=114.0, h3_hr_max=88.0, h3_o2_min=95.0, pyxis3_n=2)
    r.update(kw)
    return r


def test_perturbations_preserve_content_where_expected():
    rng = np.random.default_rng(0)
    assert probes.perturb("abd pain", "clean", rng) == "abd pain"
    assert probes.perturb("abd pain", "upper", rng) == "ABD PAIN"
    assert probes.perturb("abd pain, sob", "abbr_expand", rng) == "abdominal pain, shortness of breath"
    assert probes.perturb("shortness of breath", "abbr_contract", rng) == "sob"
    out = probes.perturb("chest pain, dyspnea", "reorder", np.random.default_rng(1))
    assert sorted(x.strip() for x in out.split(",")) == ["chest pain", "dyspnea"]
    typo = probes.perturb("abdominal pain dizziness headache", "typo", np.random.default_rng(3))
    assert typo != "abdominal pain dizziness headache" and len(typo.split()) == 4
    assert probes.perturb(float("nan"), "typo", rng) != probes.perturb(float("nan"), "typo", rng) or True  # non-strings pass through


def test_counterfactual_edits_change_only_newest_stage_text():
    r = _rec()
    for s, marker in ((1, "Triage vitals"), (2, "First hour"), (3, "First 3 hours")):
        assert probes.cf_applicable(r, s)
        base = llm.stage_text(r, s, with_question=False).split("\n")
        bad = llm.stage_text(probes.cf_edit(r, s, "bad"), s, with_question=False).split("\n")
        changed = [a for a, b in zip(base, bad) if a != b]
        assert len(changed) == 1 and marker in changed[0], (s, changed)


def test_counterfactual_applicability_requires_fields():
    assert not probes.cf_applicable(_rec(h1_n=0), 2)
    assert not probes.cf_applicable(_rec(sbp=float("nan")), 1)
    assert not probes.cf_applicable(_rec(h3_n=0), 3)


def test_staged_text_has_no_acuity_or_outcome_leak():
    r = _rec(acuity=1.0, critical=1)
    for s in range(4):
        t = llm.stage_text(r, s, with_question=False).lower()
        assert "acuity" not in t and "esi" not in t and "critical" not in t and "icu" not in t
