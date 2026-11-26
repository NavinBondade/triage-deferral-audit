# Language-sensitive failures in calibrated deferral for emergency triage: what clinical language models do and don't fix

Working draft written from the experiments in this repository (MIMIC-IV-ED + MIMIC-IV, analysed locally). Numbers are copied from the reports in `results/`.
Not clinician-reviewed, not peer-reviewed. All results are final as of 2026-11-19 (language-model results are mean over 3 training seeds unless stated).

## Abstract
An emergency-department (ED) triage assistant that auto-releases low-risk patients needs a limit on how often it releases a critically ill patient.
We attach a trajectory-level conformal release rule to scorers that read staged clinical information, and ask what language models change.
The rule meets its target on real data (4.95% missed for a 5% target) but its guarantee is fragile: it drifts across years and, more importantly,
hides large subgroup gaps. Critical patients who are walk-in arrivals (42% missed vs 1.8% for ambulance arrivals), who are under 40, who are female, or whose
complaint names no high-risk finding (7-9% missed vs 0.4-0.9% when it does, once process cues 'transfer' and 'code' are removed from the term list; 13-17% vs 0.7% with the original list, see 4.3) are released far more often, and each effect persists after adjustment.
Fine-tuned clinical language models (BioBERT, Bio_ClinicalBERT) beat a structured model only slightly (AUROC +0.006 at the last stage, 3 seeds) and, on the
chief complaint alone, match a character n-gram logistic regression. They do not close the gaps. Controlled probes show strong response to alarming evidence,
weak response to reassuring evidence, and sensitivity to casing and typos. A repair that needs no demographic attribute, thresholds grouped by complaint
specificity, reduces the vague-complaint gap and partly the walk-in gap (the walk-in gap is outside the grouping, so this part is not by construction) at a cost of about 13-16 points of efficiency, but does not touch the age or sex gaps; unsupervised text clusters and word count do not help.

## 1. Contributions, stated modestly
1. An "ever-released over the trajectory" guarantee conditional on critical cases, from a min-ratio statistic, applied to staged ED triage; measured stage-wise overshoot (10.1% vs 5%).
2. Evidence on what breaks it on real data: temporal drift, with two negative results (covariate-shift weighting, drift budgets).
3. A subgroup and linguistic audit of the guarantee with bootstrap intervals, adjusted odds ratios and outcome-definition sensitivity.
4. A comparison of fine-tuned clinical language models with structured, n-gram and demographic baselines, over seeds, on staged text and on the real free text.
5. Controlled language probes (counterfactual evidence flips; meaning-preserving wording edits).
6. A language-defined grouping repair and an honest account of when it works.
Not new: split-conformal and PAC bounds, rolling recalibration, a single threshold controlling a sequence (Jazbec et al. 2024), whole-episode binomial guarantees in clinical
sequences (Wu & Rus 2026), the release-side metric P(release | critical) (Li et al. 2026). Related audits of LLM triage bias: Lee et al. 2025, EQUITRIAGE 2026.

## 2. Data, labels and the nature of the "text"
* MIMIC-IV-ED v2.2 (425,087 stays, one Boston hospital), linked to MIMIC-IV; 413,222 eligible stays. **Critical** = ICU within 24 h, ED death, or death within 24 h (6.6%);
  outcome based, never the nurse's ESI score. Splits by patient anchor-year group: train 2008-13, calibrate 2014-16, deploy 2017-19; one stay per patient in calibration and test.
* Four stages: S0 age/sex/arrival/complaint; S1 + triage vitals; S2 + first-hour vitals; S3 + 3-hour vitals and medications.
* **Important caveat for an NLP audience.** The staged "text" given to language models is a *template rendering of structured fields*. The only genuine free text is the chief complaint,
  which is very short (2.3-2.7 words on average). Claims about language understanding therefore rest mainly on the complaint-only experiments (Sections 4.2 and 4.4).
* Data stayed on the local machine (credentialed licence); no MIMIC text was sent to external services.

## 3. Method in one paragraph
A scorer gives P(critical) at each stage. The rule releases a patient at the first stage where the score is below lambda*g_t; "ever released" is equivalent to min_t s_t/g_t <= lambda, so a split-conformal
quantile over critical calibration cases controls P(ever released | critical) <= alpha across all stages. Calibrating each stage separately instead lets misses add up. Variants: a high-probability (PAC) version
via binomial order statistics, rolling recalibration, and group-conditional thresholds. The safety claim comes from calibration; the scorer only determines how many patients can be released (efficiency).

## 4. Results

### 4.1 The guarantee, drift, and what fixes drift (structured scorer)
* Exchangeable control: 4.95% missed for alpha 0.05 (9.91% for 0.10). Stage-by-stage calibration: 10.1% (17.2%).
* Calibrate 2014-16, deploy 2017-19: 5.89% (90% interval 5.0-6.8%). Covariate-shift weighting made it worse (6.70%); a drift budget from a past transition failed (miss/alpha 0.78, 0.89, 1.18 across transitions);
  recalibrating on the latest >= 100 critical cases restores about 4.9%; the PAC variant cuts the share of runs over target from about 45% to 4-11%, at a cost of 4-8 points of efficiency with 250-1,000 recent critical cases and 18 points with 100 (`results/pac_report.txt`).
* Over 3 seeds, drift is similar for all scorers (static-calibration miss: GBM 5.91% +- 0.13, BioBERT 5.83% +- 0.23, Bio_ClinicalBERT 5.39% +- 0.36; Welch p = 0.64 and 0.12 vs GBM, recomputed in `results/review_fixes_report.txt`; n = 3 per group, so power is low and this is absence of detected difference, not proof of equivalence). An early single-run hint that text models drift less was an optimistic draw.

### 4.2 RQ1: do fine-tuned clinical language models beat simpler models?
**Staged information (3 seeds each), AUROC at S3:** GBM 0.9332 +- 0.0003; BioBERT 0.9389 +- 0.0004; Bio_ClinicalBERT 0.9381 +- 0.0002. Efficiency under recent-label calibration is the same (released 0.632-0.638 at alpha 0.05).
A zero-shot llama3.2:3b collapses at later stages (S3 AUROC 0.68), a red-flag checklist prompt made it worse (0.57), and stacking it with GBM added nothing.
**Chief complaint only, 2017-19 (the real free text), language models over 3 seeds:**
| Model | AUROC | Non-critical released at alpha 0.05 |
|---|---|---|
| Demographics only (age, sex, arrival; no text) | 0.844 | 49.3% |
| Bag-of-words logistic regression | 0.874 | 46.5% |
| Character 3-5-gram logistic regression | 0.878 | 48.9% |
| BioBERT, complaint text only (3 seeds) | 0.8766 +- 0.0012 | 47.2% +- 1.0 |
| Bio_ClinicalBERT, complaint text only (3 seeds) | 0.8776 +- 0.0010 | 45.3% +- 1.7 |
| Structured GBM at S0 (demographics + words; 3 seeds) | 0.894 +- 0.001 | 57.7% |
On the one genuine free-text field, fine-tuned clinical language models are no better than a character n-gram model, and the text-only models release slightly fewer non-critical patients than demographics alone (45-47% vs 49%) at the same safety level, i.e. no efficiency gain from the text.
Probability calibration (2017-19): complaint-only models ECE 0.011-0.014; staged GBM 0.007-0.011 (staged language models were trained at 22% prevalence, so raw probabilities are inflated by design; the conformal rule does not depend on this).

### 4.3 RQ4: linguistic vagueness is a subgroup the guarantee silently fails
All numbers: staged scorers, one global threshold, recent-label calibration, alpha 0.05, bootstrap 95% intervals (300 resamples).
| Group | Critical cases | GBM miss | Bio_ClinicalBERT miss |
|---|---|---|---|
| Walk-in arrivals | 437 | 42.4% [35.2, 50.1] | 32.1% [25.3, 39.0] |
| Ambulance arrivals | 2,957 | 1.8% [0.9, 2.8] | 2.9% [1.9, 4.1] |
| Age under 40 | 688 | 14.3% [10.7, 18.0] | 13.4% [9.9, 17.7] |
| Age 80+ | 1,072 | 1.7% [0.7, 3.0] | 2.3% [1.0, 3.7] |
| Female / male | 2,123 / 2,670 | 6.3% / 4.0% | 6.6% / 3.6% |
| Complaint names a high-risk term | 3,219 | 0.7% [0.3, 1.1] | 1.2% [0.6, 1.8] |
| 3+ words, no named term | 712 | 17.0% [13.1, 21.6] | 16.8% [12.2, 21.2] |
| 2 words | 487 | 13.6% [9.1, 19.3] | 12.4% [7.8, 17.1] |
| 1 word / empty | 375 | 7.6% [3.3, 11.8] | 5.7% [2.2, 10.4] |
* The vagueness gap is not simply complaint length: complaints with three or more words but no named finding are missed as often as two-word ones. What matters is whether the complaint names a high-risk finding.
* **Process cues inflate the vagueness gap.** The hand-listed term set includes 'transfer' and 'code', which mark inter-facility transfer and code status rather than clinical findings. Removing them (named share of visits 20.1% -> 7.0%; `results/review_fixes_report.txt`) gives miss rates for GBM / Bio_ClinicalBERT of
  named 0.9% / 0.4%, 3+ words no term 7.6% / 8.9%, 2 words 7.2% / 6.6%, 1 word 6.5% / 4.4%. The gap is therefore real but about half the size first reported (about 7-9% vs under 1%, not 13-17% vs 0.7%); the larger figure partly reflects a transfer-status proxy.
* **Gaps overlap but persist after adjustment.** Walk-in arrivals who are under 40 are missed 81% of the time (GBM; n = 93; Bio_ClinicalBERT 62%). Adjusted odds ratios that a *critical* patient is released
  (reference: ambulance/other arrival, age 40-64, male, named term): GBM walk-in 33.7 [23.1, 56.1], age under 40 5.9 [3.9, 9.0], female 2.2 [1.7, 3.2], no named term 6.5 [4.0, 10.6];
  Bio_ClinicalBERT walk-in 9.5 [6.8, 13.8], under 40 3.5 [2.3, 5.5], female 2.5 [1.9, 3.4], no named term 6.2 [4.4, 9.1]. These single-split estimates are superseded by the cross-fit estimates in 4.7. These are audit associations, not causal claims.
* **The findings do not depend on the outcome definition.** Across ICU windows of 12, 24, 48 hours and "any ICU or in-hospital death": walk-in miss 37-44% (GBM) / 27-34% (Bio_ClinicalBERT), ambulance 1.3-2.3% / 2.7-3.3%,
  two-word complaints 11-15% / 12-13%, named-term complaints 0.6-1.0% / 1.1-1.4%.
* **The gaps are not caused by weak discrimination.** Within-group AUROC is 0.78-0.86 in every complaint-specificity group; scores simply carry each group's base rate, so one global threshold releases critical patients
  from low-base-rate groups. Race-group gaps (e.g. Black 10.5% vs White 5.5%) are audit-only: small groups, overlap with age and arrival mix.

### 4.4 RQ2 and RQ3: what the language models do with evidence and wording
Counterfactual and staged-wording probes below are Bio_ClinicalBERT over 3 seeds (mean +- sd); other models seed 0.
* **Counterfactual evidence flips** (newest stage's vitals set to clearly abnormal or normal): all models rank abnormal above normal in 98-100% of cases. Abnormal vitals raise the logit by +3.6 to +5.9; normal vitals lower it by only 0.3-0.7. Bio_ClinicalBERT over 3 seeds: bad>good 100% / 98.3% / 97.8% at stages 1/2/3; logit change for abnormal +5.51 +- 0.15 / +4.24 +- 0.03 / +3.60 +- 0.23, for normal -0.73 / -0.25 / -0.31, so the asymmetry is stable across seeds.
  A floor effect explains part of this but not all: for mid-risk patients (0.2-0.5), abnormal vitals raise scores by about 0.5-0.65 while normal vitals lower them by 0.06-0.15. The fine-tuned models respond *less* to late reassurance than GBM at S2/S3.
* **Wording edits that preserve meaning.** GBM and the n-gram models are invariant to casing. The cased language models are not: upper-casing the complaint shifts scores (mean |logit change| 0.43-0.49 complaint-only; 0.69-0.85 staged),
  cuts AUROC by about 0.006-0.009 and changes how many non-critical patients are released (complaint-only, seed 0 only, threshold calibrated on clean 2014-16 text rather than the recent-label split of 4.2: 45.4% -> 39.9% BioBERT, 46.7% -> 37.9% Bio_ClinicalBERT, i.e. more conservative). Typos hurt the bag-of-words model most (AUROC -0.017) and the
  character n-gram model least (-0.008); abbreviation expansion and contraction have small effects. In staged probes (3 seeds) the miss rate at a threshold calibrated on clean text rises from 5.7% +- 0.4 to 6.3% +- 0.3 under upper-casing and 6.7% +- 0.5 under typos (AUROC 0.924 -> 0.915 / 0.918); abbreviation edits and reordering change nothing meaningful. The AUROC drop under upper-casing (about 0.009, seed sd 0.001-0.002) is the robust result; the miss-rate shift (+0.6 to +1.0 points) is within about 1.5 seed sd with n = 3 and no paired test, so treat it as suggestive.
* **What words do the models use?** Leave-one-word-out attribution (Bio_ClinicalBERT complaint-only, 8,000 complaints of 2+ words, 127 words with n>=30): the effect of each word on the logit correlates with the bag-of-words LR coefficient at Spearman rho = 0.72 (121 words), so word-level effects agree substantially with a bag-of-words lexicon. Mean effect of named-emergency words +0.72 logits vs -0.08 for generic symptom words (pain, back, leg, dizziness). Top risk-raising words: ich, hypotension, fever, droop, transfer, sah, tachycardia, cva, overdose; lowering: bite, abscess, urinary, rash, lac, vaginal. Generic words barely move the score, which is the mechanism behind the vagueness gap (4.3). Leave-one-word-out attribution cannot detect compositional use, rho 0.72 leaves about half of the rank variance unexplained, and it is one seed (c1) and a post-hoc 9-word 'named-emergency' set; no claim about deeper semantics. Error analysis: missed critical patients' complaints are vague symptoms (pain, dizziness, headache, abdominal); caught ones name diagnoses or emergencies (cva, sah, ich, sdh, cardiac arrest, transfer; "transfer" is a proxy cue).

### 4.5 RQ6: language-defined groups as a repair (no demographic attribute needed)
Thresholds are set per group, interpolated with the global threshold (tau = 0 global, 1 fully group-specific); groups with < 40 critical cases in the calibration half fall back to the global threshold. Recent-label calibration, 100 splits.
Selected rows, staged scorers, tau = 1; gaps are differences in miss rate; "sum |gaps|" adds the three gaps (global threshold: GBM 0.663, Bio_ClinicalBERT 0.512):
| Partition used for thresholds | GBM: sum \|gaps\| / released | Bio_ClinicalBERT: sum \|gaps\| / released |
|---|---|---|
| Global threshold (no groups) | 0.663 / 63.4% | 0.512 / 62.8% |
| Arrival mode (needs a clinical attribute) | 0.216 / 42.6% | 0.168 / 46.4% |
| Complaint specificity, hand-listed terms | 0.326 / 49.8% | 0.232 / 49.8% |
| Complaint specificity, vocabulary learned on 2008-13 only | 0.437 / 47.3% | 0.307 / 47.3% |
| Model's own S0 risk quintiles | 0.378 / 48.4% | 0.165 / 37.4% |
| Word count only | 0.701 / 62.3% | 0.571 / 63.1% |
| Unsupervised text clusters (k = 8) | 0.618 / 62.7% | 0.498 / 62.0% |
* **Evaluate only gaps outside the partition.** Within the grouping used for thresholds, equal miss rates hold by construction (Mondrian conformal), so the vague-complaint gap 'closing' (GBM 0.129 -> -0.004 hand-listed; 0.023 learned-vocabulary) is not evidence by itself; the learned-vocabulary figure is the less circular one.
  Gaps on attributes outside the partition (tau = 1, `results/review_fixes_report.txt`), GBM / Bio_ClinicalBERT: walk-in minus ambulance 0.408 / 0.289 (global) -> 0.189 / 0.120 (specificity groups) but only 0.322 / 0.233 once 'transfer' and 'code' are removed from the term list;
  age under 40 minus 80+ 0.126 / 0.111 -> 0.133 / 0.110 (unchanged); female minus male 0.023 / 0.030 -> 0.025 / 0.017 (unchanged). Efficiency 49.8% (original) or 57.2% (without process cues) vs 63% global.
  So complaint-specificity groups mostly help the walk-in gap, partly through proxy cues, and leave the age and sex gaps alone. The hand-listed terms were chosen after test-period error analysis (circular); the learned-vocabulary variant uses 2008-13 only.
* Word count and unsupervised topic clusters do not help: the useful language grouping is "does the complaint name a high-risk finding", not complaint length or topic.
* No partition is free: arrival-based groups give the most equity per patient released but need arrival mode; grouping by the model's own score closes gaps for Bio_ClinicalBERT at the largest efficiency cost. Partial pooling (tau = 0.5) recovers about half the vague-complaint gap for about 4 points of efficiency.

### 4.6 Statistical hardening and figures
* **Multiple comparisons.** All 9 subgroup contrasts (arrival, age band, sex, complaint specificity, each against its reference group, critical patients only, cross-fitted thresholds) are tested with Fisher's exact test and corrected across the family: **9 of 9 survive Holm-Bonferroni and Benjamini-Hochberg at 0.05 for both GBM and Bio_ClinicalBERT** (`results/stats_hardening_report.txt`).
  Effect sizes are large for the headline gaps: walk-in vs ambulance risk difference +0.41 (GBM) / +0.29 (Bio_ClinicalBERT), Cohen's h 1.15 / 0.86; vague (3+ words, no term) vs named complaints +0.16 / +0.16, h 0.68 / 0.62. Sex (h about 0.11-0.14) and age 65-79 vs 40-64 (h about 0.08) are significant but small, and should be read as small effects.
  Caveat: Fisher's test treats stays as independent given a shared threshold; the intervals in 4.3 (bootstrap over stays) are the primary uncertainty statement.
* **Figures** (`figures/`): `fig1_subgroup_miss.png` (subgroup miss rates with bootstrap CIs), `fig2_frontier.png` (equity-efficiency frontier, tau 0 to 1), `fig3_probes.png` (evidence asymmetry and wording edits, 3 seeds). Regenerate with `scripts/make_figures.py`.

### 4.7 Fixes after independent review (`scripts/hardening2.py`, `results/hardening2_report.txt`)
* **Score ties.** Bio_ClinicalBERT trajectory scores saturate (about 7% distinct values), so exact ties sit at the threshold. Random tie-breaking (`conformal.break_ties`, tested) moves the overall miss at alpha 0.05 from 5.03% to 4.96% (GBM) and 5.07% to 5.00% (Bio_ClinicalBERT): ties were slightly anti-conservative, now removed.
* **Bootstrap without calibration/evaluation overlap** (stays assigned to a half before resampling within halves). Intervals widen but conclusions stand: walk-in miss GBM 42.3% [29.6, 52.6], Bio_ClinicalBERT 32.1% [22.3, 43.3]; ambulance 1.8% [0.7, 3.2] / 3.0% [1.6, 4.6]; walk-in minus ambulance gap +0.41 [0.29, 0.50] / +0.29 [0.20, 0.40];
  vague (2 words) minus named gap +0.13 [0.07, 0.20] / +0.12 [0.06, 0.18]. These supersede the tighter intervals in 4.3 (which ignored this overlap and so were slightly too narrow).
* **Odds ratios averaged over 100 cross-fit splits, intervals from a nested bootstrap that re-fits the threshold** (GBM / Bio_ClinicalBERT; reference ambulance/other, 40-64, male, named term): walk-in 33.9 [20.5, 59.9] / 9.6 [6.9, 14.0]; under 40 5.7 [3.5, 9.2] / 3.4 [2.5, 5.1]; female 2.2 [1.6, 3.3] / 2.4 [1.8, 3.3]; no named term 7.5 [4.8, 12.9] / 6.0 [4.0, 9.0] (with 'transfer'/'code' counted as named terms, see 4.3);
  age 80+ 0.48 [0.26, 0.92] / 0.57 [0.33, 0.98]; age 65-79 0.62 [0.39, 1.05] / 0.64 [0.42, 0.99], i.e. the 65-79 effect is borderline once threshold uncertainty is included.
* **Fisher tests** with median p over 100 splits: 9 of 9 contrasts still survive Holm and BH, but the weakest (age 65-79, Holm p 0.04) is only marginal. The large effects (arrival, under 40, sex, complaint specificity) are unaffected.

## 5. Limitations
* All subgroup and repair results use a random half/half split inside 2017-19 ('recent-label' calibration), which is exchangeable and assumes no drift within the window. Cohort eligibility excludes stays where the patient left without being seen or eloped (11,865 of 425,087). 'Critical' is 6.6% of the full cohort and 8.6% in the deduplicated test period. Fisher tests treat stays as independent given a shared threshold. (Bootstrap overlap, single-split odds ratios and score ties were fixed after review: see 4.7.)
* One hospital, retrospective; period groups are three-year windows, not true dates; no follow-up for discharged patients; no clinician review of the "critical" definition or the release rule (a research construct, not a clinical protocol).
* The staged text is templated; the real language is a 2-3 word complaint, where language models offer no advantage over character n-grams. Claims about "language understanding" are correspondingly modest.
* Probe results and the subgroup comparison for fine-tuned models are seed 0, except the Bio_ClinicalBERT probes, which use 3 seeds. Small groups (Asian, Hispanic: about 100-140 critical cases) are not interpreted.
* Group-specific thresholds raise ethical questions (they trade efficiency for equal miss rates and can use sensitive attributes); the language-defined variant avoids demographic inputs but is a research demonstration only.
* ModernBERT could not be run reliably on this machine and is omitted; the zero-shot LLM results are one small model and two prompts.

## 6. Reproducing
Core: `build_cohort.py`, `run_baseline.py`, `run_drift*.py`, `run_recent_recal.py`, `run_pac.py`. Language models: `prep_text_data.py`, `finetune_text.py`, `compare_scorers.py`, `seed_analysis.py`; complaint-only: `prep_complaint_data.py`,
`complaint_baselines.py`, `finetune_complaint.py`, `analyze_complaint.py`, `attribution.py`; probes: `make_probe_sets.py`, `probe_gbm.py`, `score_probes.py`, `analyze_probes.py`, `probe_seeds.py`; hardening and figures: `stats_hardening.py`, `review_fixes.py`, `hardening2.py`, `make_figures.py`;
audits: `robust_stats.py`, `language_groups.py`, `calibration_report.py`. Committed copies of the reports are in `results/`; running the scripts rewrites them under `outputs/`. Tests: `python -m pytest tests -q`. On this Windows machine, run one heavy GPU job at a time.
