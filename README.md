# **Language-Sensitive Failures in Calibrated Deferral for Emergency Triage**

## **1. Introduction**

An emergency-department (ED) triage assistant that releases patients it judges low-risk needs a stated limit on how often it releases a critically ill patient. We attach a trajectory-level conformal release rule to scorers that read staged clinical information, and ask what language models change about its behaviour.

The rule meets its target on real data (4.95% of critical patients missed for a 5% target), but the guarantee is an average over people. It drifts across years and, more importantly, hides large subgroup gaps. Critical patients who arrive on foot are missed 42.4% of the time, against 1.8% for ambulance arrivals. Patients under 40, female patients and patients whose complaint names no high-risk finding are also released more often, and each gap persists after adjustment. Fine-tuned clinical language models (BioBERT, Bio_ClinicalBERT) are only slightly better than a structured model, and on the chief complaint alone, the one genuine free-text field, they match a character n-gram logistic regression. They do not close the gaps.

Section 2 describes the data and the labels, Section 3 the release rule, and Section 4 the evaluation design. Sections 5 to 9 report the results: the guarantee and its drift, the language-model comparison, who is missed, how the models treat evidence and wording, and a repair that uses no demographic attribute. Sections 10 to 12 discuss what the results do and do not show.

## **2. Data and Labels**

We use MIMIC-IV-ED v2.2 (425,087 stays from one Boston hospital) linked to MIMIC-IV, which gives 413,222 eligible stays. A patient is **critical** if admitted to an ICU within 24 hours, or dead in the ED or within 24 hours (6.6% of the cohort). The label is outcome-based and never uses the triage nurse's acuity score. Splits follow the patient anchor-year group: training 2008-13, calibration 2014-16 and deployment 2017-19, with one stay per patient in calibration and test.

Information arrives in four stages. S0 holds age, sex, arrival mode and chief complaint. S1 adds triage vitals, S2 adds first-hour vitals, and S3 adds three-hour vitals and medications.

**The text is mostly not text.** The staged input given to language models is a template rendering of structured fields. The only genuine free text is the chief complaint, which averages 2.3 to 2.7 words. Claims about language understanding therefore rest on the complaint-only experiments (Sections 6 and 8).

## **3. Method**

A scorer gives P(critical) at each stage. The rule releases a patient at the first stage where the score falls below a threshold lambda times a stage weight g_t. "Ever released" is then equivalent to min over t of s_t / g_t being at most lambda, so a split-conformal quantile taken over critical calibration cases controls the probability that a critical patient is ever released, across all stages. Calibrating each stage separately lets misses accumulate; the single trajectory-level statistic does not.

We add three variants: a high-probability (PAC) version using binomial order statistics, rolling recalibration on recent labelled cases, and group-conditional (Mondrian) thresholds interpolated with the global threshold by a weight tau (0 is global, 1 is fully group-specific). Figure 1 summarises the pipeline. Safety comes from calibration, and the scorer decides only how many patients can be released. For this reason we always report the share of non-critical patients released next to the miss rate, since a rule that defers everyone is trivially safe.

<p align="center">
  <img src="TriageDeferralAudit/figures/fig_pipeline.png" alt="Figure 1: study pipeline" width="760">
</p>

<p align="center"><b>Figure 1.</b> <i>Study pipeline. Staged scorers feed a trajectory-level conformal release rule (highlighted), whose release and defer decisions are then audited by subgroup, probe, attribution and repair analyses.</i></p>

## **4. Evaluation Design**

Scorers are a gradient-boosted model (GBM), bag-of-words and character 3-5-gram logistic regressions, a demographics-only model, fine-tuned BioBERT and Bio_ClinicalBERT (three seeds each), and a zero-shot 3B language model run locally. Subgroup results use a random half-and-half split inside 2017-19 ("recent-label" calibration) at alpha 0.05, with bootstrap intervals over stays. Because that bootstrap ignored overlap between the calibration and evaluation halves, Section 7 reports intervals recomputed with stays assigned to a half before resampling, and these supersede the tighter ones. Score ties are broken at random. Language-model results are means over three training seeds unless stated. Subgroup contrasts are tested with Fisher's exact test and corrected across the family (Holm-Bonferroni and Benjamini-Hochberg).

## **5. The Guarantee, Drift and What Fixes Drift**

<div align="center">

| Setting | Miss rate |
|---|---|
| Exchangeable control, alpha 0.05 (0.10) | 4.95% (9.91%) |
| Calibrate each stage separately, 2014-16 to 2017-19, alpha 0.05 (0.10) | 10.1% (17.2%) |
| Trajectory-level rule, same split, alpha 0.05 (0.10) | 6.0% (10.4%) |
| Trajectory-level rule, calibrate 2014-16, deploy 2017-19, bootstrap mean | 5.89% (90% interval 5.0-6.8%) |
| Same, with covariate-shift weighting | 6.70% |
| Recalibrate on the latest 100 or more critical cases | about 4.9% |

</div>

<p align="center"><b>Table 1.</b> <i>Miss rate among critical patients under different calibration choices, structured scorer. The target is alpha. The control splits the 2014-16 calibration period in half; the other rows calibrate on 2014-16 and deploy on 2017-19. Means are from 2,000 bootstrap replicates, except the two single-split rows (stage-by-stage and trajectory-level on the same split).</i></p>

Covariate-shift weighting made drift worse, and a drift budget estimated from a past transition failed: the ratio of miss rate to target was 0.78, 0.89 and 1.18 across transitions. Recalibrating on recent labelled cases restores the target on average, and the PAC variant cuts the share of runs above the target from about 45% to 4-11%. The price depends on how many recent critical cases are available: 4-8 points fewer non-critical patients released with 250 to 1,000 cases, and 18 points with 100. Over three seeds, drift is similar for all scorers (static-calibration miss: GBM 5.91% +- 0.13, BioBERT 5.83% +- 0.23, Bio_ClinicalBERT 5.39% +- 0.36; Welch p = 0.64 and 0.12 against GBM). With n = 3 per group this is an absence of a detected difference, not evidence of equivalence. An early single-run hint that text models drift less was an optimistic draw.

## **6. Do Fine-Tuned Clinical Language Models Help?**

On staged information the answer is "slightly". AUROC at S3 is 0.9332 +- 0.0003 for GBM, 0.9389 +- 0.0004 for BioBERT and 0.9381 +- 0.0002 for Bio_ClinicalBERT. Efficiency under recent-label calibration is the same, with 63.2-63.8% of non-critical patients released at alpha 0.05. A zero-shot llama3.2:3b collapses at later stages (S3 AUROC 0.68), a red-flag checklist prompt made it worse (0.57), and stacking it with GBM added nothing.

<div align="center">

| Model | AUROC | Non-critical released at alpha 0.05 |
|---|---|---|
| Demographics only (age, sex, arrival; no text) | 0.844 | 49.3% |
| Bag-of-words logistic regression | 0.874 | 46.5% |
| Character 3-5-gram logistic regression | 0.878 | 48.9% |
| BioBERT, complaint only (3 seeds) | 0.8766 +- 0.0012 | 47.2% +- 1.0 |
| Bio_ClinicalBERT, complaint only (3 seeds) | 0.8776 +- 0.0010 | 45.3% +- 1.7 |
| Structured GBM at S0 (3 seeds) | 0.894 +- 0.001 | 57.7% |

</div>

<p align="center"><b>Table 2.</b> <i>Chief complaint only, 2017-19, the one genuine free-text field.</i></p>

On the one field that is real text, fine-tuned clinical language models are no better than a character n-gram model, and the text-only models release slightly fewer non-critical patients than demographics alone (45-47% against 49%) at the same safety level. The text adds ranking information but no efficiency.

## **7. Who Is Missed**

<p align="center">
  <img src="TriageDeferralAudit/figures/fig1_subgroup_miss.png" alt="Figure 2: subgroup miss rates" width="760">
</p>

<p align="center"><b>Figure 2.</b> <i>Miss rate among critical patients by subgroup under one global threshold (alpha 0.05, recent-label calibration), with bootstrap intervals, for the structured scorer and Bio_ClinicalBERT.</i></p>

<div align="center">

| Group | Critical cases | GBM miss | Bio_ClinicalBERT miss |
|---|---|---|---|
| Walk-in arrivals | 437 | 42.4% | 32.1% |
| Ambulance arrivals | 2,957 | 1.8% | 2.9% |
| Age under 40 | 688 | 14.3% | 13.4% |
| Age 80+ | 1,072 | 1.7% | 2.3% |
| Female / male | 2,123 / 2,670 | 6.3% / 4.0% | 6.6% / 3.6% |
| Complaint names a high-risk term | 3,219 | 0.7% | 1.2% |
| 3+ words, no named term | 712 | 17.0% | 16.8% |
| 2 words | 487 | 13.6% | 12.4% |
| 1 word or empty | 375 | 7.6% | 5.7% |

</div>

<p align="center"><b>Table 3.</b> <i>Subgroup miss rates among critical patients under one global threshold. Complaint rows use the original hand-listed term set; see the text for the corrected figures.</i></p>

With stays assigned to a half before resampling, the walk-in miss is 42.3% [29.6, 52.6] for GBM and 32.1% [22.3, 43.3] for Bio_ClinicalBERT, against 1.8% [0.7, 3.2] and 3.0% [1.6, 4.6] for ambulance arrivals. The walk-in minus ambulance gap is +0.41 [0.29, 0.50] and +0.29 [0.20, 0.40].

**The complaint gap is real but smaller than first reported.** The term set included "transfer" and "code", which mark inter-facility transfer and code status and not clinical findings. Removing them (the named share of visits falls from 20.1% to 7.0%) gives a named-complaint miss of 0.9% (GBM) and 0.4% (Bio_ClinicalBERT) against 7.6% and 8.9% for three or more words without a term. The gap is therefore about 7-9% against under 1%, not 13-17% against 0.7%, and the larger figure partly reflects a transfer-status proxy. Complaint length does not explain it: complaints of three or more words with no named finding are missed as often as two-word ones.

**The gaps overlap but persist after adjustment.** Walk-in arrivals under 40 are missed 81% of the time with GBM (n = 93). Adjusted odds ratios that a critical patient is released, averaged over 100 cross-fit splits (reference: ambulance or other arrival, age 40-64, male, named term; GBM / Bio_ClinicalBERT): walk-in 33.9 [20.5, 59.9] / 9.6 [6.9, 14.0]; under 40, 5.7 [3.5, 9.2] / 3.4 [2.5, 5.1]; female 2.2 [1.6, 3.3] / 2.4 [1.8, 3.3]; no named term 7.5 [4.8, 12.9] / 6.0 [4.0, 9.0]. These are audit associations, not causal claims.

**The findings do not depend on the outcome definition.** Across ICU windows of 12, 24 and 48 hours and "any ICU or in-hospital death", the walk-in miss is 37-44% (GBM) and 27-34% (Bio_ClinicalBERT), and the ambulance miss is 1.3-2.3% and 2.7-3.3%.

**The gaps are not caused by weak ranking.** Within-group AUROC is 0.78-0.86 in every complaint-specificity group. The scores carry each group's base rate, so one global threshold releases critical patients from low-base-rate groups. All nine subgroup contrasts survive Holm-Bonferroni and Benjamini-Hochberg at 0.05 for both scorers. The weakest, age 65-79, is borderline once threshold uncertainty is included (Holm p about 0.04), and the sex effect is significant but small (Cohen's h about 0.11-0.14). Race-group gaps (for example Black 10.5% against White 5.5%) are audit-only, because the groups are small and overlap with age and arrival mix.

## **8. What the Models Do with Evidence and Wording**

<p align="center">
  <img src="TriageDeferralAudit/figures/fig3_probes.png" alt="Figure 3: evidence and wording probes" width="560">
</p>

<p align="center"><b>Figure 3.</b> <i>Response of the fine-tuned models to counterfactual evidence flips and to meaning-preserving wording edits (Bio_ClinicalBERT, three seeds).</i></p>

Probes below are for Bio_ClinicalBERT over three seeds unless stated.

**Evidence is weighed asymmetrically.** When the newest stage's vitals are set to clearly abnormal or normal, all models rank abnormal above normal in 98-100% of cases. Abnormal vitals raise the logit by +3.6 to +5.9, whereas normal vitals lower it by only 0.3 to 0.7. For Bio_ClinicalBERT the abnormal shift is +5.51, +4.24 and +3.60 at stages 1, 2 and 3, against -0.73, -0.25 and -0.31 for normal. A floor effect explains part of this, but not all: for mid-risk patients (0.2-0.5) abnormal vitals raise scores by about 0.5-0.65 and normal vitals lower them by 0.06-0.15. The fine-tuned models respond less to late reassurance than GBM at S2 and S3.

**Casing and typos matter to cased models.** GBM and the n-gram models are invariant to casing, and the cased language models are not. Upper-casing the complaint cuts staged AUROC by about 0.009 (0.924 to 0.915) and complaint-only AUROC by 0.006-0.009. In staged probes the miss rate at a threshold calibrated on clean text rises from 5.7% +- 0.4 to 6.3% +- 0.3 under upper-casing and 6.7% +- 0.5 under typos. The AUROC drop is the robust result. The miss-rate shift of 0.6 to 1.0 points lies within about 1.5 seed standard deviations with n = 3 and no paired test, so we treat it as suggestive. Abbreviation edits and reordering change nothing meaningful.

**Which words carry the score.** In leave-one-word-out attribution (Bio_ClinicalBERT, complaint only, 8,000 complaints of two or more words, 127 words with n at least 30), the effect of each word on the logit correlates with a bag-of-words coefficient at Spearman rho = 0.72 (121 words). Named-emergency words average +0.72 logits against -0.08 for generic symptom words such as pain, back, leg and dizziness. Generic words barely move the score, which is the mechanism behind the complaint gap. The method cannot detect compositional use, rho = 0.72 leaves about half of the rank variance unexplained, and it is one seed with a post-hoc nine-word set, so we make no claim about deeper semantics.

## **9. A Language-Defined Repair**

<p align="center">
  <img src="TriageDeferralAudit/figures/fig2_frontier.png" alt="Figure 4: equity-efficiency frontier" width="520">
</p>

<p align="center"><b>Figure 4.</b> <i>Equity-efficiency frontier as thresholds move from global (tau = 0) to group-specific (tau = 1), for several partitions.</i></p>

<div align="center">

| Partition used for thresholds | GBM: sum of gaps / released | Bio_ClinicalBERT: sum of gaps / released |
|---|---|---|
| Global threshold | 0.663 / 63.4% | 0.512 / 62.8% |
| Arrival mode (needs a clinical attribute) | 0.216 / 42.6% | 0.168 / 46.4% |
| Complaint specificity, hand-listed terms | 0.326 / 49.8% | 0.232 / 49.8% |
| Complaint specificity, vocabulary learned on 2008-13 only | 0.437 / 47.3% | 0.307 / 47.3% |
| Model's own S0 risk quintiles | 0.378 / 48.4% | 0.165 / 37.4% |
| Word count only | 0.701 / 62.3% | 0.571 / 63.1% |
| Unsupervised text clusters (k = 8) | 0.618 / 62.7% | 0.498 / 62.0% |

</div>

<p align="center"><b>Table 4.</b> <i>Sum of the three gaps (arrival, age, sex) and share of non-critical patients released, tau = 1, recent-label calibration, 100 splits. Global threshold: GBM 0.663, Bio_ClinicalBERT 0.512.</i></p>

Within the partition used for thresholds, equal miss rates hold by construction, so a closed complaint gap is not evidence by itself. We therefore evaluate gaps outside the partition. The walk-in minus ambulance gap falls from 0.408 to 0.189 (GBM) and from 0.289 to 0.120 (Bio_ClinicalBERT), but only to 0.322 and 0.233 once "transfer" and "code" are removed from the term list. The age gap (under 40 minus 80+, 0.126 to 0.133 for GBM) and the sex gap (0.023 to 0.025) are unchanged. Efficiency falls from 63% to 49.8%, or to 57.2% without the process cues. Word count and unsupervised clusters do not help: the useful grouping is whether the complaint names a high-risk finding, not its length or topic. The hand-listed terms were chosen after test-period error analysis and are therefore circular, and the learned-vocabulary variant is the less circular check. No partition is free. Arrival-based groups give the most equity per patient released but need an attribute that is itself clinical, and grouping by the model's own score closes gaps for Bio_ClinicalBERT at the largest efficiency cost.

## **10. Discussion**

The guarantee holds as stated and still fails some patients, because a limit on the average miss rate says nothing about how misses are distributed. Better language modelling did not change that. The gaps arise from a single threshold applied to groups with different base rates, not from weak discrimination within a group, so a stronger scorer cannot fix them. The language finding is narrower and more useful. A complaint that names a high-risk finding is rarely missed, whereas a vague one is missed far more often, and the models appear to use words much as a bag-of-words lexicon does. The models also weigh alarming evidence far more than reassuring evidence, and cased models are sensitive to how a complaint is typed.

The repair shows a trade, not a fix. Thresholds grouped by complaint specificity use no demographic attribute, and they reduce the walk-in gap partly through proxy cues while leaving age and sex gaps untouched, at a cost of 13-16 points of efficiency. Who bears the remaining risk, and who decides, is a question for clinicians, patients and regulators more than for the model.

## **11. Contributions**

1. An "ever-released over the trajectory" guarantee conditional on critical cases, applied to staged ED triage, with measured stage-wise overshoot under drift (10.1% when each stage is calibrated separately, against 6.0% for the trajectory-level rule on the same split).
2. Evidence on what breaks the guarantee on real data: temporal drift, with two negative results (covariate-shift weighting and drift budgets).
3. A subgroup and linguistic audit with bootstrap intervals, adjusted odds ratios and outcome-definition sensitivity.
4. A comparison of fine-tuned clinical language models with structured, n-gram and demographic baselines over seeds, on staged text and on the real free text.
5. Controlled language probes: counterfactual evidence flips and meaning-preserving wording edits.
6. A language-defined grouping repair, with an account of when it works.

Not new: split-conformal and PAC bounds, rolling recalibration, a single threshold controlling a sequence (Jazbec et al., 2024), whole-episode binomial guarantees in clinical sequences (Wu and Rus, 2026), and the release-side metric P(release | critical) (Li et al., 2026). The novelty is the empirical, language-focused audit and repair.

## **12. Limitations**

Subgroup and repair results use a random half-and-half split inside 2017-19, which is exchangeable and assumes no drift within the window. The cohort excludes stays where the patient left without being seen or eloped (11,865 of 425,087). The data come from one hospital, retrospective, with three-year period windows and no follow-up for discharged patients. No clinician reviewed the definition of "critical" or the release rule, which is a research construct and not a clinical protocol. The staged text is templated, and on the one genuine free-text field language models offer no advantage over character n-grams, so claims about language understanding are modest. Probe results and the subgroup comparison for fine-tuned models are seed 0, except the Bio_ClinicalBERT probes, which use three seeds. Small groups (Asian, Hispanic; about 100-140 critical cases) are not interpreted. Group-specific thresholds raise ethical questions, because they trade efficiency for equal miss rates and can use sensitive attributes. The language-defined variant avoids demographic inputs but is a research demonstration only. ModernBERT could not be run reliably on our hardware and is omitted, and the zero-shot results come from one small model and two prompts.

## **13. Repository Layout and Reproduction**

```
README.md                        this file
LICENSE                          MIT
TriageDeferralAudit/
  requirements.txt
  docs/PROJECT_SUMMARY.md        full write-up with every number and its caveat
  src/seqtriage/                 conformal rule, drift handling, probes, audit, data, baselines
  scripts/                       experiments (run order below) and resumable GPU queue runners (*.sh)
  tests/                         17 tests
  results/                       aggregate text reports and JSON summaries (no patient-level rows)
  figures/                       the figures above
  data/                          not included; see data access
  outputs/                       written by the scripts; git-ignored
  checkpoints/                   fine-tuned models; git-ignored
```

<div align="center">

| Step | Scripts | Produces |
|---|---|---|
| 1. Cohort and labels | `build_cohort.py` | staged cohort |
| 2. Structured baseline and conformal rule | `run_baseline.py`, `run_pac.py`, `gbm_seeds.py` | `baseline_results.json`, `pac_report.txt` |
| 3. Drift | `run_drift.py`, `run_drift_bootstrap.py`, `run_drift_budget.py`, `run_recent_recal.py`, `bootstrap_static_drift.py` | `drift_results.json`, `drift_budget_results.json`, `drift_bootstrap_report.txt`, `recent_recal_report.txt` |
| 4. Language models, staged text | `prep_text_data.py`, `finetune_text.py`, `compare_scorers.py`, `seed_analysis.py`, `run_llm.py`, `analyze_llm.py`, `analyze_combo.py` | `compare_all.txt`, `seed_report.txt` |
| 5. Chief complaint only | `prep_complaint_data.py`, `complaint_baselines.py`, `finetune_complaint.py`, `analyze_complaint.py`, `attribution.py` | `complaint_report.txt`, `attribution_report.txt` |
| 6. Probes | `make_probe_sets.py`, `probe_gbm.py`, `score_probes.py`, `analyze_probes.py`, `analyze_cf_floor.py`, `probe_seeds.py` | `probe_report.txt`, `cf_floor_report.txt`, `probe_seeds_report.txt` |
| 7. Audits and repair | `analyze_subgroups.py`, `robust_stats.py`, `language_groups.py`, `calibration_report.py`, `analyze_missed_text.py` | `robust_report.txt`, `language_groups_report.txt` |
| 8. Hardening and figures | `stats_hardening.py`, `review_fixes.py`, `hardening2.py`, `make_figures.py`, `make_pipeline_figure.py` | `stats_hardening_report.txt`, `hardening2_report.txt`, `figures/` |

</div>

<p align="center"><b>Table 5.</b> <i>Run order.</i></p>

`embed_complaints.py` is an exploratory embedding experiment that did not finish and feeds no reported result.

Setup uses Python 3.10 or later:

```
cd TriageDeferralAudit
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
python -m pytest tests -q
```

Fine-tuning needs a GPU. The `.sh` runners in `scripts/` chain the training and analysis steps and write logs to `outputs/`. Run one heavy GPU job at a time.

**Data access.** MIMIC-IV-ED v2.2 and MIMIC-IV are available from PhysioNet after credentialing and signing the data use agreement. They are not included here, and neither are model checkpoints, scores or any other file derived from them at patient level. Place the ED tables so that `scripts/build_cohort.py` and `scripts/robust_stats.py` find them (they expect `data/raw/mimic-iv-ed/x/mimic-iv-ed-2.2/ed`), and set the environment variable `MIMIC_IV_HOSP_DIR` to the folder with the MIMIC-IV hosp tables. No clinical text was sent to any external service; language-model runs used local models only.

## **14. References**

1. Jazbec, M., Timans, A. et al. (2024). Fast yet Safe: Early-Exiting with Risk Control. Advances in Neural Information Processing Systems 37 (NeurIPS 2024). arXiv:2405.20915.
2. Wu and Rus (2026). Safe to Stop? Risk-Constrained Stopping for Sequential Clinical Diagnosis Agents. arXiv:2609.09678.
3. Li, C. et al. (2026). A Deployment Audit of Release-Side Risk in Conformal Triage under Prevalence Shift. Proceedings of Machine Learning Research 329 (COPA 2026). arXiv:2605.20956.
4. Vovk, V. (2012). Conditional validity of inductive conformal predictors. Asian Conference on Machine Learning.
5. Park, S. et al. (2020). PAC confidence sets for deep neural networks via calibrated prediction. International Conference on Learning Representations.
6. Angelopoulos, A. N. et al. (2021). Learn then Test: Calibrating predictive algorithms to achieve risk control. arXiv:2110.01052.
7. Lee, J. et al. (2020). BioBERT: a pre-trained biomedical language representation model for biomedical text mining. Bioinformatics 36(4).
8. Alsentzer, E. et al. (2019). Publicly available clinical BERT embeddings. Clinical NLP Workshop.
9. Johnson, A. et al. (2023). MIMIC-IV-ED (version 2.2). PhysioNet.
10. Johnson, A. et al. (2023). MIMIC-IV, a freely accessible electronic health record dataset. Scientific Data 10.

## **Author**

Navin Bondade. Released under the MIT licence (see `LICENSE`).
