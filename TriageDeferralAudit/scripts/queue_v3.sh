#!/usr/bin/env bash
# Queue v3: Bio_ClinicalBERT (pretrained on MIMIC notes) vs BioBERT (PubMed). One heavy job at a time, pauses between steps
# so Windows can release memory (commit headroom is small: other programs use ~32 GB of ~40 GB).
cd "$(dirname "$0")/.." || exit 1
LOG=outputs/overnight_queue3.log
PY=./.venv/Scripts/python.exe
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "fine-tuning clinicalbert (emilyalsentzer/Bio_ClinicalBERT, cased)"
$PY scripts/finetune_text.py --model emilyalsentzer/Bio_ClinicalBERT --cased --name clinicalbert --epochs 2 --batch 32 --accum 1 \
    --max-len 224 --eval-batch 64 > outputs/finetune_clinicalbert.log 2>&1
if ! grep -q "total minutes" outputs/finetune_clinicalbert.log; then say "clinicalbert FAILED (see outputs/finetune_clinicalbert.log)"; say "QUEUE3 FINISHED"; exit 1; fi
say "clinicalbert done: $(grep 'AUROC by stage' outputs/finetune_clinicalbert.log)"
sleep 30

OK=1
for attempt in 1 2 3; do
  $PY scripts/score_probes.py --name clinicalbert > outputs/score_probes_clinicalbert.log 2>&1 && { say "probe scoring clinicalbert done"; OK=0; break; }
  say "probe scoring attempt $attempt failed; retrying after pause"; sleep 60
done
python scripts/compare_scorers.py biobert clinicalbert > outputs/compare_all.txt 2>&1 && say "compare_all written" || say "compare_all FAILED"
if [ $OK -eq 0 ]; then
  python scripts/analyze_probes.py biobert clinicalbert > outputs/probe_report.txt 2>&1 && say "probe_report written (biobert + clinicalbert)" || say "probe_report FAILED"
  python scripts/analyze_cf_floor.py biobert clinicalbert > outputs/cf_floor_report.txt 2>&1 && say "cf_floor_report written"
fi
say "QUEUE3 FINISHED"
