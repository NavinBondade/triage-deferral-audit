#!/usr/bin/env bash
# Final GPU queue (one heavy GPU job at a time; retry once; CPU analyses are run by me alongside).
#  1) complaint-only seeds 1,2 for Bio_ClinicalBERT and BioBERT (ClinicalBERT seed 1 keeps its checkpoint)
#  2) token attribution on the saved complaint-only checkpoint
#  3) staged Bio_ClinicalBERT seeds 1,2 (checkpoint kept) -> probe scoring -> checkpoint deleted
#  4) analyses that depend on all of the above
cd "$(dirname "$0")/.." || exit 1
LOG=outputs/final_queue.log
PY=./.venv/Scripts/python.exe
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

complaint() {  # family model seed extra
  name="$1_c$3"
  for a in 1 2; do
    say "complaint-only $name (attempt $a)"
    $PY scripts/finetune_complaint.py --model "$2" --cased --name "$name" --seed "$3" $4 > "outputs/finetune_complaint_$name.log" 2>&1
    if grep -q "total minutes" "outputs/finetune_complaint_$name.log"; then say "$name done: $(grep AUROC outputs/finetune_complaint_$name.log)"; sleep 15; return 0; fi
    say "$name failed (attempt $a)"; sleep 60
  done; return 1
}
staged() {  # name seed
  for a in 1 2; do
    say "staged clinicalbert $1 seed $2 (attempt $a)"
    $PY scripts/finetune_text.py --model emilyalsentzer/Bio_ClinicalBERT --cased --name "$1" --seed "$2" --epochs 2 --batch 32 --accum 1 \
        --max-len 224 --eval-batch 64 > "outputs/finetune_$1.log" 2>&1
    if grep -q "total minutes" "outputs/finetune_$1.log"; then
      say "$1 done: $(grep 'AUROC by stage' outputs/finetune_$1.log)"; sleep 20
      for b in 1 2 3; do $PY scripts/score_probes.py --name "$1" > "outputs/score_probes_$1.log" 2>&1 && { say "probes $1 done"; rm -rf "outputs/ckpt_$1"; return 0; }; say "probes $1 attempt $b failed"; sleep 45; done
      return 1
    fi
    say "$1 failed (attempt $a)"; sleep 90
  done; return 1
}

complaint clinicalbert emilyalsentzer/Bio_ClinicalBERT 1 "--save-ckpt"
complaint biobert dmis-lab/biobert-base-cased-v1.2 1 ""
complaint clinicalbert emilyalsentzer/Bio_ClinicalBERT 2 ""
complaint biobert dmis-lab/biobert-base-cased-v1.2 2 ""
if [ -d outputs/ckpt_complaint_clinicalbert_c1 ]; then
  $PY scripts/attribution.py --ckpt outputs/ckpt_complaint_clinicalbert_c1 > outputs/attribution.log 2>&1 && say "attribution done" || say "attribution FAILED (see outputs/attribution.log)"
fi
staged clinicalbert_p1 1
staged clinicalbert_p2 2
python scripts/analyze_complaint.py > outputs/complaint_report.txt 2>&1 && say "complaint_report written" || say "complaint_report FAILED"
[ -f scripts/probe_seeds.py ] && { python scripts/probe_seeds.py > outputs/probe_seeds_report.txt 2>&1 && say "probe_seeds_report written" || say "probe_seeds FAILED"; }
say "FINAL QUEUE FINISHED"
