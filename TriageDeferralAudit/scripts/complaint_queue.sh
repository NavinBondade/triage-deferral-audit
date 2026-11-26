#!/usr/bin/env bash
# Complaint-only language models: BioBERT and Bio_ClinicalBERT, 3 seeds each, alternating. One heavy job at a time, retry once.
cd "$(dirname "$0")/.." || exit 1
LOG=outputs/complaint_queue.log
PY=./.venv/Scripts/python.exe
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
run() {  # family model seed
  name="$1_c$3"
  for attempt in 1 2; do
    say "complaint-only fine-tune $name (attempt $attempt)"
    $PY scripts/finetune_complaint.py --model "$2" --cased --name "$name" --seed "$3" > "outputs/finetune_complaint_$name.log" 2>&1
    if grep -q "total minutes" "outputs/finetune_complaint_$name.log"; then say "$name done: $(grep 'AUROC' outputs/finetune_complaint_$name.log)"; sleep 20; return 0; fi
    say "$name failed (attempt $attempt)"; sleep 60
  done
  return 1
}
for s in 0 1 2; do
  run clinicalbert emilyalsentzer/Bio_ClinicalBERT $s
  run biobert dmis-lab/biobert-base-cased-v1.2 $s
done
python scripts/analyze_complaint.py > outputs/complaint_report.txt 2>&1 && say "complaint_report written" || say "complaint_report FAILED"
say "COMPLAINT QUEUE FINISHED"
