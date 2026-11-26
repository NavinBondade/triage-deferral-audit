#!/usr/bin/env bash
# Queue v4: seed repeats (seeds 1, 2) for BioBERT and Bio_ClinicalBERT, alternating. One heavy job at a time; pause between jobs.
# Each run: fine-tune -> checkpoint -> scores_<name>.npz. Then the seed analysis. A failed run is retried once.
cd "$(dirname "$0")/.." || exit 1
LOG=outputs/overnight_queue4.log
PY=./.venv/Scripts/python.exe
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

run() {  # family model extra seed
  name="$1_s$4"
  for attempt in 1 2; do
    say "fine-tuning $name (attempt $attempt)"
    $PY scripts/finetune_text.py --model "$2" $3 --name "$name" --seed "$4" --epochs 2 --batch 32 --accum 1 --max-len 224 \
        --eval-batch 64 > "outputs/finetune_$name.log" 2>&1
    if grep -q "total minutes" "outputs/finetune_$name.log"; then say "$name done: $(grep 'AUROC by stage' outputs/finetune_$name.log)"; rm -rf "outputs/ckpt_$name"; sleep 30; return 0; fi
    say "$name failed (attempt $attempt)"; sleep 90
  done
  return 1
}

run clinicalbert emilyalsentzer/Bio_ClinicalBERT "--cased" 1
run biobert dmis-lab/biobert-base-cased-v1.2 "--cased" 1
run clinicalbert emilyalsentzer/Bio_ClinicalBERT "--cased" 2
run biobert dmis-lab/biobert-base-cased-v1.2 "--cased" 2
python scripts/seed_analysis.py > outputs/seed_report.txt 2>&1 && say "seed_report written" || say "seed_report FAILED"
say "QUEUE4 FINISHED"
