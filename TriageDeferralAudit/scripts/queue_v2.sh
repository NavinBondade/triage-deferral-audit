#!/usr/bin/env bash
# Overnight queue v2: strictly ONE heavy job at a time (Windows commit limit is ~97% used; concurrent heavy jobs crash).
#   BioBERT fine-tune -> probe scoring -> compare -> ModernBERT fine-tune -> probe scoring -> final comparison + probe report.
# A failed training run skips its dependent steps; the queue then continues with whatever else is still possible.
cd "$(dirname "$0")/.." || exit 1
LOG=outputs/overnight_queue2.log
PY=./.venv/Scripts/python.exe
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

train() {  # name model extra-args
  say "fine-tuning $1 ($2)"
  $PY scripts/finetune_text.py --model "$2" --name "$1" --epochs 2 --batch 32 --accum 1 --max-len 224 --eval-batch 64 $3 > "outputs/finetune_$1.log" 2>&1
  if grep -q "total minutes" "outputs/finetune_$1.log"; then say "$1 done: $(grep 'AUROC by stage' outputs/finetune_$1.log)"; return 0; fi
  say "$1 FAILED (see outputs/finetune_$1.log)"; return 1
}
probe() {
  $PY scripts/score_probes.py --name "$1" > "outputs/score_probes_$1.log" 2>&1 && say "probe scoring $1 done" || { say "probe scoring $1 FAILED"; return 1; }
}

OK=""
if train biobert dmis-lab/biobert-base-cased-v1.2 "--cased"; then
  python scripts/compare_scorers.py biobert > outputs/compare_biobert.txt 2>&1 && say "compare biobert written" || say "compare biobert FAILED"
  probe biobert && OK="$OK biobert"
fi
if train modernbert answerdotai/ModernBERT-base ""; then
  probe modernbert && OK="$OK modernbert"
fi
say "final analyses for:$OK"
if [ -n "$OK" ]; then
  python scripts/compare_scorers.py $OK > outputs/compare_all.txt 2>&1 && say "compare_all written" || say "compare_all FAILED"
fi
python scripts/analyze_probes.py $OK > outputs/probe_report.txt 2>&1 && say "probe_report written" || say "probe_report FAILED (see outputs/probe_report.txt)"
say "QUEUE FINISHED"
