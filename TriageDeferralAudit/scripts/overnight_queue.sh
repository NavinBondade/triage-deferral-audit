#!/usr/bin/env bash
# Overnight queue: strictly ONE heavy job at a time (concurrent jobs caused out-of-memory crashes earlier).
# 1) wait for the BioBERT fine-tune  2) compare it with GBM  3) fine-tune ModernBERT  4) compare both.
# Stops at the first failure. Logs in outputs/. Data never leaves this machine.
cd "$(dirname "$0")/.." || exit 1
LOG=outputs/overnight_queue.log
say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

say "queue started; waiting for BioBERT fine-tune"
until grep -q "total minutes" outputs/finetune_biobert.log || grep -q "Error" outputs/finetune_biobert.log; do sleep 60; done
if ! grep -q "total minutes" outputs/finetune_biobert.log; then say "BioBERT failed; queue stops"; exit 1; fi
say "BioBERT done: $(grep 'AUROC by stage' outputs/finetune_biobert.log)"

say "comparing BioBERT with GBM"
python scripts/compare_scorers.py biobert > outputs/compare_biobert.txt 2>&1 || { say "compare failed"; exit 1; }
say "comparison written to outputs/compare_biobert.txt"

say "fine-tuning ModernBERT-base (second encoder)"
./.venv/Scripts/python.exe scripts/finetune_text.py --model answerdotai/ModernBERT-base --name modernbert \
  --epochs 2 --batch 32 --accum 1 --max-len 224 --eval-batch 64 > outputs/finetune_modernbert.log 2>&1
if ! grep -q "total minutes" outputs/finetune_modernbert.log; then say "ModernBERT failed (see outputs/finetune_modernbert.log); queue stops"; exit 1; fi
say "ModernBERT done: $(grep 'AUROC by stage' outputs/finetune_modernbert.log)"

say "comparing all scorers"
python scripts/compare_scorers.py biobert modernbert > outputs/compare_all.txt 2>&1 || { say "compare failed"; exit 1; }
say "ALL DONE: outputs/compare_all.txt"
