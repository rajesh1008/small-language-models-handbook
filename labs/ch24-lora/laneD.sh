#!/bin/sh
# Lab 24a/24b: LoRA rank sweep and target comparison on SmolLM2-135M, one job at a time.
# Skips a run if items-NAME.jsonl already exists. Do not start a second heavy job alongside this.
# Does not run 360M LoRA/QLoRA or decoder jobs; those wait until this lane finishes and memory is free.
set -u
cd /workspace/newbook/repo/small-language-models-handbook/labs/ch24-lora
export THREADS=3
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false
PY=/usr/bin/python3
log() { echo "$(date '+%Y-%m-%d %H:%M:%S %Z') $*"; }

has_run() {
  if [ -f "items-$1.jsonl" ]; then
    return 0
  fi
  if [ -f "results-lora.jsonl" ] && grep -q "\"run\": \"$1\"" results-lora.jsonl; then
    return 0
  fi
  return 1
}

run() {
  name="$1"
  shift
  if has_run "$name"; then
    log "skip $name (results exist)"
    return 0
  fi
  log "START $name $*"
  $PY lab_lora.py "$name" "$@" > "log-$name.txt" 2>&1
  st=$?
  log "END $name exit=$st"
  return 0
}

log "laneD start"
rm -f laneD-lora.done
# Lab 24b rank sweep: plain LoRA and rsLoRA at r = 1, 4, 16, 64, then r8, DoRA8, PiSSA8
for r in 1 4 16 64; do
  run r$r --rank $r --alpha $((2 * r))
  run rs$r --rank $r --alpha $r --rslora
done
run r8 --rank 8 --alpha 16
run dora8 --variant dora --rank 8 --alpha 16
run pissa8 --variant pissa --rank 8 --alpha 16 --lr 5e-5
# Lab 24a: qv at rank 8 and 42 against all-targets rank 8 (r8 above)
run qv8 --targets qv --rank 8 --alpha 16
run qv42 --targets qv --rank 42 --alpha 84
echo DONE > laneD-lora.done
log "laneD 135M LoRA done"
