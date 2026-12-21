#!/bin/bash
# Smoke test and timing of the 64-unit first layer (2026-12-19).  All runs on the fixed layout, seed 1:
#   smoke_6x6    DoorKey 6x6, 12,000 steps: the baseline and the learned-penalty agent (no extra hidden layer)
#   time_20x20   DoorKey 20x20: the baseline (8,000 steps) and the learned-penalty agent (12,000 steps: warm-up to
#                3,000, a penalty turn to 8,000, an actor turn to 9,000), with the source before the edit
#                (two hidden layers of 256 units) and after it (64 -> 256 -> one more 256 with a skip connection)
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
OUT="$(cd "$(dirname "$0")" && pwd)"      # this scratch folder
SOURCE_BEFORE="$OUT/../hidden_size/src_before"      # a copy of src/ at commit 721c464
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "$OUT/smoke_6x6" "$OUT/time_20x20/before" "$OUT/time_20x20/after"
cd "$OUT/smoke_6x6"
"$PY" "$ROOT/src/ddqn_baseline.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout --total-timesteps 12000 > log_baseline.txt 2>&1 &
"$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout --total-timesteps 12000 > log_learned_penalty.txt 2>&1 &
for version in before after; do
  if [ "$version" = "before" ]; then SOURCE="$SOURCE_BEFORE"; else SOURCE="$ROOT/src"; fi
  cd "$OUT/time_20x20/$version"
  "$PY" "$SOURCE/ddqn_baseline.py" --env-id MiniGrid-DoorKey-20x20-v0 --seed 1 --fixed-layout --total-timesteps 8000 > log_baseline.txt 2>&1 &
  "$PY" "$SOURCE/ddqn_learned_penalty.py" --env-id MiniGrid-DoorKey-20x20-v0 --seed 1 --fixed-layout --total-timesteps 12000 > log_learned_penalty.txt 2>&1 &
done
wait
echo "done at $(date +%H:%M:%S); logs with an error: $(grep -l Traceback "$OUT"/smoke_6x6/log_*.txt "$OUT"/time_20x20/*/log_*.txt | wc -l)"
