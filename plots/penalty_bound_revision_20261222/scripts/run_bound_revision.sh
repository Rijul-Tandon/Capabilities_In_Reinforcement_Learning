#!/bin/bash
# The penalty network without the sigmoid, with the bound term and the revision term in its loss (2026-12-22), with
# the project's src/, fixed layout, seeds 1-3, in this folder:
#   full/   the learned-penalty agent, 200,000 steps (the default), DoorKey 6x6 and Empty-Random 6x6
#   check/  the learned-penalty agent and the baseline, 100,000 steps, DoorKey 6x6
# The same agent with the sigmoid and the pre-training alone: plots/penalty_pretrain_check_20261221.
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
OUT="$(cd "$(dirname "$0")" && pwd)"      # this scratch folder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT/full/doorkey_6x6" "$OUT/full/empty_6x6" "$OUT/check"
for seed in 1 2 3; do
  cd "$OUT/full/doorkey_6x6"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/full/empty_6x6"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id MiniGrid-Empty-Random-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/check"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout --total-timesteps 100000 > "lp_$seed.log" 2>&1 &
  "$PY" "$ROOT/src/ddqn_baseline.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout --total-timesteps 100000 > "base_$seed.log" 2>&1 &
done
wait
echo "done at $(date +%H:%M:%S)"
