#!/bin/bash
# 64-unit first layer in every network (2026-12-19).  All runs on the fixed layout, seeds 1-3, the trainer's own steps.
#   baseline_6x6/latent          baseline, DoorKey 6x6, 200,000 steps, the project's src/ (64 -> 256)
#   baseline_8x8/latent          baseline, DoorKey 8x8, 500,000 steps, the project's src/ (64 -> 256)
#   baseline_8x8/extra_layer     the same with the extra hidden layer of the large grids switched on (src_extra_layer/)
#   baseline_8x8/layer_norm      the same as latent with layer normalisation after the first two layers (src_layer_norm/)
#   learned_penalty_6x6/latent   learned-penalty agent, DoorKey 6x6, 200,000 steps, the project's src/
# Two hidden layers of 256 units on the same seeds: step_reward/no_step_penalty (6x6), elu/doorkey_8x8/relu (8x8),
# layer_norm/sigmoid_layer_norm (learned penalty).
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
OUT="$(cd "$(dirname "$0")" && pwd)"      # this scratch folder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT/baseline_6x6/latent" "$OUT/baseline_8x8/latent" "$OUT/baseline_8x8/extra_layer" "$OUT/baseline_8x8/layer_norm" "$OUT/learned_penalty_6x6/latent"

for seed in 1 2 3; do
  cd "$OUT/baseline_6x6/latent"
  "$PY" "$ROOT/src/ddqn_baseline.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/baseline_8x8/latent"
  "$PY" "$ROOT/src/ddqn_baseline.py" --env-id MiniGrid-DoorKey-8x8-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/baseline_8x8/extra_layer"
  "$PY" "$OUT/src_extra_layer/ddqn_baseline.py" --env-id MiniGrid-DoorKey-8x8-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/baseline_8x8/layer_norm"
  "$PY" "$OUT/src_layer_norm/ddqn_baseline.py" --env-id MiniGrid-DoorKey-8x8-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/learned_penalty_6x6/latent"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
done
wait
echo "done at $(date +%H:%M:%S); finished runs: $(ls "$OUT"/*/*/results/*/q_net.pt | wc -l) of 15; logs with an error: $(grep -l Traceback "$OUT"/*/*/log_*.txt | wc -l)"
