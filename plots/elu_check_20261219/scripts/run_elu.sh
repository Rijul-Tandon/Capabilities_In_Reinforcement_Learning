#!/bin/bash
# ELU in place of ReLU in the Q-network (2026-12-19).  All runs on the fixed layout, the trainer's own number of steps.
#   doorkey_6x6/elu          baseline, seeds 1-3, 200,000 steps (ReLU on the same seeds: step_reward/no_step_penalty)
#   doorkey_8x8/elu, relu    baseline, seeds 1-3, 500,000 steps, with the project's src/ (ELU) and with the copy of
#                            src/ made before the edit (ReLU)
#   learned_penalty_6x6/elu  learned-penalty agent, seeds 1-3, 200,000 steps (ReLU: layer_norm/sigmoid_layer_norm)
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
OUT="$(cd "$(dirname "$0")" && pwd)"      # this scratch folder
RELU_SOURCE="$OUT/../hidden_size/src_before"      # a copy of src/ at commit 721c464, the last one with ReLU units
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT/doorkey_6x6/elu" "$OUT/doorkey_8x8/elu" "$OUT/doorkey_8x8/relu" "$OUT/learned_penalty_6x6/elu"

for seed in 1 2 3; do
  cd "$OUT/doorkey_6x6/elu"
  "$PY" "$ROOT/src/ddqn_baseline.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/doorkey_8x8/elu"
  "$PY" "$ROOT/src/ddqn_baseline.py" --env-id MiniGrid-DoorKey-8x8-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/doorkey_8x8/relu"
  "$PY" "$RELU_SOURCE/ddqn_baseline.py" --env-id MiniGrid-DoorKey-8x8-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/learned_penalty_6x6/elu"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
done
wait
echo "done at $(date +%H:%M:%S); finished runs: $(ls "$OUT"/*/*/results/*/q_net.pt | wc -l) of 12; logs with an error: $(grep -l Traceback "$OUT"/*/*/log_*.txt | wc -l)"
