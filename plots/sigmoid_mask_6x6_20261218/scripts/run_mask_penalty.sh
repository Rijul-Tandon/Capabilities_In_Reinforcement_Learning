#!/bin/bash
# Sigmoid sizes with a sampled mask (2026-12-18).  DoorKey 6x6, fixed layout, the trainer's own 200,000 steps, seeds 1-3.
#   over_scores           the project's src/: one action per step is drawn from softmax(scores / 0.5)
#   over_sigmoid_values   a copy of src/ with one line changed: drawn from softmax(sigmoid(scores) / 0.5)
#   identity/before|after baseline and reward-shaping agent, 12,000 steps, with the source before the edit and after it
#                         (must be identical)
# The sigmoid-only runs of the same seeds are in sigmoid_penalty/doorkey, the baseline in step_reward/no_step_penalty.
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
ENV_ID=MiniGrid-DoorKey-6x6-v0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$SCRATCH/mask_penalty"
mkdir -p "$OUT/over_scores" "$OUT/over_sigmoid_values" "$OUT/identity/before" "$OUT/identity/after"

for seed in 1 2 3; do
  cd "$OUT/over_scores"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/over_sigmoid_values"
  "$PY" "$SCRATCH/src_mask_over_sigmoid_values/ddqn_learned_penalty.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
done
for agent in ddqn_baseline ddqn_reward_shaping; do
  cd "$OUT/identity/before"
  "$PY" "$SCRATCH/src_sigmoid_before_mask/$agent.py" --env-id $ENV_ID --seed 1 --fixed-layout --total-timesteps 12000 > "log_$agent.txt" 2>&1 &
  cd "$OUT/identity/after"
  "$PY" "$ROOT/src/$agent.py" --env-id $ENV_ID --seed 1 --fixed-layout --total-timesteps 12000 > "log_$agent.txt" 2>&1 &
done
wait
cd "$OUT"
echo "done at $(date +%H:%M:%S); finished runs: $(ls over_scores/results/*/q_net.pt over_sigmoid_values/results/*/q_net.pt | wc -l) of 6; logs with an error: $(grep -l Traceback */log_*.txt identity/*/log_*.txt | wc -l)"
