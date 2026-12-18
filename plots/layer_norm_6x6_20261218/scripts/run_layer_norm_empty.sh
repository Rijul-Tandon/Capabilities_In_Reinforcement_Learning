#!/bin/bash
# Layer normalisation in the penalty network (2026-12-18), on Empty-Random 6x6, fixed layout, 200,000 steps, seeds 1-3:
# the project's learned-penalty agent (sigmoid sizes + mask + layer normalisation) and the baseline of the same seeds.
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
ENV_ID=MiniGrid-Empty-Random-6x6-v0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$SCRATCH/layer_norm/empty"
mkdir -p "$OUT"
cd "$OUT"
for seed in 1 2 3; do
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_learned_penalty_$seed.txt" 2>&1 &
  "$PY" "$ROOT/src/ddqn_baseline.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_baseline_$seed.txt" 2>&1 &
done
wait
echo "Empty done at $(date +%H:%M:%S); finished runs: $(ls results/*/q_net.pt | wc -l) of 6; logs with an error: $(grep -l Traceback log_*.txt | wc -l)"
