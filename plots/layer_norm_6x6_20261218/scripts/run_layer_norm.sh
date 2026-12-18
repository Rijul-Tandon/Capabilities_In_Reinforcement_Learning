#!/bin/bash
# Layer normalisation in the hidden layers of the penalty network (2026-12-18).  DoorKey 6x6, fixed layout, the trainer's
# own 200,000 steps, seeds 1-3.
#   mask_layer_norm      the project's src/: sigmoid sizes + mask drawn from softmax(sizes / 0.5) + layer normalisation
#   sigmoid_layer_norm   the sigmoid-only trainer of 2026-12-17 (no mask) with the same layer normalisation: the version
#                        whose seed 3 stood still with a saturated score
#   identity             the baseline, 12,000 steps, with the project's src/ (must equal mask_penalty/identity/after)
#   minatar              a 24,000-step MinAtar Breakout learned-penalty run with the project's trainer (all phases)
# Without layer normalisation, same seeds: sigmoid_penalty/doorkey (sigmoid only) and mask_penalty/over_sigmoid_values.
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
ENV_ID=MiniGrid-DoorKey-6x6-v0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$SCRATCH/layer_norm"
mkdir -p "$OUT/mask_layer_norm" "$OUT/sigmoid_layer_norm" "$OUT/identity" "$OUT/minatar"

for seed in 1 2 3; do
  cd "$OUT/mask_layer_norm"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/sigmoid_layer_norm"
  "$PY" "$SCRATCH/src_sigmoid_layer_norm/ddqn_learned_penalty.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
done
cd "$OUT/identity"
"$PY" "$ROOT/src/ddqn_baseline.py" --env-id $ENV_ID --seed 1 --fixed-layout --total-timesteps 12000 > log_ddqn_baseline.txt 2>&1 &
cd "$OUT/minatar"
PYTHONPATH="$SCRATCH/pip_minatar" "$PY" "$ROOT/src/dqn_minatar_learned_penalty.py" --game breakout --agent ddqn_learned_penalty --seed 1 --total-timesteps 24000 > log_learned_penalty.txt 2>&1 &
wait
cd "$OUT"
echo "done at $(date +%H:%M:%S); finished DoorKey runs: $(ls mask_layer_norm/results/*/q_net.pt sigmoid_layer_norm/results/*/q_net.pt | wc -l) of 6; logs with an error: $(grep -l Traceback */log_*.txt | wc -l)"
