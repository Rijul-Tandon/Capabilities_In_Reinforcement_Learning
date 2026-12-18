#!/bin/bash
# Empty-Random 6x6, fixed layout, 200,000 steps, seeds 1-3: the sigmoid-only trainer (no mask) with layer normalisation
# in the penalty network, to set beside the project's version (sigmoid + mask + layer normalisation) in layer_norm/empty.
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$SCRATCH/layer_norm/empty_sigmoid_layer_norm"
mkdir -p "$OUT"
cd "$OUT"
for seed in 1 2 3; do
  "$PY" "$SCRATCH/src_sigmoid_layer_norm/ddqn_learned_penalty.py" --env-id MiniGrid-Empty-Random-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
done
wait
echo "Empty (sigmoid alone + layer norm) done at $(date +%H:%M:%S); finished runs: $(ls results/*/q_net.pt | wc -l) of 3; logs with an error: $(grep -l Traceback log_*.txt | wc -l)"
