#!/bin/bash
# No sigmoid (2026-12-18): the penalty of an action is PENALTY times the raw score of the penalty network (any real
# number, so it can also be a bonus), with layer normalisation in the network.  Every penalty starts at -0.1192, as
# with the sigmoid.  DoorKey 6x6 and Empty-Random 6x6, fixed layout, the trainer's own 200,000 steps, seeds 1-3.
# To compare with: layer_norm/sigmoid_layer_norm (DoorKey) and layer_norm/empty_sigmoid_layer_norm (Empty).
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT="$SCRATCH/no_sigmoid"
mkdir -p "$OUT/doorkey" "$OUT/empty"
for seed in 1 2 3; do
  cd "$OUT/doorkey"
  "$PY" "$SCRATCH/src_no_sigmoid/ddqn_learned_penalty.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/empty"
  "$PY" "$SCRATCH/src_no_sigmoid/ddqn_learned_penalty.py" --env-id MiniGrid-Empty-Random-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
done
wait
cd "$OUT"
echo "no-sigmoid runs done at $(date +%H:%M:%S); finished: $(ls doorkey/results/*/q_net.pt empty/results/*/q_net.pt | wc -l) of 6; logs with an error: $(grep -l Traceback */log_*.txt | wc -l)"
