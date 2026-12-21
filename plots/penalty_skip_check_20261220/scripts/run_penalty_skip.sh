#!/bin/bash
# Skip connection in the penalty network on every grid size (2026-12-20): the learned-penalty agent on the fixed
# layout, seeds 1-3, 200,000 steps, DoorKey 6x6 and Empty-Random 6x6, with the project's src/.
# The same agent without the second hidden layer of the penalty network: the DoorKey 6x6 learned-penalty runs of
# plots/latent_64_check_20261219 (scripts/run_latent.sh there).
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
OUT="$(cd "$(dirname "$0")" && pwd)"      # this scratch folder
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT/doorkey_6x6" "$OUT/empty_6x6"
for seed in 1 2 3; do
  cd "$OUT/doorkey_6x6"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id MiniGrid-DoorKey-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
  cd "$OUT/empty_6x6"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id MiniGrid-Empty-Random-6x6-v0 --seed $seed --fixed-layout > "log_$seed.txt" 2>&1 &
done
wait
echo "done at $(date +%H:%M:%S); finished runs: $(ls "$OUT"/doorkey_6x6/results/*/q_net.pt "$OUT"/empty_6x6/results/*/q_net.pt | wc -l) of 6; logs with an error: $(grep -l Traceback "$OUT"/*/log_*.txt | wc -l)"
