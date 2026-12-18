#!/bin/bash
# Per-action sigmoid in place of the softmax (2026-12-17).
#   doorkey           DoorKey 6x6, fixed layout, the trainer's own 200,000 steps, seeds 1-3: the learned-penalty agent
#                     (the softmax runs and the baseline on the same seeds are in step_reward/no_step_penalty)
#   minatar/before    MinAtar Breakout baseline, 12,000 steps, with the copy of src/ made before the edit
#   minatar/after     the same baseline with the project's src/ (must be identical), and a 40,000-step learned-penalty run
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
ENV_ID=MiniGrid-DoorKey-6x6-v0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# MinAtar is not installed in the virtual environment; it lies in this scratch folder
export PYTHONPATH="$SCRATCH/pip_minatar"
OUT="$SCRATCH/sigmoid_penalty"
mkdir -p "$OUT/doorkey" "$OUT/minatar/before" "$OUT/minatar/after"

cd "$OUT/doorkey"
for seed in 1 2 3; do
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_ddqn_learned_penalty_$seed.txt" 2>&1 &
done
cd "$OUT/minatar/before"
"$PY" "$SCRATCH/src_softmax_no_step_penalty/dqn_minatar_learned_penalty.py" --game breakout --agent ddqn_baseline --seed 1 --total-timesteps 12000 > log_baseline.txt 2>&1 &
cd "$OUT/minatar/after"
"$PY" "$ROOT/src/dqn_minatar_learned_penalty.py" --game breakout --agent ddqn_baseline --seed 1 --total-timesteps 12000 > log_baseline.txt 2>&1 &
"$PY" "$ROOT/src/dqn_minatar_learned_penalty.py" --game breakout --agent ddqn_learned_penalty --seed 1 --total-timesteps 40000 > log_learned_penalty.txt 2>&1 &
wait
cd "$OUT"
echo "done at $(date +%H:%M:%S); finished DoorKey runs: $(ls doorkey/results/*/q_net.pt | wc -l) of 3; logs with an error: $(grep -l Traceback doorkey/log_*.txt minatar/*/log_*.txt | wc -l)"
