#!/bin/bash
# DoorKey 6x6, fixed layout, the trainer's own 200,000 steps, seeds 1-5, LEARNING_RATE 0.003 (committed: 0.0003):
# the two agents with TRAIN_FREQUENCY 128 first (short runs), then with the committed TRAIN_FREQUENCY 10.
# The runs with 0.0003 they are compared with are those of run_train_frequency.sh (folder train_frequency_6x6).
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
ENV_ID=MiniGrid-DoorKey-6x6-v0
LEARNING_RATE=0.003
mkdir -p "$SCRATCH/learning_rate_6x6" && cd "$SCRATCH/learning_rate_6x6"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for train_frequency in 128 10; do
  for seed in 1 2 3 4 5; do
    for agent in ddqn_baseline ddqn_reward_shaping; do
      "$PY" "$SCRATCH/train_with_learning_rate.py" $LEARNING_RATE $train_frequency "$ROOT/src" $agent --env-id $ENV_ID --seed $seed --fixed-layout > "log_${agent}_${train_frequency}_$seed.txt" 2>&1 &
    done
  done
  wait
  echo "train frequency $train_frequency: done at $(date +%H:%M:%S)"
done
echo "finished runs: $(ls results/*/q_net.pt | wc -l) of 20; runs with an error: $(grep -l Traceback log_*.txt | wc -l)"
