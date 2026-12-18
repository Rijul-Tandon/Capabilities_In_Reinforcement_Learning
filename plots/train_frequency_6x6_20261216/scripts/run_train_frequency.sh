#!/bin/bash
# DoorKey 6x6, fixed layout, the trainer's own 200,000 steps, seeds 1-5:
# first the two agents with TRAIN_FREQUENCY 128, then the same two as committed (TRAIN_FREQUENCY 10) as reference
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
ENV_ID=MiniGrid-DoorKey-6x6-v0
mkdir -p "$SCRATCH/train_frequency_6x6" && cd "$SCRATCH/train_frequency_6x6"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 1 2 3 4 5; do
  for agent in ddqn_baseline ddqn_reward_shaping; do
    "$PY" "$SCRATCH/train_with_frequency.py" 128 "$ROOT/src" $agent --env-id $ENV_ID --seed $seed --fixed-layout > "log_${agent}_128_$seed.txt" 2>&1 &
  done
done
wait
echo "train frequency 128: done at $(date +%H:%M:%S)"
for seed in 1 2 3 4 5; do
  for agent in ddqn_baseline ddqn_reward_shaping; do
    "$PY" "$ROOT/src/$agent.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_${agent}_10_$seed.txt" 2>&1 &
  done
done
wait
echo "train frequency 10 (reference): done at $(date +%H:%M:%S)"
echo "finished runs: $(ls results/*/q_net.pt | wc -l) of 20; runs with an error: $(grep -l Traceback log_*.txt | wc -l)"
