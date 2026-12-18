#!/bin/bash
# DoorKey 6x6, fixed layout, the trainer's own 200,000 steps, seeds 1-3:
#   no_step_penalty    the project's src/ (STEP_REWARD 0): the learned-penalty agent and the baseline
#   with_step_penalty  the copy of src/ made before that edit (STEP_REWARD -0.01, same softmax): the learned-penalty agent
# (the baseline with -0.01 on the same seeds is in the folder train_frequency_6x6, from run_train_frequency.sh)
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
ENV_ID=MiniGrid-DoorKey-6x6-v0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$SCRATCH/step_reward/no_step_penalty" "$SCRATCH/step_reward/with_step_penalty"
for seed in 1 2 3; do
  cd "$SCRATCH/step_reward/no_step_penalty"
  "$PY" "$ROOT/src/ddqn_learned_penalty.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_ddqn_learned_penalty_$seed.txt" 2>&1 &
  "$PY" "$ROOT/src/ddqn_baseline.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_ddqn_baseline_$seed.txt" 2>&1 &
  cd "$SCRATCH/step_reward/with_step_penalty"
  "$PY" "$SCRATCH/src_softmax_with_step_penalty/ddqn_learned_penalty.py" --env-id $ENV_ID --seed $seed --fixed-layout > "log_ddqn_learned_penalty_$seed.txt" 2>&1 &
done
wait
cd "$SCRATCH/step_reward"
echo "done at $(date +%H:%M:%S); finished runs: $(ls */results/*/q_net.pt | wc -l) of 9; runs with an error: $(grep -l Traceback */log_*.txt | wc -l)"
