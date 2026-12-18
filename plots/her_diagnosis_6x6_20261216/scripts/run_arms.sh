#!/bin/bash
# usage: run_arms.sh <folder> <env id> <total timesteps> <first seed> <last seed> <arm> [<arm> ...]
# arms: ddqn_baseline, ddqn_baseline_her (the project's scripts), second_square, goal_input (her_static_goal.py)
ROOT="$(git rev-parse --show-toplevel)"   # the repository folder
PY="$ROOT/virtual_env_/Scripts/python.exe"
SCRATCH="$HOME/rl_scratch"   # a folder outside the repository: the runs and their results go here
FOLDER=$1; ENV_ID=$2; STEPS=$3; FIRST=$4; LAST=$5; shift 5
mkdir -p "$SCRATCH/$FOLDER" && cd "$SCRATCH/$FOLDER"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
running=0
for seed in $(seq $FIRST $LAST); do
  for arm in "$@"; do
    if [ "$arm" = "second_square" ] || [ "$arm" = "goal_input" ]; then
      "$PY" "$SCRATCH/her_static_goal.py" $arm "$ROOT/src" --env-id "$ENV_ID" --seed $seed --fixed-layout --total-timesteps $STEPS > "log_${ENV_ID}_${arm}_$seed.txt" 2>&1 &
    else
      "$PY" "$ROOT/src/$arm.py" --env-id "$ENV_ID" --seed $seed --fixed-layout --total-timesteps $STEPS > "log_${ENV_ID}_${arm}_$seed.txt" 2>&1 &
    fi
    running=$((running + 1))
    if [ $running -ge 10 ]; then wait; running=0; fi
  done
done
wait
echo "done $FOLDER $ENV_ID $STEPS seeds $FIRST-$LAST arms $@ at $(date +%H:%M:%S)"
