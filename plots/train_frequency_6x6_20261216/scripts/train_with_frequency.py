"""Runs the baseline or the reward-shaped agent with another TRAIN_FREQUENCY, without editing dqn_common.py.
Run: python train_with_frequency.py <train frequency> <folder of dqn_common.py> <ddqn_baseline | ddqn_reward_shaping> --env-id ... (the trainer's arguments)"""

import sys

train_frequency = int(sys.argv[1])
sys.path.insert(0, sys.argv[2])
agent = sys.argv[3]
sys.argv = [sys.argv[0]] + sys.argv[4:]         # what is left are the trainer's own arguments

import dqn_common

# one gradient step every this many environment steps; train() reads the constant when it runs, and writes it to config.json
dqn_common.TRAIN_FREQUENCY = train_frequency
args = dqn_common.parse_args(default_exp_name=f"{agent}_train_frequency_{train_frequency}")
# the same two calls as ddqn_baseline.py and ddqn_reward_shaping.py
dqn_common.train(args, double_dqn=True, penalty_type="none" if agent == "ddqn_baseline" else "stuck")
