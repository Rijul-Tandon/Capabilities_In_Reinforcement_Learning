"""Runs the baseline or the reward-shaped agent with another LEARNING_RATE and TRAIN_FREQUENCY, without editing dqn_common.py.
Run: python train_with_learning_rate.py <learning rate> <train frequency> <folder of dqn_common.py> <ddqn_baseline | ddqn_reward_shaping> --env-id ... (the trainer's arguments)"""

import sys

learning_rate = float(sys.argv[1])
train_frequency = int(sys.argv[2])
sys.path.insert(0, sys.argv[3])
agent = sys.argv[4]
sys.argv = [sys.argv[0]] + sys.argv[5:]         # what is left are the trainer's own arguments

import dqn_common

# train() reads both constants when it runs (Adam's step size, and the steps between two gradient updates) and writes them to config.json
dqn_common.LEARNING_RATE = learning_rate
dqn_common.TRAIN_FREQUENCY = train_frequency
args = dqn_common.parse_args(default_exp_name=f"{agent}_learning_rate_{learning_rate}_train_frequency_{train_frequency}")
# the same two calls as ddqn_baseline.py and ddqn_reward_shaping.py
dqn_common.train(args, double_dqn=True, penalty_type="none" if agent == "ddqn_baseline" else "stuck")
