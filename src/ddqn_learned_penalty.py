"""Double DQN on MiniGrid with a learned penalty: a table holds one learned score for every transition s -> s' the
agent has made, and PENALTY (dqn_common.py) times that score is added to the reward.  See learned_penalty.py."""

from dqn_common import parse_args, train

if __name__ == "__main__":
    args = parse_args(default_exp_name="ddqn_learned_penalty")
    train(args, double_dqn=True, penalty_type="learned")
