"""Double DQN on MiniGrid with a learned penalty: a small MLP reads the state and gives every action a flag, 0 or 1,
and PENALTY (dqn_common.py) times the flag of the action taken is added to the reward.  See learned_penalty.py."""

from dqn_common import parse_args, train

if __name__ == "__main__":
    args = parse_args(default_exp_name="ddqn_learned_penalty")
    train(args, double_dqn=True, penalty_type="learned")
