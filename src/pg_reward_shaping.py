"""REINFORCE on MiniGrid with the manual stuck penalty: PENALTY (dqn_common.py) is added to the reward whenever
the observation does not change (s - s' = 0, e.g. the agent walked into a wall).  See pg_common.py."""

from dqn_common import parse_args
from pg_common import train

if __name__ == "__main__":
    args = parse_args(default_exp_name="pg_reward_shaping")
    train(args, penalty_type="stuck")
