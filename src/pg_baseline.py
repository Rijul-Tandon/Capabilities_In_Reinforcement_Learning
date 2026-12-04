"""REINFORCE on MiniGrid without a penalty: the policy maximises the original reward of the environment.
See pg_common.py."""

from dqn_common import parse_args
from pg_common import train

if __name__ == "__main__":
    args = parse_args(default_exp_name="pg_baseline")
    train(args, penalty_type="none")
