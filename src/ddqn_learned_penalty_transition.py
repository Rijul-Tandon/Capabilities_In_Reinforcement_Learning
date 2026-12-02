"""Double DQN on MiniGrid with a learned penalty whose MLP reads the whole transition: the state s, the next state s'
and their difference s - s'.  Everything else is as in ddqn_learned_penalty.py, whose MLP reads s alone."""

from dqn_common import parse_args, train

if __name__ == "__main__":
    args = parse_args(default_exp_name="ddqn_learned_penalty_transition")
    train(args, double_dqn=True, penalty_type="learned_transition")
