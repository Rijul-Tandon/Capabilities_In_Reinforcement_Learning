"""Double DQN on MiniGrid with a learned penalty: a critic (a baseline agent in its own environment, original reward)
runs beside an actor, a penalty network gives every transition [s, s', s - s', s' - s] and its action a penalty between 0 and -1, and
the actor learns the reward plus that penalty.  After a warm-up without penalty the penalty network (which maximises
the critic's value of the actions the actor takes; in each state its scores are rescaled so that one action is always
free and one fully penalised) and the actor train in turns.  See dqn_common.py."""

from dqn_common import parse_args, train

if __name__ == "__main__":
    args = parse_args(default_exp_name="ddqn_learned_penalty")
    train(args, double_dqn=True, penalty_type="learned")
