"""Double DQN on MiniGrid with a learned penalty as a filter on the Q-values: the Q-network learns from the original
reward, a second network reads the change s - s' of every action's last outcome and gives its penalty in (0, 1), and
the agent takes argmax_a [Q(s, a) - penalty(s, s'_a)].  The penalty network is trained by a policy gradient on the
original reward with the target Q-network as critic, from the first goal to the end of the epsilon decay.  See dqn_common.py."""

from dqn_common import parse_args, train

if __name__ == "__main__":
    args = parse_args(default_exp_name="ddqn_learned_penalty")
    train(args, double_dqn=True, penalty_type="learned")
