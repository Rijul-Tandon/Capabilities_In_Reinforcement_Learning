"""The Double DQN baseline (ddqn_baseline.py) with hindsight experience replay: part of every replay batch is given a
goal the agent did reach, so the Q-network learns Q(s, goal, a) for many goal cells (HER_SHARE in dqn_common.py).
Run: python src/ddqn_baseline_her.py --env-id MiniGrid-DoorKey-20x20-v0 --fixed-layout"""

from dqn_common import parse_args, train

if __name__ == "__main__":
    args = parse_args(default_exp_name="ddqn_baseline_her")
    args.her = True     # this agent always has hindsight goals; everything else is the baseline
    train(args, double_dqn=True, penalty_type="none")
