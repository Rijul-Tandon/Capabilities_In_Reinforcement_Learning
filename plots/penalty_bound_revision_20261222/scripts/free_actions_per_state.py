# Which actions of a state the trained penalty network leaves free (score below 0.5), against the action the critic
# values most: per learned-penalty run, over the states of the transition table.
# usage: python free_actions_per_state.py <repository src folder> <folder that holds results/> ...
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
import dqn_common       # noqa: E402

for run_parent in sys.argv[2:]:
    for run_dir in sorted((Path(run_parent) / "results").glob("*__ddqn_learned_penalty__*")):
        if not (run_dir / "q_net.pt").exists():
            continue
        config = json.load(open(run_dir / "config.json", encoding="utf-8"))
        saved = np.load(run_dir / "transition_table.npz")
        states = np.unique(saved["observations"], axis=0)                       # (states, observation_dim)
        penalty_weights = torch.load(run_dir / "penalty_net.pt", map_location="cpu", weights_only=True)
        num_actions = penalty_weights["hidden_layer.0.weight"].shape[1] - 4 * dqn_common.LATENT_SIZE
        table = dqn_common.TransitionTable.load(run_dir / "transition_table.npz", num_actions)
        penalty_net = dqn_common.TransitionPenaltyNetwork(states.shape[1], num_actions, dqn_common.HIDDEN_SIZE)
        penalty_net.load_state_dict(penalty_weights)
        critic = dqn_common.QNetwork(states.shape[1], num_actions, dqn_common.HIDDEN_SIZE, config["extra_hidden_layer"])
        critic.load_state_dict(torch.load(run_dir / "critic_net.pt", map_location="cpu", weights_only=True))

        next_states, known = table.next_observations(states)                    # (states, num_actions, observation_dim), (states, num_actions)
        with torch.no_grad():
            scores = dqn_common.scores_of_all_actions(penalty_net, torch.tensor(states), torch.tensor(next_states)).numpy()
            critic_best = critic(torch.tensor(states)).numpy().argmax(axis=1)   # (states,)
        changes_state = known & ~(next_states == states[:, None, :]).all(axis=2)
        free = known & (scores < 0.5)                                           # actions the network does not penalise
        all_known = known.all(axis=1)                                           # states in which every action was tried
        num_free = free[all_known].sum(axis=1)
        best_is_free = free[all_known, critic_best[all_known]]
        only_best_free = best_is_free & (num_free == 1)
        print(f"{config['env_id']} {config['total_timesteps']} steps seed {config['seed']}: {len(states)} states, {int(all_known.sum())} with every action tried; "
              f"free actions per state: {np.bincount(num_free, minlength=num_actions + 1).tolist()} (states with 0, 1, 2, ... free actions); "
              f"actions that change the state per state: {changes_state[all_known].sum(axis=1).mean():.2f} on average; "
              f"critic's best action free in {best_is_free.mean():.2f} of the states, the only free one in {only_best_free.mean():.2f}; "
              f"free among the actions that change nothing: {int((free & known & ~changes_state).sum())} of {int((known & ~changes_state).sum())}")
