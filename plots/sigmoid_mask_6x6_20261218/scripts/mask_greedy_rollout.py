"""The trained actor of one learned-penalty run, acting greedily from the start of the fixed layout: at every step the
action it takes and, for each action of that state, the raw score, the penalty size (its sigmoid) and how often the
mask draws the action.
Run: python mask_greedy_rollout.py <run folder> <folder of dqn_common.py> <number of steps> <mask: none | scores | sigmoid>"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

run_dir = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
num_steps = int(sys.argv[3])
mask_rule = sys.argv[4]

import dqn_common

with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
    config = json.load(config_file)
env = dqn_common.make_env(config["env_id"], config["seed"], config["action_set"])
num_actions = env.action_space.n
observation_dim = env.observation_space.shape[0]
names = dqn_common.action_names(config["env_id"], config["action_set"], num_actions)

q_net = dqn_common.QNetwork(observation_dim, num_actions, int(config["hidden_size"]))
q_net.load_state_dict(torch.load(run_dir / "q_net.pt", map_location="cpu"))
critic_net = dqn_common.QNetwork(observation_dim, num_actions, int(config["hidden_size"]))
critic_net.load_state_dict(torch.load(run_dir / "critic_net.pt", map_location="cpu"))
penalty_net = dqn_common.TransitionPenaltyNetwork(observation_dim, num_actions, int(config["hidden_size"]))
penalty_net.load_state_dict(torch.load(run_dir / "penalty_net.pt", map_location="cpu"))
table = dqn_common.TransitionTable.load(run_dir / "transition_table.npz", num_actions)

observation, _ = env.reset(seed=config["seed"])         # the fixed layout of this seed
print(f"seed {config['seed']}; per action: raw score / penalty size / share of steps the mask draws it   (* = the action changes nothing, ? = never tried)")
print("step  position dir  " + "  ".join(f"{name:>19s}" for name in names) + "   actor takes | critic would take")
for step in range(num_steps):
    next_states, known = table.next_observations(observation[None, :])          # (1, num_actions, observation_dim), (1, num_actions)
    with torch.no_grad():
        observation_tensor = torch.tensor(observation[None, :])
        known_tensor = torch.tensor(known)
        scores = dqn_common.scores_of_all_actions(penalty_net, observation_tensor, torch.tensor(next_states))          # (1, num_actions)
        sizes = torch.sigmoid(scores) * known_tensor.float()
        if mask_rule == "none":
            mask_probabilities = known_tensor.float()
        elif mask_rule == "scores":
            mask_probabilities = torch.softmax(scores.masked_fill(~known_tensor, float("-inf")) / config["penalty_mask_temperature"], dim=1)
        else:
            mask_probabilities = torch.softmax(torch.sigmoid(scores).masked_fill(~known_tensor, float("-inf")) / config["penalty_mask_temperature"], dim=1)
        action = int(q_net(observation_tensor).argmax(dim=1).item())
        critic_action = int(critic_net(observation_tensor).argmax(dim=1).item())
    unchanged = (next_states[0] == observation[None, :]).all(axis=1) & known[0]  # (num_actions,)
    cells = []
    for a in range(num_actions):
        mark = "?" if not known[0, a] else ("*" if unchanged[a] else " ")
        cells.append(f"{scores[0, a]:+6.1f}/{sizes[0, a]:5.3f}/{100 * mask_probabilities[0, a]:4.0f}%{mark}")
    position = tuple(int(coordinate) for coordinate in env.unwrapped.agent_pos)
    print(f"{step:4d}  {str(position):8s} {env.unwrapped.agent_dir:3d}  " + "  ".join(cells) + f"   {names[action]:11s} | {names[critic_action]}")
    observation, reward, terminated, truncated, _ = env.step(action)
    if terminated or truncated:
        print(f"episode ended after {step + 1} steps, reward {reward}")
        break
