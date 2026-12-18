"""The trained actor of one learned-penalty run, acting greedily from the start of the fixed layout: at every step the
action it takes and the penalty size the trained network gives each action of that state.
Run: python sigmoid_greedy_rollout.py <run folder> <folder of dqn_common.py> <number of steps>"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

run_dir = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
num_steps = int(sys.argv[3])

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
print(f"seed {config['seed']}; columns per action: penalty size (* = the action changes nothing, ? = never tried)")
print("step  position dir  " + "  ".join(f"{name:>9s}" for name in names) + "   actor takes | critic would take")
for step in range(num_steps):
    next_states, known = table.next_observations(observation[None, :])          # (1, num_actions, observation_dim), (1, num_actions)
    with torch.no_grad():
        observation_tensor = torch.tensor(observation[None, :])
        sizes = (dqn_common.penalties_of_all_actions(penalty_net, observation_tensor, torch.tensor(next_states), torch.tensor(known))[0] / dqn_common.PENALTY).numpy()
        action = int(q_net(observation_tensor).argmax(dim=1).item())
        critic_action = int(critic_net(observation_tensor).argmax(dim=1).item())
    unchanged = (next_states[0] == observation[None, :]).all(axis=1) & known[0]  # (num_actions,)
    cells = []
    for a in range(num_actions):
        mark = "?" if not known[0, a] else ("*" if unchanged[a] else " ")
        cells.append(f"{sizes[a]:8.3f}{mark}")
    position = tuple(int(coordinate) for coordinate in env.unwrapped.agent_pos)
    print(f"{step:4d}  {str(position):8s} {env.unwrapped.agent_dir:3d}  " + "  ".join(cells) + f"   {names[action]:11s} | {names[critic_action]}")
    observation, reward, terminated, truncated, _ = env.step(action)
    if terminated or truncated:
        print(f"episode ended after {step + 1} steps, reward {reward}")
        break
