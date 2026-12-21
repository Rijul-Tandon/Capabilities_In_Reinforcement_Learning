# ELU against ReLU in the Q-network: how well each run learned, and how many hidden units are active at the end.
# A unit is ACTIVE if its input (the value before the activation) is above 0 in at least one state of the layout.
# With ReLU a unit that is never active gives 0 everywhere and gets no gradient (a dead unit).  With ELU such a unit
# still gives exp(input) - 1 and still gets a gradient, exp(input); it is only close to dead when its input is far
# below 0 in EVERY state (below -3 the gradient is under 0.05), which the "far<0" column counts.
# A unit is USED if its output (after the activation) differs between states (standard deviation above 0.01): this
# reads the same way for ReLU and ELU, a dead ReLU unit and a saturated ELU unit both give one constant.
# usage: python elu_analysis.py <repository src folder> <scratchpad folder> <output csv>
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

source_folder, scratch, csv_path = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, source_folder)
from dqn_common import make_env                     # noqa: E402
from plot_q_values import wrapped_observation       # noqa: E402

SATURATED_BELOW = -3.0          # an ELU unit whose input is below this in every state: gradient exp(-3) = 0.05 at most
USED_ABOVE = 0.01               # a unit is used if the standard deviation of its output over the states is above this

# (label of the row group, environment, activation, folder that holds results/, experiment name, saved networks)
RUN_GROUPS = [
    ("DoorKey 6x6 baseline", "MiniGrid-DoorKey-6x6-v0", "relu", scratch / "step_reward/no_step_penalty", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 6x6 baseline", "MiniGrid-DoorKey-6x6-v0", "elu", scratch / "elu/doorkey_6x6/elu", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 8x8 baseline", "MiniGrid-DoorKey-8x8-v0", "relu", scratch / "elu/doorkey_8x8/relu", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 8x8 baseline", "MiniGrid-DoorKey-8x8-v0", "elu", scratch / "elu/doorkey_8x8/elu", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 6x6 learned penalty", "MiniGrid-DoorKey-6x6-v0", "relu", scratch / "layer_norm/sigmoid_layer_norm", "ddqn_learned_penalty", ["q_net.pt", "critic_net.pt"]),
    ("DoorKey 6x6 learned penalty", "MiniGrid-DoorKey-6x6-v0", "elu", scratch / "elu/learned_penalty_6x6/elu", "ddqn_learned_penalty", ["q_net.pt", "critic_net.pt"]),
]


def all_state_observations(env_id, seed):
    """The observation of every state of the layout: every cell that is not a wall, 4 facing directions, 3 task
    stages (key on the ground, key carried, door open).  (number of states, observation_dim)."""
    observations = []
    for stage in (1, 2, 3):
        env = make_env(env_id, seed, "task")
        env.reset(seed=seed)
        grid = env.unwrapped.grid
        key_position, key, door = None, None, None
        for x in range(env.unwrapped.width):
            for y in range(env.unwrapped.height):
                cell = grid.get(x, y)
                if cell is not None and cell.type == "key":
                    key_position, key = (x, y), cell
                elif cell is not None and cell.type == "door":
                    door = cell
        if stage >= 2:                                  # the key is no longer on the ground
            grid.set(key_position[0], key_position[1], None)
            env.unwrapped.carrying = key if stage == 2 else None
        if stage == 3:
            door.is_open = True
            door.is_locked = False
        for x in range(env.unwrapped.width):
            for y in range(env.unwrapped.height):
                cell = grid.get(x, y)
                if cell is not None and cell.type == "wall":
                    continue
                for direction in range(4):
                    env.unwrapped.agent_pos = np.array([x, y])      # moved by hand, so the map stays in its stage
                    env.unwrapped.agent_dir = direction
                    observations.append(wrapped_observation(env))
    return np.stack(observations).astype(np.float64)


def apply_activation(inputs, activation):
    if activation == "relu":
        return np.maximum(inputs, 0.0)
    return np.where(inputs > 0, inputs, np.exp(np.minimum(inputs, 0.0)) - 1.0)      # ELU


def hidden_inputs_and_outputs(weights, observations, activation):
    """For each of the two hidden layers: (inputs, outputs), both (number of states, hidden_size)."""
    first_weight, first_bias = weights["network.0.weight"].numpy().astype(np.float64), weights["network.0.bias"].numpy().astype(np.float64)
    second_weight, second_bias = weights["network.2.weight"].numpy().astype(np.float64), weights["network.2.bias"].numpy().astype(np.float64)
    first_inputs = observations @ first_weight.T + first_bias
    first_outputs = apply_activation(first_inputs, activation)
    second_inputs = first_outputs @ second_weight.T + second_bias
    second_outputs = apply_activation(second_inputs, activation)
    return [(first_inputs, first_outputs), (second_inputs, second_outputs)]


rows = []
for group, env_id, activation, run_parent, exp_name, network_files in RUN_GROUPS:
    for seed in (1, 2, 3):
        run_dirs = sorted((run_parent / "results").glob(f"{env_id}__{exp_name}__{seed}__*"))
        if not run_dirs or not (run_dirs[-1] / "q_net.pt").exists():
            print(f"missing: {group} {activation} seed {seed}")
            continue
        run_dir = run_dirs[-1]
        total_timesteps = json.load(open(run_dir / "config.json", encoding="utf-8"))["total_timesteps"]
        with open(run_dir / "episodes.csv", newline="", encoding="utf-8") as episode_file:
            last_quarter = [row for row in csv.DictReader(episode_file) if float(row["global_step"]) >= 0.75 * total_timesteps]
        goal_rate = np.mean([float(row["goal_reached"]) for row in last_quarter]) if last_quarter else float("nan")
        episode_length = np.mean([float(row["episodic_length"]) for row in last_quarter]) if last_quarter else float("nan")
        observations = all_state_observations(env_id, seed)
        for network_file in network_files:
            weights = torch.load(run_dir / network_file, map_location="cpu", weights_only=True)
            row = {"runs": group, "activation": activation, "seed": seed, "network": network_file.replace(".pt", ""),
                   "goal_rate_last_quarter": round(float(goal_rate), 3), "steps_per_episode_last_quarter": round(float(episode_length), 1),
                   "states": len(observations)}
            for layer_number, (inputs, outputs) in enumerate(hidden_inputs_and_outputs(weights, observations, activation), start=1):
                active_somewhere = (inputs > 0).any(axis=0)                     # (hidden_size,)
                row[f"layer{layer_number}_active_units"] = int(active_somewhere.sum())
                row[f"layer{layer_number}_used_units"] = int((outputs.std(axis=0) > USED_ABOVE).sum())
                row[f"layer{layer_number}_active_share_per_state"] = round(float((inputs > 0).mean()), 3)
                row[f"layer{layer_number}_far_below_zero_everywhere"] = int((inputs < SATURATED_BELOW).all(axis=0).sum())
            rows.append(row)

# Reference: the same counts for a network that has not been trained (PyTorch's default initialisation, 256 units).
# The first layer is the same for both activations; the second differs because it reads the first layer's outputs.
for env_id in ("MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0"):
    for activation in ("relu", "elu"):
        for seed in (1, 2, 3):
            observations = all_state_observations(env_id, seed)
            torch.manual_seed(seed)
            untrained_network = torch.nn.Sequential(torch.nn.Linear(observations.shape[1], 256), torch.nn.Identity(),
                                                    torch.nn.Linear(256, 256))      # indices 0 and 2, as in QNetwork
            weights = {"network." + name: value.detach() for name, value in untrained_network.state_dict().items()}
            row = {"runs": env_id.split("-")[1] + " " + env_id.split("-")[2] + " not trained", "activation": activation, "seed": seed,
                   "network": "untrained", "goal_rate_last_quarter": float("nan"), "steps_per_episode_last_quarter": float("nan"),
                   "states": len(observations)}
            for layer_number, (inputs, outputs) in enumerate(hidden_inputs_and_outputs(weights, observations, activation), start=1):
                row[f"layer{layer_number}_active_units"] = int((inputs > 0).any(axis=0).sum())
                row[f"layer{layer_number}_used_units"] = int((outputs.std(axis=0) > USED_ABOVE).sum())
                row[f"layer{layer_number}_active_share_per_state"] = round(float((inputs > 0).mean()), 3)
                row[f"layer{layer_number}_far_below_zero_everywhere"] = int((inputs < SATURATED_BELOW).all(axis=0).sum())
            rows.append(row)

with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"{'runs':28} {'act':5} {'seed':4} {'network':10} {'goal':>6} {'steps':>7} | layer 1: {'active':>6} {'used':>5} {'share':>6} {'far<0':>5} | layer 2: {'active':>6} {'used':>5} {'share':>6} {'far<0':>5}")
for row in rows:
    print(f"{row['runs']:28} {row['activation']:5} {row['seed']:4d} {row['network']:10} {row['goal_rate_last_quarter']:6.3f} {row['steps_per_episode_last_quarter']:7.1f} |"
          f"          {row['layer1_active_units']:6d} {row['layer1_used_units']:5d} {row['layer1_active_share_per_state']:6.3f} {row['layer1_far_below_zero_everywhere']:5d} |"
          f"          {row['layer2_active_units']:6d} {row['layer2_used_units']:5d} {row['layer2_active_share_per_state']:6.3f} {row['layer2_far_below_zero_everywhere']:5d}")
print("written", csv_path)
