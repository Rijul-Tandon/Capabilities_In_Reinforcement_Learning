# The 64-unit first layer against the two hidden layers of 256 units: how well each run learned, and how many units
# of each layer are active at the end.  A unit is ACTIVE if its input (the value that goes into its ReLU) is above 0
# in at least one state of the layout; a unit that is never active gives 0 for every state and gets no gradient.
# usage: python latent_analysis.py <repository src folder> <scratchpad folder> <output csv>
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

source_folder, scratch, csv_path = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, source_folder)
from dqn_common import make_env                     # noqa: E402
from plot_q_values import wrapped_observation       # noqa: E402

# (label of the row group, environment, layers, folder that holds results/, experiment name, saved networks)
RUN_GROUPS = [
    ("DoorKey 6x6 baseline", "MiniGrid-DoorKey-6x6-v0", "256-256", scratch / "step_reward/no_step_penalty", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 6x6 baseline", "MiniGrid-DoorKey-6x6-v0", "64-256", scratch / "latent/baseline_6x6/latent", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 8x8 baseline", "MiniGrid-DoorKey-8x8-v0", "256-256", scratch / "elu/doorkey_8x8/relu", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 8x8 baseline", "MiniGrid-DoorKey-8x8-v0", "64-256", scratch / "latent/baseline_8x8/latent", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 8x8 baseline", "MiniGrid-DoorKey-8x8-v0", "64-256 + extra layer", scratch / "latent/baseline_8x8/extra_layer", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 8x8 baseline", "MiniGrid-DoorKey-8x8-v0", "64-256, layer norm", scratch / "latent/baseline_8x8/layer_norm", "ddqn_baseline", ["q_net.pt"]),
    ("DoorKey 6x6 learned penalty", "MiniGrid-DoorKey-6x6-v0", "256-256", scratch / "layer_norm/sigmoid_layer_norm", "ddqn_learned_penalty", ["q_net.pt", "critic_net.pt"]),
    ("DoorKey 6x6 learned penalty", "MiniGrid-DoorKey-6x6-v0", "64-256", scratch / "latent/learned_penalty_6x6/latent", "ddqn_learned_penalty", ["q_net.pt", "critic_net.pt"]),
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
    return torch.tensor(np.stack(observations), dtype=torch.float32)


def relu_inputs_of_each_layer(weights, observations):
    """The values that go into the ReLU of every hidden layer of a saved Q-network, for every state: a list of
    (number of states, units of the layer) tensors, first layer first."""
    if "network.0.weight" in weights:                   # the two hidden layers of 256 units used until 2026-12-19
        first_inputs = F.linear(observations, weights["network.0.weight"], weights["network.0.bias"])
        second_inputs = F.linear(F.relu(first_inputs), weights["network.2.weight"], weights["network.2.bias"])
        return [first_inputs, second_inputs]
    # the layers of QNetwork: latent, hidden layer, and the extra layer of the large grids if the run has it
    latent_inputs = F.linear(observations, weights["state_encoder.0.weight"], weights["state_encoder.0.bias"])
    if "state_encoder.1.weight" in weights:             # the layer_norm variant: layer normalisation before the ReLU
        latent_inputs = F.layer_norm(latent_inputs, latent_inputs.shape[1:], weights["state_encoder.1.weight"], weights["state_encoder.1.bias"])
    hidden_inputs = F.linear(F.relu(latent_inputs), weights["hidden_layer.0.weight"], weights["hidden_layer.0.bias"])
    if "hidden_layer.1.weight" in weights:
        hidden_inputs = F.layer_norm(hidden_inputs, hidden_inputs.shape[1:], weights["hidden_layer.1.weight"], weights["hidden_layer.1.bias"])
    if "extra_layer.0.weight" not in weights:
        return [latent_inputs, hidden_inputs]
    extra_inputs = F.linear(F.relu(hidden_inputs), weights["extra_layer.0.weight"], weights["extra_layer.0.bias"])
    extra_inputs = F.layer_norm(extra_inputs, extra_inputs.shape[1:], weights["extra_layer.1.weight"], weights["extra_layer.1.bias"])
    return [latent_inputs, hidden_inputs, extra_inputs]


rows = []
for group, env_id, layers, run_parent, exp_name, network_files in RUN_GROUPS:
    for seed in (1, 2, 3):
        run_dirs = sorted((run_parent / "results").glob(f"{env_id}__{exp_name}__{seed}__*"))
        if not run_dirs or not (run_dirs[-1] / "q_net.pt").exists():
            print(f"missing: {group}, {layers}, seed {seed}")
            continue
        run_dir = run_dirs[-1]
        total_timesteps = json.load(open(run_dir / "config.json", encoding="utf-8"))["total_timesteps"]
        episodes = list(csv.DictReader(open(run_dir / "episodes.csv", newline="", encoding="utf-8")))
        steps = np.array([float(row["global_step"]) for row in episodes])
        reached = np.array([float(row["goal_reached"]) for row in episodes])
        lengths = np.array([float(row["episodic_length"]) for row in episodes])
        last_quarter = steps >= 0.75 * total_timesteps
        # goal rate of the last 100 episodes; the first step at which it is 0.95 or more (nan if never)
        rolling = np.array([reached[max(0, index - 99):index + 1].mean() for index in range(len(reached))])
        reached_095 = np.where((rolling >= 0.95) & (np.arange(len(rolling)) >= 99))[0]
        first_step_095 = steps[reached_095[0]] if len(reached_095) else float("nan")
        # learned penalty: the penalty sizes (0 to 1) logged in the last quarter, for steps that change nothing / the state
        metrics = [row for row in csv.DictReader(open(run_dir / "metrics.csv", newline="", encoding="utf-8")) if float(row["global_step"]) >= 0.75 * total_timesteps]
        penalty_means = {}
        for column in ("penalty_stuck", "penalty_move"):
            values = [float(row[column]) for row in metrics if row[column] not in ("", "nan")]
            penalty_means[column] = round(float(np.mean(values)), 3) if values and exp_name == "ddqn_learned_penalty" else float("nan")
        observations = all_state_observations(env_id, seed)
        for network_file in network_files:
            weights = torch.load(run_dir / network_file, map_location="cpu", weights_only=True)
            row = {"runs": group, "layers": layers, "seed": seed, "network": network_file.replace(".pt", ""),
                   "goal_rate_last_quarter": round(float(reached[last_quarter].mean()), 3),
                   "steps_per_episode_last_quarter": round(float(lengths[last_quarter].mean()), 1),
                   "first_step_goal_rate_095": first_step_095,
                   "penalty_size_stuck_last_quarter": penalty_means["penalty_stuck"], "penalty_size_move_last_quarter": penalty_means["penalty_move"],
                   "states": len(observations)}
            layer_inputs = relu_inputs_of_each_layer(weights, observations)
            for layer_number in (1, 2, 3):
                if layer_number > len(layer_inputs):    # this network has no third hidden layer
                    row[f"layer{layer_number}_units"], row[f"layer{layer_number}_active_units"], row[f"layer{layer_number}_active_share_per_state"] = "", "", ""
                    continue
                inputs = layer_inputs[layer_number - 1]                                     # (states, units)
                row[f"layer{layer_number}_units"] = inputs.shape[1]
                row[f"layer{layer_number}_active_units"] = int((inputs > 0).any(dim=0).sum())      # above 0 in at least one state
                row[f"layer{layer_number}_active_share_per_state"] = round(float((inputs > 0).float().mean()), 3)
            rows.append(row)

with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"{'runs':28} {'layers':21} {'seed':4} {'network':10} {'goal':>6} {'steps':>6} {'95% at':>8} {'stuck':>6} {'move':>6} | active units of each layer (share of units above 0 per state)")
for row in rows:
    layer_texts = [f"{row[f'layer{n}_active_units']:>3} of {row[f'layer{n}_units']:<3} ({row[f'layer{n}_active_share_per_state']:.2f})"
                   for n in (1, 2, 3) if row[f"layer{n}_units"] != ""]
    print(f"{row['runs']:28} {row['layers']:21} {row['seed']:4d} {row['network']:10} {row['goal_rate_last_quarter']:6.3f} {row['steps_per_episode_last_quarter']:6.1f} "
          f"{row['first_step_goal_rate_095']:8.0f} {row['penalty_size_stuck_last_quarter']:6.3f} {row['penalty_size_move_last_quarter']:6.3f} | " + "   ".join(layer_texts))
print("written", csv_path)
