# The learned-penalty agent with the second hidden layer and its skip connection in the penalty network (2026-12-20),
# against the same agent with the penalty networks it had before: how well the actor learned, the penalty sizes of the
# last quarter of training, and how many of the final scores sit where the sigmoid passes almost no gradient.
# usage: python penalty_skip_analysis.py <scratchpad folder> <output csv>
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

scratch, csv_path = Path(sys.argv[1]), sys.argv[2]

# (environment, penalty network, folder that holds results/)
RUN_GROUPS = [
    ("MiniGrid-DoorKey-6x6-v0", "256-256 on [s, s', s-s', s'-s] (until 2026-12-19)", scratch / "layer_norm/sigmoid_layer_norm"),
    ("MiniGrid-DoorKey-6x6-v0", "latents, one hidden layer (2026-12-19)", scratch / "latent/learned_penalty_6x6/latent"),
    ("MiniGrid-DoorKey-6x6-v0", "latents, second hidden layer with skip connection", scratch / "penalty_skip/doorkey_6x6"),
    ("MiniGrid-Empty-Random-6x6-v0", "256-256 on [s, s', s-s', s'-s] (until 2026-12-19)", scratch / "layer_norm/empty_sigmoid_layer_norm"),
    ("MiniGrid-Empty-Random-6x6-v0", "latents, second hidden layer with skip connection", scratch / "penalty_skip/empty_6x6"),
]


def layer(weights, name, inputs):
    """Linear -> LayerNorm -> ReLU with the saved weights `name`.0 (linear) and `name`.1 (layer normalisation)."""
    outputs = F.linear(inputs, weights[f"{name}.0.weight"], weights[f"{name}.0.bias"])
    return F.relu(F.layer_norm(outputs, outputs.shape[1:], weights[f"{name}.1.weight"], weights[f"{name}.1.bias"]))


def scores_of_table(weights, observations, next_observations, one_hot_actions):
    """The score of every (state, action) pair of a run's transition table, with the layers the saved penalty network has."""
    if "network.0.weight" in weights:           # until 2026-12-19: two hidden layers on [s, s', s - s', s' - s, one-hot a]
        inputs = torch.cat([observations, next_observations, observations - next_observations, next_observations - observations, one_hot_actions], dim=-1)
        hidden = F.linear(inputs, weights["network.0.weight"], weights["network.0.bias"])
        hidden = F.relu(F.layer_norm(hidden, hidden.shape[1:], weights["network.1.weight"], weights["network.1.bias"]))
        hidden = F.linear(hidden, weights["network.3.weight"], weights["network.3.bias"])
        hidden = F.relu(F.layer_norm(hidden, hidden.shape[1:], weights["network.4.weight"], weights["network.4.bias"]))
        return F.linear(hidden, weights["network.6.weight"], weights["network.6.bias"]).squeeze(-1)
    latents = layer(weights, "state_encoder", observations)                 # z
    next_latents = layer(weights, "state_encoder", next_observations)       # z'
    hidden = layer(weights, "hidden_layer", torch.cat([latents, next_latents, latents - next_latents, next_latents - latents, one_hot_actions], dim=-1))
    if "second_hidden_layer.0.weight" in weights:                           # since 2026-12-20: skip connection around it
        hidden = hidden + layer(weights, "second_hidden_layer", hidden)
    return F.linear(hidden, weights["output_layer.weight"], weights["output_layer.bias"]).squeeze(-1)


rows = []
for env_id, penalty_network, run_parent in RUN_GROUPS:
    for seed in (1, 2, 3):
        run_dirs = sorted((run_parent / "results").glob(f"{env_id}__ddqn_learned_penalty__{seed}__*"))
        if not run_dirs or not (run_dirs[-1] / "q_net.pt").exists():
            print(f"missing: {env_id}, {penalty_network}, seed {seed}")
            continue
        run_dir = run_dirs[-1]
        total_timesteps = json.load(open(run_dir / "config.json", encoding="utf-8"))["total_timesteps"]

        # ---- the actor: goal rate and episode length in the last quarter, first step with a goal rate of 0.95 ----
        episodes = list(csv.DictReader(open(run_dir / "episodes.csv", newline="", encoding="utf-8")))
        steps = np.array([float(row["global_step"]) for row in episodes])
        reached = np.array([float(row["goal_reached"]) for row in episodes])
        lengths = np.array([float(row["episodic_length"]) for row in episodes])
        last_quarter = steps >= 0.75 * total_timesteps
        rolling = np.array([reached[max(0, index - 99):index + 1].mean() for index in range(len(reached))])     # last 100 episodes
        reached_095 = np.where((rolling >= 0.95) & (np.arange(len(rolling)) >= 99))[0]
        first_step_095 = steps[reached_095[0]] if len(reached_095) else float("nan")
        # the lowest goal rate (last 100 episodes) between the end of the warm-up (25%) and the end of training
        lowest_after_warm_up = rolling[steps >= 0.25 * total_timesteps].min()

        # ---- the penalty sizes (0 to 1) logged in the last quarter: steps that change nothing / that change the state ----
        metrics = [row for row in csv.DictReader(open(run_dir / "metrics.csv", newline="", encoding="utf-8")) if float(row["global_step"]) >= 0.75 * total_timesteps]
        penalty_means = {}
        for column in ("penalty_stuck", "penalty_move"):
            values = [float(row[column]) for row in metrics if row[column] not in ("", "nan")]
            penalty_means[column] = float(np.mean(values)) if values else float("nan")

        # ---- the final scores of every (state, action) pair of the transition table ----
        table = np.load(run_dir / "transition_table.npz")
        observations = torch.tensor(table["observations"])                  # (pairs, observation_dim)
        next_observations = torch.tensor(table["next_observations"])
        weights = torch.load(run_dir / "penalty_net.pt", map_location="cpu", weights_only=True)
        num_actions = (weights["network.0.weight"].shape[1] - 4 * observations.shape[1]) if "network.0.weight" in weights \
            else (weights["hidden_layer.0.weight"].shape[1] - 4 * weights["state_encoder.0.weight"].shape[0])
        one_hot_actions = F.one_hot(torch.tensor(table["actions"]), num_actions).float()
        scores = scores_of_table(weights, observations, next_observations, one_hot_actions)
        sizes = torch.sigmoid(scores)
        slopes = sizes * (1 - sizes)            # d sigmoid / d score: the factor on the whole gradient of that score (at most 0.25)
        changes_nothing = (observations == next_observations).all(dim=1)

        rows.append({"env_id": env_id, "penalty_network": penalty_network, "seed": seed,
                     "goal_rate_last_quarter": round(float(reached[last_quarter].mean()), 3),
                     "steps_per_episode_last_quarter": round(float(lengths[last_quarter].mean()), 1),
                     "first_step_goal_rate_095": first_step_095,
                     "lowest_goal_rate_after_warm_up": round(float(lowest_after_warm_up), 2),
                     "penalty_size_stuck_last_quarter": round(penalty_means["penalty_stuck"], 3),
                     "penalty_size_move_last_quarter": round(penalty_means["penalty_move"], 3),
                     "table_pairs": len(scores),
                     "final_size_pairs_that_change_nothing": round(float(sizes[changes_nothing].mean()), 3),
                     "final_size_pairs_that_change_the_state": round(float(sizes[~changes_nothing].mean()), 3),
                     "lowest_score": round(float(scores.min()), 1), "highest_score": round(float(scores.max()), 1),
                     # slope below 0.01: a score beyond +-4.6, a size above 0.99 or below 0.01
                     "share_of_pairs_with_sigmoid_slope_below_001": round(float((slopes < 0.01).float().mean()), 3)})

with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"{'environment':30} {'penalty network':50} seed {'goal':>6} {'steps':>6} {'95% at':>8} {'lowest':>6} {'stuck':>6} {'move':>6} | final: {'nothing':>7} {'change':>7} {'scores':>14} {'slope<0.01':>10}")
for row in rows:
    print(f"{row['env_id']:30} {row['penalty_network']:50} {row['seed']:4d} {row['goal_rate_last_quarter']:6.3f} {row['steps_per_episode_last_quarter']:6.1f} "
          f"{row['first_step_goal_rate_095']:8.0f} {row['lowest_goal_rate_after_warm_up']:6.2f} {row['penalty_size_stuck_last_quarter']:6.3f} {row['penalty_size_move_last_quarter']:6.3f} |        "
          f"{row['final_size_pairs_that_change_nothing']:7.3f} {row['final_size_pairs_that_change_the_state']:7.3f} {row['lowest_score']:6.1f} to {row['highest_score']:<5.1f} {row['share_of_pairs_with_sigmoid_slope_below_001']:10.3f}")
print("written", csv_path)
