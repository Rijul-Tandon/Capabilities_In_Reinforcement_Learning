"""Layer normalisation in the penalty network, against the same two rules without it: how many penalty sizes are
saturated, the mean penalty per step of each action, and how many steps the actor needs per episode.
Run: python layer_norm_analysis.py <sigmoid + layer norm runs> <mask + layer norm runs> <csv of the runs without layer norm>
     <baseline runs> <folder of dqn_common.py> <plots folder> <env id>"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

new_runs = {"sigmoid alone + layer norm": Path(sys.argv[1]), "sigmoid + mask + layer norm": Path(sys.argv[2])}
old_csv = Path(sys.argv[3])
baseline_runs = Path(sys.argv[4])
sys.path.insert(0, sys.argv[5])
plots_dir = Path(sys.argv[6])
env_id = sys.argv[7]
plots_dir.mkdir(parents=True, exist_ok=True)

import dqn_common

# ---- the runs without layer normalisation: their numbers were written by mask_penalty_analysis.py ----
old_names = {"sigmoid only": "sigmoid alone", "mask over sigmoid values": "sigmoid + mask"}
summary_rows = []
with open(old_csv, "r", encoding="utf-8") as old_file:
    for row in csv.DictReader(old_file):
        if row["version"] in old_names:
            new_row = {column: (value if column == "version" else float(value)) for column, value in row.items()}
            new_row["version"] = old_names[row["version"]]
            new_row["seed"] = int(new_row["seed"])
            summary_rows.append(new_row)

# ---- the runs with layer normalisation: the trained penalty network on every state the two agents visited ----
for version, runs_folder in new_runs.items():
    run_dirs = [run_dir for run_dir in sorted((runs_folder / "results").glob(f"{env_id}__ddqn_learned_penalty__*"))
                if (run_dir / "penalty_net.pt").exists()]
    for run_dir in run_dirs:
        with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        seed = int(config["seed"])
        total_timesteps = int(config["total_timesteps"])
        env = dqn_common.make_env(env_id, seed, config["action_set"])
        num_actions = env.action_space.n
        observation_dim = env.observation_space.shape[0]
        env.close()
        names = dqn_common.action_names(env_id, config["action_set"], num_actions)
        table = dqn_common.TransitionTable.load(run_dir / "transition_table.npz", num_actions)
        penalty_net = dqn_common.TransitionPenaltyNetwork(observation_dim, num_actions, int(config["hidden_size"]))
        penalty_net.load_state_dict(torch.load(run_dir / "penalty_net.pt", map_location="cpu"))
        critic_net = dqn_common.QNetwork(observation_dim, num_actions, int(config["hidden_size"]))
        critic_net.load_state_dict(torch.load(run_dir / "critic_net.pt", map_location="cpu"))
        # the distinct states of the table, as one batch: (states, observation_dim)
        state_bytes = sorted({observation_bytes for observation_bytes, _ in table.next_observation_of})
        states = np.array([np.frombuffer(observation_bytes, dtype=np.float32) for observation_bytes in state_bytes])
        next_states, known = table.next_observations(states)                # (states, num_actions, observation_dim), (states, num_actions)
        with torch.no_grad():
            scores = dqn_common.scores_of_all_actions(penalty_net, torch.tensor(states), torch.tensor(next_states))     # (states, num_actions)
            known_tensor = torch.tensor(known)
            sizes = torch.sigmoid(scores) * known_tensor.float()            # the penalty size of each action, 0 for an untried one
            if "mask" in version:
                # how often each action is the one drawn at a step: the softmax of the sizes of the state
                mask_probabilities = torch.softmax(torch.sigmoid(scores).masked_fill(~known_tensor, float("-inf")) / config["penalty_mask_temperature"], dim=1)
            else:
                mask_probabilities = known_tensor.float()                   # no mask: every action is penalised at every step
            critic_best_action = critic_net(torch.tensor(states)).argmax(dim=1).numpy()                                # (states,)
        scores, sizes, mask_probabilities = scores.numpy(), sizes.numpy(), mask_probabilities.numpy()
        mean_penalties = mask_probabilities * sizes                         # mean penalty size per step of each action
        unchanged = (next_states == states[:, None, :]).all(axis=2) & known  # True where the action changes nothing (s'_a = s)
        complete = known.all(axis=1)                                         # only states in which every action has been tried
        is_critic_best = np.eye(num_actions, dtype=bool)[critic_best_action]                                           # (states, num_actions)

        with open(run_dir / "episodes.csv", "r", encoding="utf-8") as episode_file:
            episodes = list(csv.DictReader(episode_file))
        episode_steps = np.array([int(row["global_step"]) for row in episodes])
        goal_reached = np.array([float(row["goal_reached"]) for row in episodes])
        episode_lengths = np.array([float(row["episodic_length"]) for row in episodes])
        in_turns = (episode_steps >= 0.25 * total_timesteps) & (episode_steps < 0.75 * total_timesteps)
        in_final_quarter = episode_steps >= 0.75 * total_timesteps
        with open(run_dir / "metrics.csv", "r", encoding="utf-8") as metrics_file:
            metrics = [row for row in csv.DictReader(metrics_file) if float(row["global_step"]) >= 0.75 * total_timesteps]

        summary_row = {"version": version, "seed": seed, "states_with_all_actions_tried": int(complete.sum()),
                       "goal_rate_in_the_turns": float(goal_reached[in_turns].mean()),
                       "goal_rate_final_quarter": float(goal_reached[in_final_quarter].mean()),
                       "steps_per_episode_final_quarter": float(episode_lengths[in_final_quarter].mean()),
                       "stuck_rate_final_quarter": float(np.mean([float(row["stuck_rate"]) for row in metrics])),
                       "penalty_per_step_final_quarter": float(np.mean([float(row["mean_penalty"]) for row in metrics])),
                       "lowest_score": float(scores[known].min()), "highest_score": float(scores[known].max()),
                       "share_of_sizes_below_0.01_or_above_0.99": float(((sizes[complete] < 0.01) | (sizes[complete] > 0.99)).mean()),
                       "mean_largest_mask_probability": float(mask_probabilities[complete].max(axis=1).mean()),
                       "share_of_states_with_one_action_drawn_above_99_percent": float((mask_probabilities[complete].max(axis=1) > 0.99).mean()),
                       "mean_penalty_per_step_summed_over_the_actions_of_a_state": float(mean_penalties[complete].sum(axis=1).mean()),
                       "size_of_critic_best_action": float(sizes[complete][is_critic_best[complete]].mean()),
                       "size_of_other_actions": float(sizes[complete][~is_critic_best[complete]].mean()),
                       "mean_penalty_of_critic_best_action": float(mean_penalties[complete][is_critic_best[complete]].mean()),
                       "mean_penalty_of_other_actions": float(mean_penalties[complete][~is_critic_best[complete]].mean()),
                       "share_of_states_where_critic_best_action_is_drawn_most_often": float((mask_probabilities[complete].argmax(axis=1) == critic_best_action[complete]).mean()),
                       "size_where_nothing_changes": float(sizes[complete][unchanged[complete]].mean()),
                       "size_where_something_changes": float(sizes[complete][~unchanged[complete]].mean()),
                       "mean_penalty_where_nothing_changes": float(mean_penalties[complete][unchanged[complete]].mean()),
                       "mean_penalty_where_something_changes": float(mean_penalties[complete][~unchanged[complete]].mean())}
        for action, name in enumerate(names):
            summary_row[f"size_{name}"] = float(sizes[complete, action].mean())
        for action, name in enumerate(names):
            summary_row[f"mask_probability_{name}"] = float(mask_probabilities[complete, action].mean())
        for action, name in enumerate(names):
            summary_row[f"mean_penalty_{name}"] = float(mean_penalties[complete, action].mean())
        # the slope of the sigmoid at each score, size * (1 - size): the factor every gradient to the score is multiplied by
        sigmoid_slopes = (sizes * (1.0 - sizes))[complete]
        summary_row["median_sigmoid_slope"] = float(np.median(sigmoid_slopes))
        summary_row["share_of_scores_with_sigmoid_slope_below_0.0001"] = float((sigmoid_slopes < 1e-4).mean())
        summary_rows.append(summary_row)

# ---- the baseline of the same seeds: steps per episode in the last quarter of training ----
baseline_steps = []
for run_dir in sorted((baseline_runs / "results").glob(f"{env_id}__ddqn_baseline__*")):
    with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
        total_timesteps = int(json.load(config_file)["total_timesteps"])
    with open(run_dir / "episodes.csv", "r", encoding="utf-8") as episode_file:
        episodes = list(csv.DictReader(episode_file))
    lengths = [float(row["episodic_length"]) for row in episodes if int(row["global_step"]) >= 0.75 * total_timesteps]
    baseline_steps.append(float(np.mean(lengths)))
print("baseline steps per episode, last quarter:", " / ".join(f"{value:.1f}" for value in baseline_steps))

columns = []
for row in summary_rows:
    for column in row:
        if column not in columns:
            columns.append(column)
with open(plots_dir / "layer_norm_vs_none.csv", "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(summary_rows)
for row in summary_rows:
    print(" | ".join(f"{column} {value:.3f}" if isinstance(value, float) else f"{column} {value}" for column, value in row.items()))
    print()

# ---- figure: hue = the rule, filled bar = with layer normalisation, hollow bar = without ----
# version -> (colour of the rule, filled?)
STYLES = {"sigmoid alone": ("#257de0", False), "sigmoid alone + layer norm": ("#257de0", True),
          "sigmoid + mask": ("#d9730d", False), "sigmoid + mask + layer norm": ("#d9730d", True)}
action_names_in_order = [column[len("mean_penalty_"):] for column in columns
                         if column.startswith("mean_penalty_") and column[len("mean_penalty_"):] in ("left", "right", "forward", "pickup", "toggle")]
figure, (saturation_axis, action_axis, steps_axis) = plt.subplots(1, 3, figsize=(19, 5.8), gridspec_kw={"width_ratios": [1.0, 2.2, 1.1]})
bar_width = 0.2
for version_number, (version, (color, filled)) in enumerate(STYLES.items()):
    rows = [row for row in summary_rows if row["version"] == version]
    if not rows:
        continue
    bar_style = dict(color=color if filled else "white", edgecolor=color, linewidth=1.6)
    offset = (version_number - 1.5) * bar_width

    # left panel: the share of saturated sizes
    saturated = np.array([row["share_of_sizes_below_0.01_or_above_0.99"] for row in rows])
    saturation_axis.bar(version_number, saturated.mean(), width=0.7, **bar_style)
    saturation_axis.scatter([version_number] * len(saturated), saturated, color="white", edgecolor="#111111", s=22, zorder=3, linewidth=0.8)
    saturation_axis.text(version_number, saturated.max() + 0.02, f"{saturated.mean():.2f}", ha="center", va="bottom", fontsize=9)
    # inside the bar: how far the scores of this version go, over its seeds
    largest_score = max(max(abs(row["lowest_score"]), abs(row["highest_score"])) for row in rows)
    saturation_axis.text(version_number, 0.45, f"scores\nup to\n\u00b1{largest_score:.0f}", ha="center", va="center", fontsize=9,
                         color="white" if filled else "#222222")

    # middle panel: one group of bars per action
    penalties = np.array([[row[f"mean_penalty_{name}"] for name in action_names_in_order] for row in rows])       # (seeds, actions)
    positions = np.arange(len(action_names_in_order)) + offset
    action_axis.bar(positions, penalties.mean(axis=0), width=bar_width - 0.03, label=f"{version}: mean of {len(rows)} seeds (dots: each seed)", **bar_style)
    for seed_values in penalties:
        action_axis.scatter(positions, seed_values, color="white", edgecolor="#111111", s=16, zorder=3, linewidth=0.7)
    for position, value, highest_seed in zip(positions, penalties.mean(axis=0), penalties.max(axis=0)):
        action_axis.text(position, highest_seed + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=7.5)

    # right panel: steps per episode of each seed (no bar: one seed at the 360-step limit would hide the other two)
    steps = np.array([row["steps_per_episode_final_quarter"] for row in rows])
    steps_axis.scatter(version_number + np.linspace(-0.18, 0.18, len(steps)), steps, s=70, zorder=3, linewidth=1.6,
                       color=color if filled else "white", edgecolor=color)
    for seed_position, value in zip(version_number + np.linspace(-0.18, 0.18, len(steps)), steps):
        steps_axis.text(seed_position, value * 1.09, f"{value:.0f}", ha="center", va="bottom", fontsize=8)

version_labels = ["sigmoid\nalone", "sigmoid alone\n+ layer norm", "sigmoid\n+ mask", "sigmoid + mask\n+ layer norm"]
saturation_axis.set_xticks(range(4))
saturation_axis.set_xticklabels(version_labels, fontsize=8.5)
saturation_axis.set_ylim(0, 1.12)
saturation_axis.set_ylabel("Share of penalty sizes below 0.01 or above 0.99")
saturation_axis.set_title("Saturated sizes (the sigmoid passes almost no gradient)", fontsize=11, loc="left")
saturation_axis.grid(axis="y", alpha=0.25)
saturation_axis.set_axisbelow(True)

action_axis.set_xticks(np.arange(len(action_names_in_order)))
action_axis.set_xticklabels(action_names_in_order)
action_axis.set_ylim(0, 1.3)
action_axis.set_ylabel("Mean penalty size per step, over the states (1 = -1 at every step)")
action_axis.set_title("Mean penalty per step the trained network gives each action", fontsize=11, loc="left")
action_axis.legend(fontsize=8.5, frameon=False, loc="upper left")
action_axis.grid(axis="y", alpha=0.25)
action_axis.set_axisbelow(True)

steps_axis.axhspan(min(baseline_steps), max(baseline_steps), color="#000000", alpha=0.10, linewidth=0)
# under the band, where no dot is
steps_axis.text(3.45, min(baseline_steps) * 0.93, f"grey band = baseline, same seeds: {min(baseline_steps):.1f} to {max(baseline_steps):.1f} steps", ha="right", va="top", fontsize=8.5, color="#444444")
steps_axis.set_yscale("log")                                    # one failed seed sits at the 360-step limit
steps_axis.set_ylim(10, 600)
steps_axis.set_yticks([10, 20, 50, 100, 200, 360])
steps_axis.set_yticklabels(["10", "20", "50", "100", "200", "360\n(limit)"])
steps_axis.set_xticks(range(4))
steps_axis.set_xticklabels(version_labels, fontsize=8.5)
steps_axis.set_xlim(-0.5, 3.5)
steps_axis.set_ylabel("Steps per episode, last quarter of training (log scale)")
steps_axis.set_title("The actor's speed, one dot per seed", fontsize=11, loc="left")
steps_axis.grid(axis="y", alpha=0.25)
steps_axis.set_axisbelow(True)

figure.suptitle("DoorKey-6x6: layer normalisation in the penalty network (filled) against the same rule without it (hollow)", fontsize=13)
figure.tight_layout()
figure.savefig(plots_dir / "layer_norm_vs_none.png", dpi=150)
print("saved", plots_dir / "layer_norm_vs_none.png")
