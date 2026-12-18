"""The learned penalty with a sampled mask on top of the sigmoid sizes, against the sigmoid alone: for each action the
size, how often the mask draws it and the mean penalty per step, how deterministic the mask is, and how often the
actor reaches the goal.
Run: python mask_penalty_analysis.py <sigmoid-only runs> <mask-over-scores runs> <mask-over-sigmoid-values runs> <folder of dqn_common.py> <plots folder> <env id>"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, sys.argv[4])
plots_dir = Path(sys.argv[5])
env_id = sys.argv[6]
plots_dir.mkdir(parents=True, exist_ok=True)

import dqn_common

# version -> (folder of its runs, legend label, colour)
VERSIONS = {"sigmoid only": (Path(sys.argv[1]), "sigmoid of each score, no mask (yesterday)", "#6b7280"),
            "mask over scores": (Path(sys.argv[2]), "sigmoid + mask drawn from softmax(scores / 0.5)", "#257de0"),
            "mask over sigmoid values": (Path(sys.argv[3]), "sigmoid + mask drawn from softmax(sigmoid values / 0.5)", "#d9730d")}
STEP_BIN = 10_000                   # episodes grouped by the step they ended at

figure, (action_axis, goal_axis) = plt.subplots(1, 2, figsize=(16, 5.8))
summary_rows = []
for version_number, (version, (runs_folder, version_label, color)) in enumerate(VERSIONS.items()):
    run_dirs = [run_dir for run_dir in sorted((runs_folder / "results").glob(f"{env_id}__ddqn_learned_penalty__*"))
                if (run_dir / "penalty_net.pt").exists()]
    if not run_dirs:
        continue
    mean_penalty_per_seed, goal_curves = [], []            # one row per seed
    for run_dir in run_dirs:
        with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        seed = int(config["seed"])
        total_timesteps = int(config["total_timesteps"])

        # ---- the trained penalty network on every state the two agents visited ----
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
            # how often each action is the one that can be penalised at a step, by the rule the run was trained with
            if version == "sigmoid only":
                mask_probabilities = known_tensor.float()                   # no mask: every action is penalised at every step
            elif version == "mask over scores":
                mask_probabilities = torch.softmax(scores.masked_fill(~known_tensor, float("-inf")) / config["penalty_mask_temperature"], dim=1)
            else:
                mask_probabilities = torch.softmax(torch.sigmoid(scores).masked_fill(~known_tensor, float("-inf")) / config["penalty_mask_temperature"], dim=1)
            critic_best_action = critic_net(torch.tensor(states)).argmax(dim=1).numpy()                                # (states,)
        scores, sizes, mask_probabilities = scores.numpy(), sizes.numpy(), mask_probabilities.numpy()
        mean_penalties = mask_probabilities * sizes                         # mean penalty size per step of each action
        # True where the action changes nothing in that state (s'_a = s)
        unchanged = (next_states == states[:, None, :]).all(axis=2) & known
        # only states in which every action has been tried
        complete = known.all(axis=1)
        is_critic_best = np.eye(num_actions, dtype=bool)[critic_best_action]                                           # (states, num_actions)
        mean_penalty_per_seed.append(mean_penalties[complete].mean(axis=0))

        # ---- the actor over training ----
        with open(run_dir / "episodes.csv", "r", encoding="utf-8") as episode_file:
            episodes = list(csv.DictReader(episode_file))
        episode_steps = np.array([int(row["global_step"]) for row in episodes])
        goal_reached = np.array([float(row["goal_reached"]) for row in episodes])
        episode_lengths = np.array([float(row["episodic_length"]) for row in episodes])
        goal_curve = []
        for bin_start in np.arange(0, total_timesteps, STEP_BIN):
            in_bin = (episode_steps >= bin_start) & (episode_steps < bin_start + STEP_BIN)
            goal_curve.append(goal_reached[in_bin].mean() if in_bin.any() else np.nan)
        goal_curves.append(goal_curve)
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
                       # the mask: how close to "always the same action"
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
        summary_rows.append(summary_row)

    # ---- left panel: one group of bars per action, one bar per version; dots = the seeds ----
    mean_penalty_per_seed = np.array(mean_penalty_per_seed)                 # (seeds, num_actions)
    bar_width = 0.27
    bar_positions = np.arange(num_actions) + (version_number - 1) * bar_width
    action_axis.bar(bar_positions, mean_penalty_per_seed.mean(axis=0), width=bar_width - 0.03, color=color, label=f"{version_label}: mean of {len(run_dirs)} seeds (dots: each seed)")
    for seed_values in mean_penalty_per_seed:
        action_axis.scatter(bar_positions, seed_values, color="white", edgecolor="#111111", s=20, zorder=3, linewidth=0.8)
    # the mean is written above the highest seed dot of its bar, so that it does not cover a dot
    for position, value, highest_seed in zip(bar_positions, mean_penalty_per_seed.mean(axis=0), mean_penalty_per_seed.max(axis=0)):
        action_axis.text(position, highest_seed + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=8)

    # ---- right panel: the actor's goal rate, one line per seed ----
    # no mean line: with three seeds a mean of 1, 1 and 0 would describe none of the runs
    bin_centres = np.arange(0, total_timesteps, STEP_BIN) + STEP_BIN / 2
    for seed_number, seed_curve in enumerate(goal_curves):
        goal_axis.plot(bin_centres, seed_curve, color=color, linewidth=1.8, alpha=0.85,
                       label=version if seed_number == 0 else None)

environment_name = env_id.replace("MiniGrid-", "").replace("-v0", "")
action_axis.set_xticks(np.arange(num_actions))
action_axis.set_xticklabels(names)
action_axis.set_ylabel("Mean penalty size per step, over the states (0 = never, 1 = -1 at every step)")
action_axis.set_title(f"{environment_name}: mean penalty per step the trained network gives each action", fontsize=11, loc="left")
action_axis.set_ylim(0, 1.25)                                  # room above the highest dot for its label and for the legend
action_axis.grid(axis="y", alpha=0.25)
action_axis.legend(fontsize=8.5, frameon=False, loc="upper left")
goal_axis.set_title(f"{environment_name}: the actor reaches the goal (one line per seed; shaded = the turns)", fontsize=11, loc="left")
goal_axis.set_xlabel(f"Training step (episodes grouped in bins of {STEP_BIN:,} steps)")
goal_axis.set_ylabel("Share of episodes that reach the goal")
goal_axis.set_ylim(-0.03, 1.03)
goal_axis.grid(alpha=0.25)
goal_axis.axvspan(0.25 * total_timesteps, 0.75 * total_timesteps, color="#000000", alpha=0.04, linewidth=0)   # the turns of the penalty network and the actor
# placed in data coordinates, in the one area no line crosses (between the rise before step 45,000 and the drops after 100,000)
goal_axis.legend(fontsize=9, frameon=False, loc="center left", bbox_to_anchor=(33_000, 0.40), bbox_transform=goal_axis.transData)
figure.suptitle("Learned penalty: one action per step drawn by a softmax mask, on top of the sigmoid sizes, against the sigmoid alone (step reward 0)", fontsize=13)
figure.tight_layout()
figure.savefig(plots_dir / "mask_vs_sigmoid.png", dpi=150)
plt.close(figure)

with open(plots_dir / "mask_vs_sigmoid.csv", "w", newline="", encoding="utf-8") as summary_file:
    writer = csv.DictWriter(summary_file, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)
for row in summary_rows:
    print(" | ".join(f"{key} {value:.3f}" if isinstance(value, float) else f"{key} {value}" for key, value in row.items()))
    print()
