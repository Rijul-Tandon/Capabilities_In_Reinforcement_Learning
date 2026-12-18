"""The learned-penalty agent without the step penalty (STEP_REWARD 0) against with it (-0.01): the penalty size the
trained network gives each action (left, right, forward, pickup, toggle), and how often the actor reaches the goal.
Run: python step_reward_analysis.py <folder with no_step_penalty/ and with_step_penalty/> <folder of dqn_common.py> <plots folder> <env id>"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

runs_folder = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
plots_dir = Path(sys.argv[3])
env_id = sys.argv[4]
plots_dir.mkdir(parents=True, exist_ok=True)

import dqn_common

# folder of the runs -> (legend label, colour)
VERSIONS = {"with_step_penalty": ("step reward -0.01 (before)", "#6b7280"), "no_step_penalty": ("step reward 0 (new)", "#257de0")}
STEP_BIN = 10_000                   # episodes grouped by the step they ended at

figure, (action_axis, goal_axis) = plt.subplots(1, 2, figsize=(15, 5.6))
summary_rows = []
for version_number, (version, (version_label, color)) in enumerate(VERSIONS.items()):
    run_dirs = [run_dir for run_dir in sorted((runs_folder / version / "results").glob(f"{env_id}__ddqn_learned_penalty__*"))
                if (run_dir / "penalty_net.pt").exists()]
    if not run_dirs:
        continue
    sizes_per_seed, goal_curves = [], []            # one row per seed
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
        # the distinct states of the table, as one batch: (states, observation_dim)
        state_bytes = sorted({observation_bytes for observation_bytes, _ in table.next_observation_of})
        states = np.array([np.frombuffer(observation_bytes, dtype=np.float32) for observation_bytes in state_bytes])
        next_states, known = table.next_observations(states)                # (states, num_actions, observation_dim), (states, num_actions)
        with torch.no_grad():
            penalties = dqn_common.penalties_of_all_actions(penalty_net, torch.tensor(states), torch.tensor(next_states), torch.tensor(known))
        sizes = (penalties / dqn_common.PENALTY).numpy()                    # (states, num_actions): penalty sizes, 0 to 1
        # True where the action changes nothing in that state (s'_a = s)
        unchanged = (next_states == states[:, None, :]).all(axis=2) & known
        # only states in which every action has been tried, so that the sizes of a state sum to 1
        complete = known.all(axis=1)
        mean_size_per_action = sizes[complete].mean(axis=0)                 # (num_actions,)
        # in which share of the states each action carries the largest penalty
        largest_share_per_action = np.bincount(sizes[complete].argmax(axis=1), minlength=num_actions) / complete.sum()
        sizes_per_seed.append(mean_size_per_action)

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

        summary_row = {"version": version, "step_reward": config["step_reward"], "seed": seed, "states_with_all_actions_tried": int(complete.sum()),
                       "goal_rate_in_the_turns": float(goal_reached[in_turns].mean()),
                       "goal_rate_final_quarter": float(goal_reached[in_final_quarter].mean()),
                       "steps_per_episode_final_quarter": float(episode_lengths[in_final_quarter].mean()),
                       "size_where_nothing_changes": float(sizes[complete][unchanged[complete]].mean()),
                       "size_where_something_changes": float(sizes[complete][~unchanged[complete]].mean())}
        for action, name in enumerate(names):
            summary_row[f"mean_size_{name}"] = float(mean_size_per_action[action])
        for action, name in enumerate(names):
            summary_row[f"largest_in_share_of_states_{name}"] = float(largest_share_per_action[action])
        summary_rows.append(summary_row)

    # ---- left panel: one group of bars per action, one bar per version; dots = the seeds ----
    sizes_per_seed = np.array(sizes_per_seed)                               # (seeds, num_actions)
    bar_width = 0.38
    bar_positions = np.arange(num_actions) + (version_number - 0.5) * bar_width
    action_axis.bar(bar_positions, sizes_per_seed.mean(axis=0), width=bar_width - 0.03, color=color, label=f"{version_label}: mean of {len(run_dirs)} seeds (dots: each seed)")
    for seed_sizes in sizes_per_seed:
        action_axis.scatter(bar_positions, seed_sizes, color="white", edgecolor="#111111", s=22, zorder=3, linewidth=0.8)
    # the mean is written above the highest seed dot of its bar, so that it does not cover a dot
    for position, value, highest_seed in zip(bar_positions, sizes_per_seed.mean(axis=0), sizes_per_seed.max(axis=0)):
        action_axis.text(position, highest_seed + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    # ---- right panel: the actor's goal rate ----
    bin_centres = np.arange(0, total_timesteps, STEP_BIN) + STEP_BIN / 2
    goal_curves = np.array(goal_curves)
    for seed_curve in goal_curves:
        goal_axis.plot(bin_centres, seed_curve, color=color, linewidth=0.8, alpha=0.45)
    goal_axis.plot(bin_centres, np.nanmean(goal_curves, axis=0), color=color, linewidth=2.4, label=f"{version_label}: mean of {len(run_dirs)} seeds (thin: each seed)")

environment_name = env_id.replace("MiniGrid-", "").replace("-v0", "")
action_axis.set_xticks(np.arange(num_actions))
action_axis.set_xticklabels(names)
action_axis.set_ylabel("Mean penalty size over the states (the five of a state sum to 1)")
action_axis.set_title(f"{environment_name}: penalty size the trained network gives each action", fontsize=11, loc="left")
action_axis.axhline(1 / num_actions, color="#111111", linestyle=":", linewidth=1)
action_axis.text(num_actions - 0.5, 1 / num_actions + 0.008, "equal shares", ha="right", va="bottom", fontsize=8)
action_axis.set_ylim(0, action_axis.get_ylim()[1] + 0.05)      # room above the highest dot for its label
action_axis.grid(axis="y", alpha=0.25)
action_axis.legend(fontsize=9, frameon=False, loc="upper right")
goal_axis.set_title(f"{environment_name}: the actor reaches the goal", fontsize=11, loc="left")
goal_axis.set_xlabel(f"Training step (episodes grouped in bins of {STEP_BIN:,} steps)")
goal_axis.set_ylabel("Share of episodes that reach the goal")
goal_axis.set_ylim(-0.03, 1.03)
goal_axis.grid(alpha=0.25)
goal_axis.axvspan(0.25 * total_timesteps, 0.75 * total_timesteps, color="#000000", alpha=0.04, linewidth=0)   # the turns of the penalty network and the actor
goal_axis.legend(fontsize=9, frameon=False, loc="lower right")
figure.suptitle("Learned penalty (softmax): with the step penalty of -0.01 and without it", fontsize=13)
figure.tight_layout()
figure.savefig(plots_dir / "step_reward_0_vs_minus_0.01.png", dpi=150)
plt.close(figure)

with open(plots_dir / "step_reward_0_vs_minus_0.01.csv", "w", newline="", encoding="utf-8") as summary_file:
    writer = csv.DictWriter(summary_file, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)
for row in summary_rows:
    print(" | ".join(f"{key} {value:.3f}" if isinstance(value, float) else f"{key} {value}" for key, value in row.items()))
    print()
