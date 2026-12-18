"""Learning rate 0.003 against the committed 0.0003 for the baseline and the reward-shaped agent, with one gradient
update per 10 steps and per 128 steps: how often the real goal is reached, and how many hidden units are still alive.
Run: python learning_rate_analysis.py <folder of the 0.0003 runs> <folder of the 0.003 runs> <folder of dqn_common.py> <plots folder> <env id>"""

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

committed_folder = Path(sys.argv[1])
new_folder = Path(sys.argv[2])
sys.path.insert(0, sys.argv[3])
plots_dir = Path(sys.argv[4])
env_id = sys.argv[5]
plots_dir.mkdir(parents=True, exist_ok=True)

import dqn_common

# (experiment name, folder of its runs, agent, learning rate, train frequency).  The names of the 0.0003 runs are those
# of run_train_frequency.sh, the names of the 0.003 runs those of train_with_learning_rate.py.
SETTINGS = [
    ("ddqn_baseline", committed_folder, "Baseline", 0.0003, 10),
    ("ddqn_baseline_learning_rate_0.003_train_frequency_10", new_folder, "Baseline", 0.003, 10),
    ("ddqn_reward_shaping", committed_folder, "Reward shaping", 0.0003, 10),
    ("ddqn_reward_shaping_learning_rate_0.003_train_frequency_10", new_folder, "Reward shaping", 0.003, 10),
    ("ddqn_baseline_train_frequency_128", committed_folder, "Baseline", 0.0003, 128),
    ("ddqn_baseline_learning_rate_0.003_train_frequency_128", new_folder, "Baseline", 0.003, 128),
    ("ddqn_reward_shaping_train_frequency_128", committed_folder, "Reward shaping", 0.0003, 128),
    ("ddqn_reward_shaping_learning_rate_0.003_train_frequency_128", new_folder, "Reward shaping", 0.003, 128),
]
AGENT_COLORS = {"Baseline": "#257de0", "Reward shaping": "#f47230"}
AGENT_MARKERS = {"Baseline": "o", "Reward shaping": "^"}
STEP_BIN = 10_000                   # episodes grouped by the step they ended at
SOLVED_RUN = 20                     # "solved" = this many episodes in a row reach the real goal
RANDOM_WALK_STEPS = 10_000          # states on which the hidden units are counted: a random walk in the run's own map

# One panel per train frequency.  Colour = agent; dashed line with hollow markers = the committed 0.0003, solid = 0.003.
figure, axes = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
axis_of_train_frequency = {10: axes[0], 128: axes[1]}
states_of_seed = {}                 # seed -> (states, observation_dim) array of the random walk, made once per seed
summary_rows = []
for experiment_name, run_folder, agent, learning_rate, train_frequency in SETTINGS:
    run_dirs = [run_dir for run_dir in sorted(run_folder.glob(f"results/{env_id}__{experiment_name}__*"))
                if run_dir.name.split("__")[1] == experiment_name and (run_dir / "q_net.pt").exists()]
    if not run_dirs:
        continue
    step_curves = []                # one row per seed
    final_goal_rates, final_episode_lengths, solved_steps, minutes = [], [], [], []
    first_layer_alive, second_layer_alive, q_value_spreads = [], [], []
    for run_dir in run_dirs:
        with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        assert config["learning_rate"] == learning_rate and config["train_frequency"] == train_frequency and config["fixed_layout"]
        seed = int(config["seed"])
        total_timesteps = int(config["total_timesteps"])
        with open(run_dir / "episodes.csv", "r", encoding="utf-8") as episode_file:
            episodes = list(csv.DictReader(episode_file))
        episode_steps = np.array([int(row["global_step"]) for row in episodes])
        goal_reached = np.array([float(row["goal_reached"]) for row in episodes])
        episode_lengths = np.array([float(row["episodic_length"]) for row in episodes])

        step_curve = []
        for bin_start in np.arange(0, total_timesteps, STEP_BIN):
            in_bin = (episode_steps >= bin_start) & (episode_steps < bin_start + STEP_BIN)
            step_curve.append(goal_reached[in_bin].mean() if in_bin.any() else np.nan)
        step_curves.append(step_curve)

        in_final_quarter = episode_steps >= 0.75 * total_timesteps
        final_goal_rates.append(goal_reached[in_final_quarter].mean())
        final_episode_lengths.append(episode_lengths[in_final_quarter].mean())
        # the first episode from which SOLVED_RUN episodes in a row reach the real goal
        solved_at = None
        for first_episode in range(len(goal_reached) - SOLVED_RUN + 1):
            if goal_reached[first_episode:first_episode + SOLVED_RUN].all():
                solved_at = first_episode
                break
        solved_steps.append(episode_steps[solved_at] if solved_at is not None else np.nan)
        # wall-clock time of the run: the last "[mm:ss<" of the progress bar in its log file
        agent_name = "ddqn_baseline" if agent == "Baseline" else "ddqn_reward_shaping"
        log_text = (run_folder / f"log_{agent_name}_{train_frequency}_{seed}.txt").read_text(encoding="utf-8", errors="ignore")
        elapsed = re.findall(r"\[(\d+):(\d+)<", log_text)[-1]
        minutes.append(int(elapsed[0]) + int(elapsed[1]) / 60)

        # States of a random walk in this seed's map (the map is the same in every episode of a --fixed-layout run)
        if seed not in states_of_seed:
            env = dqn_common.make_env(env_id, seed, config["action_set"])
            observation, _ = env.reset(seed=seed)
            states = [observation]
            for _ in range(RANDOM_WALK_STEPS):
                observation, _, terminated, truncated, _ = env.step(env.action_space.sample())
                if terminated or truncated:
                    observation, _ = env.reset(seed=seed)
                states.append(observation)
            states_of_seed[seed] = (np.unique(np.array(states), axis=0), env.action_space.n)
            env.close()
        states, num_actions = states_of_seed[seed]

        # Hidden units of the trained Q-network that are above 0 for at least one of these states.  A unit that is 0
        # for every state passes no gradient through its ReLU, so it can never come back ("dead").
        q_net = dqn_common.QNetwork(states.shape[1], num_actions, int(config["hidden_size"]))
        q_net.load_state_dict(torch.load(run_dir / "q_net.pt", map_location="cpu"))
        with torch.no_grad():
            states_tensor = torch.as_tensor(states)
            first_hidden = q_net.network[1](q_net.network[0](states_tensor))        # (states, hidden_size), after the ReLU
            second_hidden = q_net.network[3](q_net.network[2](first_hidden))        # (states, hidden_size), after the ReLU
            best_q_values = q_net.network[4](second_hidden).max(dim=1).values       # (states,), max over the actions
        first_layer_alive.append(int((first_hidden > 0).any(dim=0).sum()))
        second_layer_alive.append(int((second_hidden > 0).any(dim=0).sum()))
        # largest minus smallest state value: 0 means the network gives the same output for every state
        q_value_spreads.append(float(best_q_values.max() - best_q_values.min()))

    seeds = len(run_dirs)
    color = AGENT_COLORS[agent]
    line_style = "--" if learning_rate == 0.0003 else "-"
    marker_fill = "white" if learning_rate == 0.0003 else color
    label = f"{agent}, learning rate {learning_rate}" + (" (committed)" if learning_rate == 0.0003 else "")
    curves = np.array(step_curves)
    bin_centres = np.arange(0, total_timesteps, STEP_BIN) + STEP_BIN / 2
    has_data = ~np.isnan(curves).all(axis=0)                # bins in which at least one seed ended an episode
    mean_curve = np.nanmean(curves[:, has_data], axis=0)
    standard_error = np.nanstd(curves[:, has_data], axis=0) / np.sqrt(seeds)
    axis = axis_of_train_frequency[train_frequency]
    axis.plot(bin_centres[has_data], mean_curve, color=color, linestyle=line_style, marker=AGENT_MARKERS[agent], markersize=6,
              markerfacecolor=marker_fill, linewidth=2, label=f"{label} ({seeds} seeds)")
    axis.fill_between(bin_centres[has_data], mean_curve - standard_error, mean_curve + standard_error, color=color, alpha=0.10, linewidth=0)

    summary_rows.append({
        "agent": agent, "learning_rate": learning_rate, "train_frequency": train_frequency, "seeds": seeds, "total_timesteps": total_timesteps,
        "final_quarter_goal_rate": float(np.mean(final_goal_rates)),
        "seeds_with_final_goal_rate_above_0.9": int((np.array(final_goal_rates) >= 0.9).sum()),
        "final_goal_rate_per_seed": " ".join(f"{rate:.2f}" for rate in final_goal_rates),
        "final_quarter_steps_per_episode": float(np.mean(final_episode_lengths)),
        "seeds_solved": int((~np.isnan(solved_steps)).sum()),
        "median_step_when_solved": float(np.nanmedian(solved_steps)) if not np.isnan(solved_steps).all() else "",
        "step_when_solved_per_seed": " ".join("-" if np.isnan(step) else str(int(step)) for step in solved_steps),
        "first_layer_units_alive_per_seed": " ".join(str(count) for count in first_layer_alive),
        "second_layer_units_alive_per_seed": " ".join(str(count) for count in second_layer_alive),
        "state_value_spread_per_seed": " ".join(f"{spread:.2f}" for spread in q_value_spreads),
        "minutes_per_run": float(np.mean(minutes)),
    })

environment_name = env_id.replace("MiniGrid-", "").replace("-v0", "")
for train_frequency, axis in axis_of_train_frequency.items():
    axis.set_title(f"{environment_name}: one gradient update per {train_frequency} steps", fontsize=11, loc="left")
    axis.set_xlabel(f"Training step (episodes grouped in bins of {STEP_BIN:,} steps)")
    axis.set_ylim(-0.03, 1.03)
    axis.grid(alpha=0.25)
axes[0].set_ylabel("Share of episodes that reach the real goal")
figure.suptitle("Learning rate 0.003 against the committed 0.0003 (mean of the seeds, band = standard error)", fontsize=13)
handles, labels = axes[0].get_legend_handles_labels()
figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
figure.tight_layout(rect=(0, 0.09, 1, 1))      # leaves the bottom strip for the legend
figure.savefig(plots_dir / "learning_rate_0.003_vs_0.0003.png", dpi=150)
plt.close(figure)

with open(plots_dir / "learning_rate_0.003_vs_0.0003.csv", "w", newline="", encoding="utf-8") as summary_file:
    writer = csv.DictWriter(summary_file, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)
for row in summary_rows:
    print(" | ".join(f"{key} {value:.2f}" if isinstance(value, float) and key != "learning_rate" else f"{key} {value}" for key, value in row.items()))
    print()
