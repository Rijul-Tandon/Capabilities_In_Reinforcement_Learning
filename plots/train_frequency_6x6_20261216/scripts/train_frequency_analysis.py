"""Baseline and reward-shaped agent with TRAIN_FREQUENCY 128 against the committed 10: how often the real goal is
reached, over training steps and over gradient updates, and a summary row per setting.
Run: python train_frequency_analysis.py <folder with results/ and the log files> <plots folder> <env id>"""

import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run_folder = Path(sys.argv[1])
plots_dir = Path(sys.argv[2])
env_id = sys.argv[3]
plots_dir.mkdir(parents=True, exist_ok=True)

# experiment name -> (legend label, colour, line style, marker, name of its log files).  Colour = agent;
# dashed line with hollow markers = the committed TRAIN_FREQUENCY 10, solid line = 128.
SETTINGS = {
    "ddqn_baseline": ("Baseline, 1 update per 10 steps (committed)", "#257de0", "--", "o", "ddqn_baseline_10"),
    "ddqn_baseline_train_frequency_128": ("Baseline, 1 update per 128 steps", "#257de0", "-", "o", "ddqn_baseline_128"),
    "ddqn_reward_shaping": ("Reward shaping, 1 update per 10 steps (committed)", "#f47230", "--", "^", "ddqn_reward_shaping_10"),
    "ddqn_reward_shaping_train_frequency_128": ("Reward shaping, 1 update per 128 steps", "#f47230", "-", "^", "ddqn_reward_shaping_128"),
}
STEP_BIN = 10_000                                   # left panel: episodes grouped by the step they ended at
UPDATE_BIN_EDGES = 2.0 ** np.arange(5, 16)          # right panel: grouped by gradient updates done, 32, 64, ... 32768 (fewer: one or two episodes per bin)
SOLVED_RUN = 20                                     # "solved" = this many episodes in a row reach the real goal

figure, (step_axis, update_axis) = plt.subplots(1, 2, figsize=(15, 5.6))
summary_rows = []
for experiment_name, (label, color, line_style, marker, log_name) in SETTINGS.items():
    run_dirs = [run_dir for run_dir in sorted(run_folder.glob(f"results/{env_id}__{experiment_name}__*"))
                if run_dir.name.split("__")[1] == experiment_name and (run_dir / "q_net.pt").exists()]
    if not run_dirs:
        continue
    step_curves, update_curves = [], []             # one row per seed
    final_goal_rates, final_episode_lengths, solved_steps, solved_updates, minutes = [], [], [], [], []
    for run_dir in run_dirs:
        with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        total_timesteps = int(config["total_timesteps"])
        train_frequency = int(config["train_frequency"])
        learning_starts = int(config["learning_starts"])
        with open(run_dir / "episodes.csv", "r", encoding="utf-8") as episode_file:
            episodes = list(csv.DictReader(episode_file))
        episode_steps = np.array([int(row["global_step"]) for row in episodes])
        goal_reached = np.array([float(row["goal_reached"]) for row in episodes])
        episode_lengths = np.array([float(row["episodic_length"]) for row in episodes])
        # gradient updates done when the episode ended: one at every multiple of train_frequency after learning_starts
        episode_updates = np.maximum(0, episode_steps // train_frequency - learning_starts // train_frequency)

        step_curve = []
        for bin_start in np.arange(0, total_timesteps, STEP_BIN):
            in_bin = (episode_steps >= bin_start) & (episode_steps < bin_start + STEP_BIN)
            step_curve.append(goal_reached[in_bin].mean() if in_bin.any() else np.nan)
        step_curves.append(step_curve)
        update_curve = []
        for bin_number in range(len(UPDATE_BIN_EDGES) - 1):
            in_bin = (episode_updates >= UPDATE_BIN_EDGES[bin_number]) & (episode_updates < UPDATE_BIN_EDGES[bin_number + 1])
            update_curve.append(goal_reached[in_bin].mean() if in_bin.any() else np.nan)
        update_curves.append(update_curve)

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
        solved_updates.append(episode_updates[solved_at] if solved_at is not None else np.nan)
        # wall-clock time of the run: the last "[mm:ss<" of the progress bar in its log file
        log_text = (run_folder / f"log_{log_name}_{config['seed']}.txt").read_text(encoding="utf-8", errors="ignore")
        elapsed = re.findall(r"\[(\d+):(\d+)<", log_text)[-1]
        minutes.append(int(elapsed[0]) + int(elapsed[1]) / 60)

    seeds = len(run_dirs)
    marker_fill = "white" if line_style == "--" else color
    for axis, x_values, curves in [(step_axis, np.arange(0, total_timesteps, STEP_BIN) + STEP_BIN / 2, np.array(step_curves)),
                                   (update_axis, np.sqrt(UPDATE_BIN_EDGES[:-1] * UPDATE_BIN_EDGES[1:]), np.array(update_curves))]:
        has_data = ~np.isnan(curves).all(axis=0)                # bins in which at least one seed ended an episode
        mean_curve = np.nanmean(curves[:, has_data], axis=0)
        standard_error = np.nanstd(curves[:, has_data], axis=0) / np.sqrt(seeds)
        axis.plot(x_values[has_data], mean_curve, color=color, linestyle=line_style, marker=marker, markersize=6, markerfacecolor=marker_fill,
                  linewidth=2, label=f"{label} ({seeds} seeds)")
        axis.fill_between(x_values[has_data], mean_curve - standard_error, mean_curve + standard_error, color=color, alpha=0.10, linewidth=0)

    summary_rows.append({
        "setting": experiment_name, "train_frequency": train_frequency, "seeds": seeds, "total_timesteps": total_timesteps,
        "gradient_updates_in_the_run": int(total_timesteps // train_frequency - learning_starts // train_frequency),
        "final_quarter_goal_rate": float(np.mean(final_goal_rates)),
        "seeds_with_final_goal_rate_above_0.9": int((np.array(final_goal_rates) >= 0.9).sum()),
        "final_quarter_steps_per_episode": float(np.mean(final_episode_lengths)),
        "seeds_solved": int((~np.isnan(solved_steps)).sum()),
        "median_step_when_solved": float(np.nanmedian(solved_steps)) if not np.isnan(solved_steps).all() else "",
        "median_updates_when_solved": float(np.nanmedian(solved_updates)) if not np.isnan(solved_updates).all() else "",
        "step_when_solved_per_seed": " ".join("-" if np.isnan(step) else str(int(step)) for step in solved_steps),
        "minutes_per_run": float(np.mean(minutes)),
    })

environment_name = env_id.replace("MiniGrid-", "").replace("-v0", "")
step_axis.set_title(f"{environment_name}: the real goal against the DATA collected", fontsize=11, loc="left")
step_axis.set_xlabel(f"Training step (episodes grouped in bins of {STEP_BIN:,} steps)")
update_axis.set_title(f"{environment_name}: the real goal against the gradient UPDATES made", fontsize=11, loc="left")
update_axis.set_xlabel("Gradient updates done (log scale; episodes grouped in bins that double)")
update_axis.set_xscale("log", base=2)
for axis in (step_axis, update_axis):
    axis.set_ylabel("Share of episodes that reach the real goal")
    axis.set_ylim(-0.03, 1.03)
    axis.grid(alpha=0.25)
figure.suptitle("One gradient update per 128 steps against one per 10 steps (batch size 128 in both)", fontsize=13)
handles, labels = step_axis.get_legend_handles_labels()
figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
figure.tight_layout(rect=(0, 0.09, 1, 1))      # leaves the bottom strip for the legend
figure.savefig(plots_dir / "train_frequency_128_vs_10.png", dpi=150)
plt.close(figure)

with open(plots_dir / "train_frequency_128_vs_10.csv", "w", newline="", encoding="utf-8") as summary_file:
    writer = csv.DictWriter(summary_file, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)
for row in summary_rows:
    print(" | ".join(f"{key} {value:.2f}" if isinstance(value, float) else f"{key} {value}" for key, value in row.items()))
