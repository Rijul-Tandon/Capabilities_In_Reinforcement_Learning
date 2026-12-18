"""Compares the baseline with three ways of giving hindsight goals, from the runs of one results folder: how often the
real goal is reached during training, and the navigation test (the trained greedy agent is asked to walk to every cell).
Run: python her_6x6_analysis.py <folder of dqn_common.py> <results folder> <plots folder> <bin size in steps> <env id> [<env id>]"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from minigrid.core.world_object import Goal

from dqn_common import HIDDEN_SIZE, QNetwork, make_env
from evaluate_goal_navigation import observation_of

results_dir = Path(sys.argv[2])
plots_dir = Path(sys.argv[3])
bin_steps = int(sys.argv[4])            # episodes are grouped by the training step they ended at, in bins of this size
env_ids = sys.argv[5:]
plots_dir.mkdir(parents=True, exist_ok=True)

# experiment name -> (legend label, colour, line style, marker, how the navigation test names the goal)
ARMS = {
    "ddqn_baseline": ("Baseline DDQN (no hindsight goals)", "#666666", "--", "s", "moved"),
    "ddqn_baseline_her": ("HER as committed: goal square moved", "#257de0", "-", "o", "moved"),
    "ddqn_baseline_her_second_square": ("HER, real goal kept + second goal square", "#f47230", "-", "^", "second_square"),
    "ddqn_baseline_her_goal_input": ("HER, real goal kept + goal as (x, y) input", "#00b894", "-", "D", "goal_input"),
}


def navigation_test(run_dir, config, goal_representation):
    """One greedy episode per goal cell: (share of the cells reached, share in the start room, share behind the door,
    whether the real goal is reached)."""
    seed = int(config["seed"])
    env = make_env(config["env_id"], seed, config["action_set"], config["max_steps"])
    env.reset(seed=seed)
    grid_env = env.unwrapped
    observation_dim = env.observation_space.shape[0] + (2 if goal_representation == "goal_input" else 0)
    q_net = QNetwork(observation_dim, env.action_space.n, HIDDEN_SIZE)
    q_net.load_state_dict(torch.load(run_dir / "q_net.pt", map_location="cpu"))

    # the cells a goal is put in: every empty cell except the start, and the real goal's own cell
    start_cell = (int(grid_env.agent_pos[0]), int(grid_env.agent_pos[1]))
    door_x = None
    goal_cells = []
    for x in range(grid_env.width):
        for y in range(grid_env.height):
            cell = grid_env.grid.get(x, y)
            if cell is None and (x, y) != start_cell:
                goal_cells.append((x, y))
            elif cell is not None and cell.type == "goal":
                real_goal_cell = (x, y)
                goal_cells.append((x, y))
            elif cell is not None and cell.type == "door":
                door_x = x

    reached_cells = []
    for goal_cell in goal_cells:
        env.reset(seed=seed)
        if goal_representation == "moved":
            grid_env.grid.set(real_goal_cell[0], real_goal_cell[1], None)      # the real goal is taken away ...
            grid_env.put_obj(Goal(), goal_cell[0], goal_cell[1])               # ... and put in the tested cell
        elif goal_representation == "second_square" and goal_cell != real_goal_cell:
            grid_env.put_obj(Goal(), goal_cell[0], goal_cell[1])               # the real goal stays, a second one is added
        seen_observations = set()
        reached = False
        while True:
            observation = observation_of(env)
            if goal_representation == "goal_input":
                # the image keeps the real goal; the tested cell is named by the two extra inputs
                goal_input = np.array([goal_cell[0] / grid_env.width, goal_cell[1] / grid_env.height], dtype=np.float32)
                observation = np.concatenate([observation, goal_input])
            # greedy policy, deterministic environment: the same observation twice means the agent loops for ever
            if observation.tobytes() in seen_observations:
                break
            seen_observations.add(observation.tobytes())
            with torch.no_grad():
                action = int(torch.argmax(q_net(torch.tensor(observation).unsqueeze(0)), dim=1).item())
            _, _, terminated, truncated, _ = env.step(action)
            if (int(grid_env.agent_pos[0]), int(grid_env.agent_pos[1])) == goal_cell:
                reached = True
                break
            if terminated or truncated:     # stepped on the real goal while another cell was asked for, or ran out of steps
                break
        reached_cells.append(reached)
    env.close()

    reached_cells = np.array(reached_cells, dtype=float)
    behind_door = np.array([door_x is not None and goal_x > door_x for goal_x, _ in goal_cells])
    is_real_goal = np.array([goal_cell == real_goal_cell for goal_cell in goal_cells])
    return (reached_cells.mean(),
            reached_cells[~behind_door].mean(),
            reached_cells[behind_door].mean() if behind_door.any() else np.nan,
            reached_cells[is_real_goal][0])


figure, axes = plt.subplots(2, len(env_ids), figsize=(7.5 * len(env_ids), 9.5), squeeze=False)
summary_rows = []
for column, env_id in enumerate(env_ids):
    environment_name = env_id.replace("MiniGrid-", "").replace("-v0", "")
    curve_axis = axes[0, column]
    bar_axis = axes[1, column]
    is_doorkey = "DoorKey" in env_id
    navigation_of_arm = {}          # experiment name -> (seeds, 4) array of the navigation test's numbers

    for arm, (label, color, line_style, marker, goal_representation) in ARMS.items():
        run_dirs = sorted(results_dir.glob(f"{env_id}__{arm}__*"))
        run_dirs = [run_dir for run_dir in run_dirs if run_dir.name.split("__")[1] == arm and (run_dir / "q_net.pt").exists()]
        if not run_dirs:
            continue
        curves = []                 # one row per seed: the y value of every step bin
        navigation = []
        final_goal_rates = []
        for run_dir in run_dirs:
            with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
                config = json.load(config_file)
            total_timesteps = int(config["total_timesteps"])
            with open(run_dir / "episodes.csv", "r", encoding="utf-8") as episode_file:
                episodes = list(csv.DictReader(episode_file))
            episode_steps = np.array([int(row["global_step"]) for row in episodes])
            goal_reached = np.array([float(row["goal_reached"]) for row in episodes])
            episode_lengths = np.array([float(row["episodic_length"]) for row in episodes])
            # DoorKey: share of the episodes of a bin that reach the real goal.  Empty: every episode reaches it, so
            # the mean number of steps it takes is shown instead.
            values = goal_reached if is_doorkey else episode_lengths
            bin_edges = np.arange(0, total_timesteps + 1, bin_steps)
            curve = []
            for bin_start in bin_edges[:-1]:
                in_bin = (episode_steps >= bin_start) & (episode_steps < bin_start + bin_steps)
                curve.append(values[in_bin].mean() if in_bin.any() else np.nan)
            curves.append(curve)
            final_goal_rates.append(goal_reached[episode_steps >= 0.75 * total_timesteps].mean())
            navigation.append(navigation_test(run_dir, config, goal_representation))
        curves = np.array(curves)
        navigation = np.array(navigation)
        final_goal_rates = np.array(final_goal_rates)
        navigation_of_arm[arm] = navigation
        seeds = len(run_dirs)

        # ---- top: the real goal during training, mean over the seeds, band = one standard error ----
        bin_centres = bin_edges[:-1] + bin_steps / 2
        mean_curve = np.nanmean(curves, axis=0)
        standard_error = np.nanstd(curves, axis=0) / np.sqrt(seeds)
        curve_axis.plot(bin_centres, mean_curve, color=color, linestyle=line_style, marker=marker, markersize=5, linewidth=2, label=f"{label} ({seeds} seeds)")
        curve_axis.fill_between(bin_centres, mean_curve - standard_error, mean_curve + standard_error, color=color, alpha=0.12, linewidth=0)

        summary_rows.append({
            "env_id": env_id, "arm": arm, "seeds": seeds, "total_timesteps": total_timesteps,
            "final_quarter_goal_rate_mean": final_goal_rates.mean(),
            "seeds_with_final_goal_rate_above_0.9": int((final_goal_rates >= 0.9).sum()),
            "seeds_with_final_goal_rate_above_0": int((final_goal_rates > 0).sum()),
            "navigation_all_cells": navigation[:, 0].mean(),
            "navigation_start_room": navigation[:, 1].mean(),
            "navigation_behind_door": np.nanmean(navigation[:, 2]) if is_doorkey else "",
            "seeds_whose_greedy_agent_reaches_real_goal": int(navigation[:, 3].sum()),
        })

    curve_axis.set_title(f"{environment_name}: the real goal during training", fontsize=11, loc="left")
    curve_axis.set_xlabel(f"Training step (episodes grouped in bins of {bin_steps} steps)")
    curve_axis.set_ylabel("Share of episodes that reach the real goal" if is_doorkey else "Steps per episode (lower is better)")
    if is_doorkey:
        curve_axis.set_ylim(-0.03, 1.03)
    curve_axis.grid(alpha=0.25)
    curve_axis.legend(fontsize=8, frameon=False)

    # ---- bottom: the navigation test after training, mean over the seeds, whisker = one standard error ----
    groups = [("cells of the start room", 1), ("cells behind the door", 2)] if is_doorkey else [("all cells", 0)]
    bar_width = 0.8 / len(navigation_of_arm)
    for arm_number, (arm, navigation) in enumerate(navigation_of_arm.items()):
        label, color, _, _, _ = ARMS[arm]
        for group_number, (_, navigation_column) in enumerate(groups):
            shares = navigation[:, navigation_column]
            position = group_number + (arm_number - (len(navigation_of_arm) - 1) / 2) * bar_width
            bar_axis.bar(position, np.nanmean(shares), width=bar_width, color=color, edgecolor="white", linewidth=2,
                         yerr=np.nanstd(shares) / np.sqrt(len(shares)), ecolor="#191919", capsize=3,
                         label=label if group_number == 0 else None)
            bar_axis.text(position, np.nanmean(shares) + np.nanstd(shares) / np.sqrt(len(shares)) + 0.02, f"{100 * np.nanmean(shares):.0f} %",
                          ha="center", va="bottom", fontsize=8, color="#191919")
    bar_axis.set_xticks(range(len(groups)))
    bar_axis.set_xticklabels([group_name for group_name, _ in groups])
    bar_axis.set_ylim(0, 1.08)
    bar_axis.set_ylabel("Share of goal cells the greedy agent reaches")
    bar_axis.set_title(f"{environment_name}: navigation test after training (goal put in each free cell in turn)", fontsize=10, loc="left")
    bar_axis.grid(axis="y", alpha=0.25)
    bar_axis.set_axisbelow(True)
    bar_axis.legend(fontsize=8, frameon=False)

figure.suptitle(f"Baseline against three ways of giving hindsight goals, {summary_rows[0]['total_timesteps']:,} training steps", fontsize=13)
figure.tight_layout()
figure.savefig(plots_dir / f"her_6x6_{summary_rows[0]['total_timesteps'] // 1000}k_steps.png", dpi=150)
plt.close(figure)

with open(plots_dir / f"her_6x6_{summary_rows[0]['total_timesteps'] // 1000}k_steps.csv", "w", newline="", encoding="utf-8") as summary_file:
    writer = csv.DictWriter(summary_file, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)
for row in summary_rows:
    print(" | ".join(f"{key} {value:.3f}" if isinstance(value, float) else f"{key} {value}" for key, value in row.items()))
