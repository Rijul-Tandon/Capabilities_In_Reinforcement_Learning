"""Figures of the transfer-learning workflow (run_transfer_learning.yml): every agent on a target layout, started from
the networks of its own run on another layout ("transferred") against started from scratch on the same target layout."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# load_runs: the runs of one environment, {experiment name: [run, ...]}, a run = the columns of episodes.csv and
# metrics.csv as arrays.  mean_over_seeds: the smoothed curve of several runs on a common step grid (grid, mean, std).
from plot_game_learned_penalty import load_runs, mean_over_seeds

AGENT_LABELS = {"ddqn_baseline": "Baseline DDQN", "ddqn_reward_shaping": "RS-DDQN (manual penalty)",
                "ddqn_learned_penalty": "LP-DDQN (learned penalty)"}
AGENT_COLORS = {"ddqn_baseline": "#1f77b4", "ddqn_reward_shaping": "#ff7f0e", "ddqn_learned_penalty": "#2ca02c"}
# The four kinds of transfer, (source environment, target environment), in the order of the panels.  A transferred
# run has the experiment name <agent>_from_<source> and runs on the target environment (set by the workflow).
TRANSFERS = [("DoorKey", "DoorKey"), ("Empty", "Empty"), ("DoorKey", "Empty"), ("Empty", "DoorKey")]
ROLLING_EPISODES = 20       # episodes averaged at every point of a curve
REACHED_GOAL_RATE = 0.9     # a run "has learned the task" when its goal-rate curve first reaches this value
EARLY_FRACTION = 0.1        # "early" = the first tenth of training
# the numbers of one run written to transfer_summary.csv (run_summary)
SUMMARY_COLUMNS = ["early_goal_rate", "mean_goal_rate", "steps_to_reach", "goal_rate_after_reach", "final_goal_rate"]


def mean_or_nan(values):
    """Mean of the values that are not NaN; NaN if there is none."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) > 0 else np.nan


def transferred_and_scratch_runs(runs_by_environment, source, target, agent):
    """The runs of one agent on the target environment that started from its run on the source environment, and
    its from-scratch runs on the same target seeds."""
    target_runs = runs_by_environment[target]                               # {experiment name: [run, ...]}
    transferred_runs = target_runs.get(f"{agent}_from_{source}", [])
    target_seeds = [run["seed"] for run in transferred_runs]
    # only the seeds that were a target: seed 1 was trained from scratch too, but only as a source
    scratch_runs = [run for run in target_runs.get(agent, []) if run["seed"] in target_seeds]
    return transferred_runs, scratch_runs


def run_summary(run):
    """How fast and how stably one run learned: the SUMMARY_COLUMNS, from the goal reached (1 / 0) of its episodes."""
    episode_steps = run["episode_steps"]            # the step at which each episode ended
    goal_reached = run["goal_reached"]              # 1 / 0 per episode
    total_timesteps = run["total_timesteps"]
    # the curve the figures draw for this run: the goal rate of the last ROLLING_EPISODES episodes, on the step grid
    grid, goal_rate_curve, _ = mean_over_seeds([run], "episode_steps", "goal_reached", smooth_window=ROLLING_EPISODES)
    # grid points at which the curve is at or above the threshold (the NaN points before the first value never are)
    reached_points = np.flatnonzero(goal_rate_curve >= REACHED_GOAL_RATE)
    steps_to_reach = float(grid[reached_points[0]]) if len(reached_points) > 0 else np.nan      # NaN: never reached
    return {
        # goal rate of the episodes that ended in the first tenth of training: the head start
        "early_goal_rate": mean_or_nan(goal_reached[episode_steps < EARLY_FRACTION * total_timesteps]),
        # mean height of the goal-rate curve = the area under it as a share of the largest possible area: speed of learning
        "mean_goal_rate": mean_or_nan(goal_rate_curve),
        "steps_to_reach": steps_to_reach,
        # goal rate of all episodes after the threshold was first reached: below it, the agent lost the goal again (stability)
        "goal_rate_after_reach": mean_or_nan(goal_reached[episode_steps > steps_to_reach]),
        "final_goal_rate": mean_or_nan(goal_reached[episode_steps >= 0.75 * total_timesteps]),     # the last quarter of training
    }


def plot_curves(runs_by_environment, column, ylabel, title, path):
    """One panel per kind of transfer: a column of episodes.csv over training, per agent transferred (solid) and
    from scratch (dashed), mean over the seed pairs with a band of one standard deviation."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for axis, (source, target) in zip(axes.flat, TRANSFERS):
        num_pairs = 0
        for agent in AGENT_LABELS:
            transferred_runs, scratch_runs = transferred_and_scratch_runs(runs_by_environment, source, target, agent)
            num_pairs = max(num_pairs, len(transferred_runs))
            for runs, line_style, start in [(transferred_runs, "-", "transferred"), (scratch_runs, "--", "from scratch")]:
                if not runs:
                    continue
                grid, mean, std = mean_over_seeds(runs, "episode_steps", column, smooth_window=ROLLING_EPISODES)
                if mean is None:        # no run has enough episodes for one point of the curve
                    continue
                axis.plot(grid, mean, color=AGENT_COLORS[agent], linestyle=line_style, label=f"{AGENT_LABELS[agent]}: {start}")
                axis.fill_between(grid, mean - std, mean + std, color=AGENT_COLORS[agent], alpha=0.10)
                axis.set_xlim(0, grid[-1])      # from step 0: a curve has no point before its first ROLLING_EPISODES episodes
        axis.set_title(f"{source} (seed k)  →  {target} (seed k+1), {num_pairs} seed pair(s)")
        axis.set_xlabel("Training step on the target")
        axis.set_ylabel(ylabel)
        axis.tick_params(labelleft=True)        # the shared y axis hides the numbers of the right column
        axis.grid(alpha=0.3)
    # one legend for the four panels, under them (every panel has the same curves; the first panel's are listed)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.07, 1, 1))       # leaves the bottom 7 % of the figure to the legend
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_gain(summary_rows, path):
    """Two panels of bars, one group per kind of transfer and one bar per agent: what starting from the source
    networks gained over starting from scratch (mean over the seed pairs; one dot per pair)."""
    # (number of run_summary, panel title, +1: transferred minus scratch / -1: scratch minus transferred)
    panels = [("mean_goal_rate", "Mean goal rate over training (area under the curve):\ntransferred − from scratch", 1.0),
              ("steps_to_reach", f"Steps until the goal rate first reaches {REACHED_GOAL_RATE}:\nfrom scratch − transferred (steps saved)", -1.0)]
    # (source, target, agent, target seed, start) -> the summary row of that run
    row_of = {(row["source"], row["target"], row["agent"], row["target_seed"], row["start"]): row for row in summary_rows}
    target_seeds = sorted({row["target_seed"] for row in summary_rows})
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for axis, (column, panel_title, sign) in zip(axes, panels):
        for group, (source, target) in enumerate(TRANSFERS):
            for agent_number, agent in enumerate(AGENT_LABELS):
                gains = []      # one per seed pair: the transferred run against the scratch run on the same target seed
                for target_seed in target_seeds:
                    transferred_row = row_of.get((source, target, agent, target_seed, "transferred"))
                    scratch_row = row_of.get((source, target, agent, target_seed, "scratch"))
                    if transferred_row is None or scratch_row is None:
                        continue
                    transferred_value, scratch_value = transferred_row[column], scratch_row[column]
                    # a run that never reached the threshold counts as the whole training length
                    if np.isnan(transferred_value):
                        transferred_value = transferred_row["total_timesteps"]
                    if np.isnan(scratch_value):
                        scratch_value = scratch_row["total_timesteps"]
                    gains.append(sign * (transferred_value - scratch_value))
                if not gains:
                    continue
                bar_position = group + (agent_number - 1) * 0.26        # the three agents side by side around the group's centre
                axis.bar(bar_position, np.mean(gains), width=0.24, color=AGENT_COLORS[agent], alpha=0.75,
                         label=AGENT_LABELS[agent] if group == 0 else None)
                axis.scatter([bar_position] * len(gains), gains, color="black", s=12, zorder=3)
        axis.axhline(0.0, color="black", linewidth=0.8)     # above the line: the transfer helped
        axis.set_xticks(range(len(TRANSFERS)))
        axis.set_xticklabels([f"{source} → {target}" for source, target in TRANSFERS])
        axis.set_title(panel_title, fontsize=10)
        axis.grid(axis="y", alpha=0.3)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
    figure.suptitle("Gain from transfer (above 0: the transferred run was better; dots: the seed pairs)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_learned_penalty(runs_by_environment, path):
    """One panel per kind of transfer: the penalty size the learned-penalty agent's network gives the transitions that
    change nothing and the ones that move, over training on the target, transferred against from scratch."""
    # metrics.csv column -> (line style, meaning)
    penalty_columns = {"penalty_stuck": ("-", "transitions that change nothing"), "penalty_move": ("--", "transitions that change the state")}
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for axis, (source, target) in zip(axes.flat, TRANSFERS):
        transferred_runs, scratch_runs = transferred_and_scratch_runs(runs_by_environment, source, target, "ddqn_learned_penalty")
        for runs, color, start in [(transferred_runs, AGENT_COLORS["ddqn_learned_penalty"], "transferred"), (scratch_runs, "#7f7f7f", "from scratch")]:
            for column, (line_style, meaning) in penalty_columns.items():
                if not runs:
                    continue
                grid, mean, std = mean_over_seeds(runs, "global_step", column)
                if mean is None:
                    continue
                axis.plot(grid, mean, color=color, linestyle=line_style, label=f"{start}: {meaning}")
                axis.fill_between(grid, mean - std, mean + std, color=color, alpha=0.10)
        axis.set_title(f"{source} (seed k)  →  {target} (seed k+1)")
        axis.set_xlabel("Training step on the target")
        axis.set_ylabel("Penalty size (0 = none, 1 = full)")
        axis.tick_params(labelleft=True)
        axis.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    figure.suptitle("Learned penalty on the target: does the network brought from the source still separate the two kinds of transition?\n"
                    "(a transferred run uses the source's penalties from step 0; from scratch there is none in the first quarter)")
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--grid-size", default="6x6")       # the grid size the workflow was run with
    parser.add_argument("--plots-dir", default="plots/transfer_learning")
    args = parser.parse_args()

    runs_by_environment = {
        "Empty": load_runs(args.results_dir, f"MiniGrid-Empty-Random-{args.grid_size}-v0"),
        "DoorKey": load_runs(args.results_dir, f"MiniGrid-DoorKey-{args.grid_size}-v0"),
    }
    if not any(runs_by_environment.values()):
        print(f"No {args.grid_size} runs in {args.results_dir}")
        return
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ---- the numbers: one row per run that takes part in a comparison ----
    summary_rows = []
    for source, target in TRANSFERS:
        for agent in AGENT_LABELS:
            transferred_runs, scratch_runs = transferred_and_scratch_runs(runs_by_environment, source, target, agent)
            for runs, start in [(transferred_runs, "transferred"), (scratch_runs, "scratch")]:
                for run in runs:
                    # a run that was cut off very early has no curve to summarise
                    if "goal_reached" not in run or len(run["goal_reached"]) <= ROLLING_EPISODES:
                        continue
                    summary_rows.append({"source": source, "target": target, "agent": agent, "target_seed": run["seed"],
                                         "start": start, "total_timesteps": run["total_timesteps"], **run_summary(run)})
    with open(plots_dir / "transfer_summary.csv", "w", newline="", encoding="utf-8") as summary_file:
        summary_writer = csv.DictWriter(summary_file, fieldnames=["source", "target", "agent", "target_seed", "start", "total_timesteps"] + SUMMARY_COLUMNS)
        summary_writer.writeheader()
        summary_writer.writerows(summary_rows)

    # ---- the same numbers as the mean over the seed pairs, printed to the workflow log ----
    for source, target in TRANSFERS:
        print(f"\n{source} -> {target}   (mean over the target seeds; steps_to_reach: of the runs that reached {REACHED_GOAL_RATE})")
        for agent in AGENT_LABELS:
            for start in ["transferred", "scratch"]:
                rows = [row for row in summary_rows if (row["source"], row["target"], row["agent"], row["start"]) == (source, target, agent, start)]
                if rows:
                    numbers = ", ".join(f"{column} {mean_or_nan([row[column] for row in rows]):.3g}" for column in SUMMARY_COLUMNS)
                    print(f"  {AGENT_LABELS[agent]:28s} {start:11s} ({len(rows)} runs): {numbers}")

    # ---- the figures ----
    plot_curves(runs_by_environment, "goal_reached", "Goal rate",
                f"Goal rate on the target layout ({args.grid_size}, moving average over {ROLLING_EPISODES} episodes): transferred against from scratch",
                plots_dir / "transfer_goal_rate.png")
    plot_curves(runs_by_environment, "episodic_return", "Episodic return (original reward)",
                f"Episodic return on the target layout ({args.grid_size}, moving average over {ROLLING_EPISODES} episodes): transferred against from scratch",
                plots_dir / "transfer_episodic_return.png")
    plot_gain(summary_rows, plots_dir / "transfer_gain.png")
    plot_learned_penalty(runs_by_environment, plots_dir / "transfer_learned_penalty.png")
    print(f"\nPlots and transfer_summary.csv written to {plots_dir}")


if __name__ == "__main__":
    main()
