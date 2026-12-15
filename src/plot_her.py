"""Figures of the hindsight-experience-replay workflow (run_her_experiments.yml): every agent trained on one grid with
hindsight goals in its replay batches (--her) against the same agent without them, on the same seeds."""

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
ROLLING_EPISODES = 20                   # episodes averaged at every point of a curve
PLAIN_COLOR = "#7f7f7f"                 # grey: the run without hindsight goals


def mean_or_nan(values):
    """Mean of the values that are not NaN; NaN if there is none."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) > 0 else np.nan


def draw_curve(axis, runs, steps_key, column, smooth_window, color, line_style, label):
    """The mean curve of one column over the seeds (band: one standard deviation); nothing if no run has the column."""
    if not runs:
        return
    grid, mean, std = mean_over_seeds(runs, steps_key, column, smooth_window=smooth_window)
    if mean is None:            # no run has enough rows for one point of the curve
        return
    axis.plot(grid, mean, color=color, linestyle=line_style, label=f"{label} ({len(runs)} seeds)")
    axis.fill_between(grid, mean - std, mean + std, color=color, alpha=0.10)


def plot_curves_per_agent(her_runs, plain_runs, column, ylabel, title, path):
    """One panel per agent: a column of episodes.csv over training, with hindsight goals (colour) and without (grey, dashed)."""
    figure, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for axis, agent in zip(axes, AGENT_LABELS):
        draw_curve(axis, her_runs[agent], "episode_steps", column, ROLLING_EPISODES, AGENT_COLORS[agent], "-", "with hindsight goals (--her)")
        draw_curve(axis, plain_runs[agent], "episode_steps", column, ROLLING_EPISODES, PLAIN_COLOR, "--", "without")
        axis.set_title(AGENT_LABELS[agent], fontsize=10)
        axis.set_xlabel("Training step")
        axis.set_ylabel(ylabel)
        axis.tick_params(labelleft=True)        # the shared y axis hides the numbers of the other panels
        axis.grid(alpha=0.3)
        if axis.get_legend_handles_labels()[0]:     # no legend for a panel without a curve (an agent without runs)
            axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_hindsight_goals(her_runs, title, path):
    """What the relabelling did in the --her runs, over training: the share of a replay batch that was given a
    hindsight goal (left) and the share that reached it, i.e. got the goal reward (right).  One curve per agent."""
    # metrics.csv column -> y axis label
    panels = {"hindsight_share": "Share of the batch with a hindsight goal",
              "hindsight_reached": "Share of the batch that reached its hindsight goal"}
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, (column, ylabel) in zip(axes, panels.items()):
        for agent in AGENT_LABELS:
            draw_curve(axis, her_runs[agent], "global_step", column, 1, AGENT_COLORS[agent], "-", AGENT_LABELS[agent])
        axis.set_xlabel("Training step")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        if axis.get_legend_handles_labels()[0]:     # no legend for a panel without a curve (an agent without runs)
            axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_learned_penalty(her_runs, plain_runs, path):
    """The penalty size the learned-penalty agent's network gives the transitions that change nothing and the ones
    that move, over training: with hindsight goals (green) and without (grey)."""
    # metrics.csv column -> (line style, meaning)
    penalty_columns = {"penalty_stuck": ("-", "transitions that change nothing"), "penalty_move": ("--", "transitions that change the state")}
    agent = "ddqn_learned_penalty"
    figure, axis = plt.subplots(figsize=(11, 5.5))
    for column, (line_style, meaning) in penalty_columns.items():
        draw_curve(axis, her_runs[agent], "global_step", column, 1, AGENT_COLORS[agent], line_style, f"with hindsight goals: {meaning}")
        draw_curve(axis, plain_runs[agent], "global_step", column, 1, PLAIN_COLOR, line_style, f"without: {meaning}")
    axis.set_title("Learned penalty with and without hindsight goals: does the network still separate the two kinds of transition?", fontsize=10)
    axis.set_xlabel("Training step")
    axis.set_ylabel("Penalty size (0 = none, 1 = full)")
    axis.grid(alpha=0.3)
    if axis.get_legend_handles_labels()[0]:         # no legend if there is no learned-penalty run
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--env-id", default="MiniGrid-DoorKey-20x20-v0")     # the one environment of all runs
    parser.add_argument("--plots-dir", default="plots/her")
    args = parser.parse_args()

    # ---- the runs: her_runs[agent] = the runs with --her, plain_runs[agent] = the runs without ----
    runs_of_environment = load_runs(args.results_dir, args.env_id)      # {experiment name: [run, ...]}
    her_runs = {}
    plain_runs = {}
    for agent in AGENT_LABELS:
        # the runs with --her have the experiment name <agent>_her, the runs without it <agent> (set by the workflow)
        her_runs[agent] = runs_of_environment.get(f"{agent}_her", [])
        plain_runs[agent] = runs_of_environment.get(agent, [])
    if not any(her_runs.values()) and not any(plain_runs.values()):
        print(f"No {args.env_id} runs in {args.results_dir}")
        return
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ---- the numbers: one row per run in her_summary.csv, and their mean over the seeds in the workflow log ----
    summary_columns = ["agent", "seed", "replay", "total_timesteps", "last_logged_step", "episodes", "first_goal_step", "goal_rate", "final_goal_rate"]
    summary_rows = []
    for agent in AGENT_LABELS:
        print(f"\n{AGENT_LABELS[agent]}   (mean over the seeds)")
        for replay, runs in [("her", her_runs[agent]), ("plain", plain_runs[agent])]:
            replay_rows = []
            for run in runs:
                if "goal_reached" not in run:       # a run without one finished episode
                    continue
                episode_steps = run["episode_steps"]        # the step at which each episode ended
                goal_reached = run["goal_reached"]          # 1 / 0 per episode
                steps_of_goals = episode_steps[goal_reached > 0]
                replay_rows.append({
                    "agent": agent, "seed": run["seed"], "replay": replay,
                    "total_timesteps": run["total_timesteps"],
                    "last_logged_step": int(episode_steps[-1]),     # far below total_timesteps: the run was stopped by the time limit
                    "episodes": len(goal_reached),
                    "first_goal_step": int(steps_of_goals[0]) if len(steps_of_goals) > 0 else "",    # empty: the goal was never reached
                    "goal_rate": mean_or_nan(goal_reached),         # of all episodes of the run
                    # of the episodes that ended in the last quarter of the run (empty for a run that was stopped before it)
                    "final_goal_rate": mean_or_nan(goal_reached[episode_steps >= 0.75 * run["total_timesteps"]]),
                })
            if replay_rows:
                print(f"  {replay:5s} ({len(replay_rows)} runs of {replay_rows[0]['total_timesteps']} steps): "
                      f"goal_rate {mean_or_nan([row['goal_rate'] for row in replay_rows]):.3f}, "
                      f"final_goal_rate {mean_or_nan([row['final_goal_rate'] for row in replay_rows]):.3f}")
            summary_rows.extend(replay_rows)
    with open(plots_dir / "her_summary.csv", "w", newline="", encoding="utf-8") as summary_file:
        summary_writer = csv.DictWriter(summary_file, fieldnames=summary_columns)
        summary_writer.writeheader()
        summary_writer.writerows(summary_rows)

    # ---- the figures ----
    environment_name = args.env_id.replace("MiniGrid-", "").replace("-v0", "")      # e.g. DoorKey-20x20
    plot_curves_per_agent(her_runs, plain_runs, "goal_reached", "Goal rate (the real goal)",
                          f"{environment_name}: goal rate with and without hindsight experience replay (moving average over {ROLLING_EPISODES} episodes)",
                          plots_dir / "her_goal_rate.png")
    plot_curves_per_agent(her_runs, plain_runs, "episodic_return", "Episodic return (original reward)",
                          f"{environment_name}: episodic return with and without hindsight experience replay (moving average over {ROLLING_EPISODES} episodes)",
                          plots_dir / "her_episodic_return.png")
    plot_hindsight_goals(her_runs, f"{environment_name}: the hindsight goals in the replay batches of the --her runs", plots_dir / "her_hindsight_goals.png")
    plot_learned_penalty(her_runs, plain_runs, plots_dir / "her_learned_penalty.png")
    print(f"\nPlots and her_summary.csv written to {plots_dir}")


if __name__ == "__main__":
    main()
