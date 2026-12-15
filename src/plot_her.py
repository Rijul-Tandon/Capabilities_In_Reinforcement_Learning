"""Figures of the two hindsight-experience-replay workflows, from whatever runs of one environment it finds:
run_her_experiments.yml (the agents with and without hindsight goals) and run_her_share_search.yml (the baseline
with several values of the hindsight share)."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# load_runs: the runs of one environment, {experiment name: [run, ...]}, a run = the columns of episodes.csv and
# metrics.csv as arrays.  mean_over_seeds: the smoothed curve of several runs on a common step grid (grid, mean, std).
from plot_game_learned_penalty import load_runs, mean_over_seeds

# experiment name of a run -> (legend label, colour, line style).  One colour per agent; the version with hindsight
# goals is the solid line, the one without the dashed line.
AGENT_STYLES = {
    "ddqn_baseline": ("Baseline DDQN", "#1f77b4", "--"),
    "ddqn_baseline_her": ("Baseline DDQN + HER", "#1f77b4", "-"),
    "ddqn_reward_shaping": ("RS-DDQN (manual penalty)", "#ff7f0e", "--"),
    "ddqn_learned_penalty": ("LP-DDQN (learned penalty)", "#2ca02c", "--"),
    "ddqn_learned_penalty_her": ("LP-DDQN, critic with HER", "#2ca02c", "-"),
}
# the runs of the search workflow are named ddqn_baseline_her_share_<value>
SHARE_PREFIX = "ddqn_baseline_her_share_"
ROLLING_EPISODES = 20                   # episodes averaged at every point of a curve


def mean_or_nan(values):
    """Mean of the values that are not NaN; NaN if there is none."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) > 0 else np.nan


def draw_curve(axis, runs, steps_key, column, smooth_window, style):
    """The mean curve of one column over the seeds (band: one standard deviation); nothing if no run has the column."""
    label, color, line_style = style
    grid, mean, std = mean_over_seeds(runs, steps_key, column, smooth_window=smooth_window)
    if mean is None:            # no run has enough rows for one point of the curve
        return
    axis.plot(grid, mean, color=color, linestyle=line_style, label=f"{label} ({len(runs)} seeds)")
    axis.fill_between(grid, mean - std, mean + std, color=color, alpha=0.10)


def finish_axis(axis, ylabel):
    """Axis labels, grid and legend of one panel over training steps."""
    axis.set_xlabel("Training step")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)
    if axis.get_legend_handles_labels()[0]:     # no legend for a panel without a curve
        axis.legend(fontsize=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--env-id", default="MiniGrid-DoorKey-20x20-v0")     # the one environment of all runs
    parser.add_argument("--plots-dir", default="plots/her")
    args = parser.parse_args()

    # ---- the runs, and the style of every agent that has some: styles[experiment name] = (label, colour, line style) ----
    runs = load_runs(args.results_dir, args.env_id)      # {experiment name: [run, ...]}
    styles = {}
    for agent in AGENT_STYLES:
        if agent in runs:
            styles[agent] = AGENT_STYLES[agent]
    # the search runs, ordered by their share, from dark to light
    share_of_agent = {}             # experiment name -> its share as a number
    for agent in runs:
        if agent.startswith(SHARE_PREFIX):
            share_of_agent[agent] = float(agent[len(SHARE_PREFIX):])
    share_agents = sorted(share_of_agent, key=share_of_agent.get)
    for rank, agent in enumerate(share_agents):
        color = plt.cm.plasma(0.85 * rank / max(1, len(share_agents) - 1))      # 0.85: stops before the pale yellow end
        styles[agent] = (f"Baseline DDQN + HER, share {share_of_agent[agent]}", color, "-")
    if not styles:
        print(f"No {args.env_id} runs in {args.results_dir}")
        return
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    environment_name = args.env_id.replace("MiniGrid-", "").replace("-v0", "")      # e.g. DoorKey-20x20

    # ---- the numbers: one row per run in her_summary.csv, and their mean over the seeds in the workflow log ----
    summary_columns = ["agent", "seed", "total_timesteps", "last_logged_step", "episodes", "first_goal_step", "goal_rate", "final_goal_rate"]
    summary_rows = []
    for agent in styles:
        agent_rows = []
        for run in runs[agent]:
            if "goal_reached" not in run:       # a run without one finished episode
                continue
            episode_steps = run["episode_steps"]        # the step at which each episode ended
            goal_reached = run["goal_reached"]          # 1 / 0 per episode
            steps_of_goals = episode_steps[goal_reached > 0]
            agent_rows.append({
                "agent": agent, "seed": run["seed"],
                "total_timesteps": run["total_timesteps"],
                "last_logged_step": int(episode_steps[-1]),     # far below total_timesteps: the run was stopped by the time limit
                "episodes": len(goal_reached),
                "first_goal_step": int(steps_of_goals[0]) if len(steps_of_goals) > 0 else "",    # empty: the goal was never reached
                "goal_rate": mean_or_nan(goal_reached),         # of all episodes of the run
                # of the episodes that ended in the last quarter of the run (empty for a run that was stopped before it)
                "final_goal_rate": mean_or_nan(goal_reached[episode_steps >= 0.75 * run["total_timesteps"]]),
            })
        if agent_rows:
            print(f"{styles[agent][0]:32s} ({len(agent_rows)} runs of {agent_rows[0]['total_timesteps']} steps): "
                  f"goal_rate {mean_or_nan([row['goal_rate'] for row in agent_rows]):.3f}, "
                  f"final_goal_rate {mean_or_nan([row['final_goal_rate'] for row in agent_rows]):.3f}")
        summary_rows.extend(agent_rows)
    with open(plots_dir / "her_summary.csv", "w", newline="", encoding="utf-8") as summary_file:
        summary_writer = csv.DictWriter(summary_file, fieldnames=summary_columns)
        summary_writer.writeheader()
        summary_writer.writerows(summary_rows)

    # ---- goal rate and return over training, every agent in one panel (always measured on the real goal) ----
    # episodes.csv column -> (y axis label, file name)
    episode_figures = {"goal_reached": ("Goal rate (the real goal)", "her_goal_rate.png"),
                       "episodic_return": ("Episodic return (original reward)", "her_episodic_return.png")}
    for column, (ylabel, file_name) in episode_figures.items():
        figure, axis = plt.subplots(figsize=(11, 5.5))
        for agent in styles:
            draw_curve(axis, runs[agent], "episode_steps", column, ROLLING_EPISODES, styles[agent])
        axis.set_title(f"{environment_name}: {ylabel.lower()} with and without hindsight goals (moving average over {ROLLING_EPISODES} episodes)", fontsize=10)
        finish_axis(axis, ylabel)
        figure.tight_layout()
        figure.savefig(plots_dir / file_name, dpi=150)
        plt.close(figure)

    # ---- what the relabelling did in the runs with hindsight goals (the other runs have these columns empty) ----
    # metrics.csv column -> y axis label
    hindsight_panels = {"hindsight_share": "Share of the batch with a hindsight goal",
                        "hindsight_reached": "Share of the batch that reached its hindsight goal"}
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, (column, ylabel) in zip(axes, hindsight_panels.items()):
        for agent in styles:
            draw_curve(axis, runs[agent], "global_step", column, 1, styles[agent])
        finish_axis(axis, ylabel)
    figure.suptitle(f"{environment_name}: the hindsight goals in the replay batches (learned penalty: the critic's batches)")
    figure.tight_layout()
    figure.savefig(plots_dir / "her_hindsight_goals.png", dpi=150)
    plt.close(figure)

    # ---- learned penalty with and without hindsight goals for its critic ----
    learned_penalty_agents = [agent for agent in ["ddqn_learned_penalty", "ddqn_learned_penalty_her"] if agent in styles]
    if learned_penalty_agents:
        figure, (critic_axis, penalty_axis) = plt.subplots(1, 2, figsize=(15, 5.5))
        # left: does the critic reach the real goal more often with hindsight goals? (its own last 100 episodes)
        for agent in learned_penalty_agents:
            draw_curve(critic_axis, runs[agent], "global_step", "critic_goal_rate", 1, styles[agent])
        critic_axis.set_title("The critic's own goal rate", fontsize=10)
        finish_axis(critic_axis, "Goal rate of the critic (the real goal)")
        # right: the penalty size the network gives the two kinds of transition.  metrics.csv column -> (line style, meaning)
        penalty_columns = {"penalty_stuck": ("-", "transitions that change nothing"), "penalty_move": (":", "transitions that change the state")}
        penalty_colors = {"ddqn_learned_penalty": "#7f7f7f", "ddqn_learned_penalty_her": "#2ca02c"}     # grey: critic without hindsight goals
        for agent in learned_penalty_agents:
            for column, (line_style, meaning) in penalty_columns.items():
                draw_curve(penalty_axis, runs[agent], "global_step", column, 1, (f"{styles[agent][0]}: {meaning}", penalty_colors[agent], line_style))
        penalty_axis.set_title("Does the penalty network still separate the two kinds of transition?", fontsize=10)
        finish_axis(penalty_axis, "Penalty size (0 = none, 1 = full)")
        figure.tight_layout()
        figure.savefig(plots_dir / "her_learned_penalty.png", dpi=150)
        plt.close(figure)
    print(f"\nPlots and her_summary.csv written to {plots_dir}")


if __name__ == "__main__":
    main()
