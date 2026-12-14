"""Figures of the curriculum-learning workflow (run_curriculum_learning.yml): every agent trained on one grid with the
goal at 25 %, 50 %, 75 % and 100 % of the way from its start, one stage after the other ("curriculum"), against
trained from scratch with the goal in its own cell and the same number of steps."""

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
# --goal-distance-fraction of the four stages, in order (set by the workflow); 1.0 = the goal in its own cell, the target
STAGE_GOAL_FRACTIONS = [0.25, 0.5, 0.75, 1.0]
ROLLING_EPISODES = 20                   # episodes averaged at every point of a curve
SCRATCH_COLOR = "#7f7f7f"               # grey: the run from scratch


def mean_or_nan(values):
    """Mean of the values that are not NaN; NaN if there is none."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) > 0 else np.nan


def draw_stages(axis, stage_starts, total_steps):
    """A vertical line where every stage starts, its goal distance written above its part of the axis."""
    stage_ends = stage_starts[1:] + [total_steps]
    for goal_fraction, stage_start, stage_end in zip(STAGE_GOAL_FRACTIONS, stage_starts, stage_ends):
        axis.axvline(stage_start, color="black", linestyle=":", linewidth=0.8)
        # x in steps, y in shares of the axis height (1.0 = its top edge)
        axis.text((stage_start + stage_end) / 2, 1.01, f"goal at {goal_fraction:.0%}", transform=axis.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=8)
    axis.set_xlim(0, total_steps)


def draw_curriculum_curve(axis, runs_of_stages, stage_starts, steps_key, column, smooth_window, color, line_style, label):
    """One column over the whole curriculum: the mean curve of every stage (band: one standard deviation over the
    seeds), drawn from the step at which its stage starts.  runs_of_stages: one list of runs per stage."""
    for runs, stage_start in zip(runs_of_stages, stage_starts):
        if not runs:
            continue
        grid, mean, std = mean_over_seeds(runs, steps_key, column, smooth_window=smooth_window)
        if mean is None:        # no run has enough rows for one point of the curve
            continue
        # grid counts the steps inside the stage; stage_start moves it to the steps of the whole curriculum
        axis.plot(stage_start + grid, mean, color=color, linestyle=line_style, label=label)
        axis.fill_between(stage_start + grid, mean - std, mean + std, color=color, alpha=0.10)
        label = None            # one legend entry for the four pieces of the curve


def plot_curves_per_agent(curriculum_runs, scratch_runs, stage_starts, total_steps, column, ylabel, title, path):
    """One panel per agent: a column of episodes.csv over all training steps, curriculum (colour; in every stage for
    the goal of that stage) and from scratch with the goal in its own cell (grey, dashed)."""
    figure, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for axis, agent in zip(axes, AGENT_LABELS):
        draw_curriculum_curve(axis, curriculum_runs[agent], stage_starts, "episode_steps", column, ROLLING_EPISODES,
                              AGENT_COLORS[agent], "-", "curriculum (goal of the stage)")
        # the from-scratch run is one stage that starts at step 0
        draw_curriculum_curve(axis, [scratch_runs[agent]], [0], "episode_steps", column, ROLLING_EPISODES,
                              SCRATCH_COLOR, "--", "from scratch (goal at 100%)")
        draw_stages(axis, stage_starts, total_steps)
        axis.set_title(f"{AGENT_LABELS[agent]}\n", fontsize=10)     # the empty second line leaves room for the stage names
        axis.set_xlabel("Training step (all stages together)")
        axis.set_ylabel(ylabel)
        axis.tick_params(labelleft=True)        # the shared y axis hides the numbers of the other panels
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_target_goal(curriculum_runs, scratch_runs, stage_starts, total_steps, title, path):
    """One panel, only runs with the goal in its own cell: the goal rate of the last stage of every agent (solid,
    drawn where that stage lies in the curriculum) and of its run from scratch (dashed)."""
    figure, axis = plt.subplots(figsize=(11, 5.5))
    for agent in AGENT_LABELS:
        draw_curriculum_curve(axis, [curriculum_runs[agent][-1]], [stage_starts[-1]], "episode_steps", "goal_reached",
                              ROLLING_EPISODES, AGENT_COLORS[agent], "-", f"{AGENT_LABELS[agent]}: last stage of the curriculum")
        draw_curriculum_curve(axis, [scratch_runs[agent]], [0], "episode_steps", "goal_reached",
                              ROLLING_EPISODES, AGENT_COLORS[agent], "--", f"{AGENT_LABELS[agent]}: from scratch")
    draw_stages(axis, stage_starts, total_steps)
    axis.set_title(f"{title}\n", fontsize=10)
    axis.set_xlabel("Training step (all stages together)")
    axis.set_ylabel("Goal rate, goal in its own cell")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_learned_penalty(curriculum_runs, scratch_runs, stage_starts, total_steps, path):
    """The penalty size the learned-penalty agent's network gives the transitions that change nothing and the ones
    that move, over all training steps: curriculum (green) and from scratch (grey)."""
    # metrics.csv column -> (line style, meaning)
    penalty_columns = {"penalty_stuck": ("-", "transitions that change nothing"), "penalty_move": ("--", "transitions that change the state")}
    agent = "ddqn_learned_penalty"
    figure, axis = plt.subplots(figsize=(11, 5.5))
    for column, (line_style, meaning) in penalty_columns.items():
        draw_curriculum_curve(axis, curriculum_runs[agent], stage_starts, "global_step", column, 1,
                              AGENT_COLORS[agent], line_style, f"curriculum: {meaning}")
        draw_curriculum_curve(axis, [scratch_runs[agent]], [0], "global_step", column, 1,
                              SCRATCH_COLOR, line_style, f"from scratch: {meaning}")
    draw_stages(axis, stage_starts, total_steps)
    axis.set_title("Learned penalty over the curriculum: does the network carried from stage to stage still separate the two kinds of transition?\n", fontsize=10)
    axis.set_xlabel("Training step (all stages together)")
    axis.set_ylabel("Penalty size (0 = none, 1 = full)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--env-id", default="MiniGrid-DoorKey-20x20-v0")     # the one environment of all stages and of the run from scratch
    parser.add_argument("--stage-timesteps", default="500000,500000,500000,500000")     # steps of the four stages, as given to the workflow
    parser.add_argument("--plots-dir", default="plots/curriculum_learning")
    args = parser.parse_args()

    stage_timesteps = [int(steps) for steps in args.stage_timesteps.split(",")]
    total_steps = sum(stage_timesteps)                      # also the length of the run from scratch
    # the step of the whole curriculum at which every stage starts: 0, steps of stage 1, steps of stages 1 + 2, ...
    stage_starts = [sum(stage_timesteps[:stage]) for stage in range(len(stage_timesteps))]

    # ---- the runs: curriculum_runs[agent] = one list of runs per stage; scratch_runs[agent] = the runs from scratch ----
    runs_of_environment = load_runs(args.results_dir, args.env_id)      # {experiment name: [run, ...]}
    curriculum_runs = {}
    scratch_runs = {}
    for agent in AGENT_LABELS:
        # the runs of stage k have the experiment name <agent>_curriculum_stage<k>, the runs from scratch <agent> (set by the workflow)
        curriculum_runs[agent] = []
        for stage_number in range(1, len(STAGE_GOAL_FRACTIONS) + 1):
            curriculum_runs[agent].append(runs_of_environment.get(f"{agent}_curriculum_stage{stage_number}", []))
        scratch_runs[agent] = runs_of_environment.get(agent, [])
    if not any(scratch_runs.values()) and not any(runs for agent in AGENT_LABELS for runs in curriculum_runs[agent]):
        print(f"No {args.env_id} curriculum runs in {args.results_dir}")
        return
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ---- the numbers: one row per run in curriculum_summary.csv, and their mean over the seeds in the workflow log ----
    summary_columns = ["agent", "seed", "start", "goal_distance", "total_timesteps", "last_logged_step", "episodes", "goal_rate", "final_goal_rate"]
    summary_rows = []
    for agent in AGENT_LABELS:
        print(f"\n{AGENT_LABELS[agent]}   (mean over the seeds)")
        # (how the runs started, their goal distance, the runs): the four stages of the curriculum, then the run from scratch
        parts = [("curriculum", goal_fraction, runs) for goal_fraction, runs in zip(STAGE_GOAL_FRACTIONS, curriculum_runs[agent])]
        parts.append(("scratch", 1.0, scratch_runs[agent]))
        for start, goal_fraction, runs in parts:
            part_rows = []
            for run in runs:
                if "goal_reached" not in run:       # a run without one finished episode
                    continue
                episode_steps = run["episode_steps"]        # the step at which each episode ended
                goal_reached = run["goal_reached"]          # 1 / 0 per episode
                part_rows.append({
                    "agent": agent, "seed": run["seed"], "start": start, "goal_distance": f"{goal_fraction:.0%}",
                    "total_timesteps": run["total_timesteps"],
                    "last_logged_step": int(episode_steps[-1]),     # far below total_timesteps: the run was stopped by the time limit
                    "episodes": len(goal_reached),
                    "goal_rate": mean_or_nan(goal_reached),         # of all episodes of the run
                    # of the episodes that ended in the last quarter of the run (empty for a run that was stopped before it)
                    "final_goal_rate": mean_or_nan(goal_reached[episode_steps >= 0.75 * run["total_timesteps"]]),
                })
            if part_rows:
                print(f"  {start:10s} goal at {goal_fraction:4.0%} ({len(part_rows)} runs of {part_rows[0]['total_timesteps']} steps): "
                      f"goal_rate {mean_or_nan([row['goal_rate'] for row in part_rows]):.3f}, "
                      f"final_goal_rate {mean_or_nan([row['final_goal_rate'] for row in part_rows]):.3f}")
            summary_rows.extend(part_rows)
    with open(plots_dir / "curriculum_summary.csv", "w", newline="", encoding="utf-8") as summary_file:
        summary_writer = csv.DictWriter(summary_file, fieldnames=summary_columns)
        summary_writer.writeheader()
        summary_writer.writerows(summary_rows)

    # ---- the figures ----
    environment_name = args.env_id.replace("MiniGrid-", "").replace("-v0", "")      # e.g. DoorKey-20x20
    plot_curves_per_agent(curriculum_runs, scratch_runs, stage_starts, total_steps, "goal_reached", "Goal rate",
                          f"{environment_name}: goal rate over the curriculum against training from scratch (moving average over {ROLLING_EPISODES} episodes)",
                          plots_dir / "curriculum_goal_rate.png")
    plot_curves_per_agent(curriculum_runs, scratch_runs, stage_starts, total_steps, "episodic_return", "Episodic return (original reward)",
                          f"{environment_name}: episodic return over the curriculum against training from scratch (moving average over {ROLLING_EPISODES} episodes)",
                          plots_dir / "curriculum_episodic_return.png")
    plot_target_goal(curriculum_runs, scratch_runs, stage_starts, total_steps,
                     f"{environment_name}, goal in its own cell: the last stage of the curriculum against the run from scratch, all agents",
                     plots_dir / "curriculum_target_goal.png")
    plot_learned_penalty(curriculum_runs, scratch_runs, stage_starts, total_steps, plots_dir / "curriculum_learned_penalty.png")
    print(f"\nPlots and curriculum_summary.csv written to {plots_dir}")


if __name__ == "__main__":
    main()
