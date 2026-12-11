"""Plots of the learned-penalty runs of one game, Atari (dqn_atari_learned_penalty.py, --env-id ALE/<game>-v5) or
MinAtar (dqn_minatar_learned_penalty.py, --env-id minatar_<game>): the episodic return and episode length of every agent
over training as the mean over seeds, the return of every seed on its own, and for the learned-penalty agents the network's outputs, the shares of actions
penalised and of greedy choices affected, and its loss."""

import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

# agent (the exp_name of a run) -> colour and legend label
AGENT_COLORS = {"ddqn_baseline": "#1f77b4", "ddqn_learned_penalty": "#2ca02c", "ddqn_learned_penalty_raw": "#2ca02c", "ddqn_learned_penalty_vqvae": "#ff7f0e"}
AGENT_LABELS = {"ddqn_baseline": "Baseline DDQN", "ddqn_learned_penalty": "LP-DDQN (learned penalty)",
                "ddqn_learned_penalty_raw": "LP-DDQN (raw frames)", "ddqn_learned_penalty_vqvae": "LP-DDQN (VQ-VAE codes)"}
RETURN_WINDOW = 20      # episodes averaged in the return and length curves
GRID_POINTS = 200       # points of the common step grid on which the seeds are averaged
# metrics.csv column -> curve label; the penalty outputs (0 to 1) and the shares (0 to 1) are drawn in separate figures
PENALTY_OUTPUT_COLUMNS = {
    "penalty_no_change": "transitions that change nothing",
    "penalty_taken": "transitions the agent made",
    "penalty_greedy": "transitions the agent chose greedily (MinAtar)",
    "penalty_noop_like": "actions with NOOP's outcome",
    "penalty_distinct": "actions with another outcome",
}
PENALTY_SHARE_COLUMNS = {
    "noop_like_share": "share of actions with NOOP's outcome",
    "penalty_flag_share": "share of actions held back, penalty 1 (Atari)",
    "penalty_changed_action_share": "share of greedy choices changed by the penalty (Atari)",
}


def load_runs(results_dir, env_id):
    """{agent: [run, ...]} of one game, the latest run per (agent, seed); a run holds the columns of episodes.csv and metrics.csv as arrays."""
    runs_by_agent_and_seed = {}
    for run_dir in sorted(Path(results_dir).glob(f"{env_id.replace('/', '_')}__*")):    # ALE/DemonAttack-v5 is stored as ALE_DemonAttack-v5
        if not (run_dir / "config.json").exists() or not (run_dir / "episodes.csv").exists():
            continue
        with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        run = {"seed": int(config["seed"]), "total_timesteps": int(config["total_timesteps"])}
        # both files have a global_step column: the steps of episodes.csv are stored as "episode_steps"
        for csv_name, steps_key in [("episodes.csv", "episode_steps"), ("metrics.csv", "global_step")]:
            if not (run_dir / csv_name).exists():
                continue
            with open(run_dir / csv_name, "r", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))
            for column in rows[0].keys() if rows else []:
                # an empty cell (nothing of that kind seen yet) becomes NaN
                run[steps_key if column == "global_step" else column] = np.array(
                    [float(row[column]) if row[column] not in ("", None) else np.nan for row in rows])
        runs_by_agent_and_seed.setdefault(config["exp_name"], {})[run["seed"]] = run    # a later run of the same seed replaces the earlier one
    return {agent: list(runs_by_seed.values()) for agent, runs_by_seed in runs_by_agent_and_seed.items()}


def mean_over_seeds(runs, steps_key, values_key, smooth_window=1):
    """The curve values(steps) of every run, smoothed by a moving average, interpolated on a common grid: grid, mean, std."""
    grid = np.linspace(0, max(run["total_timesteps"] for run in runs), GRID_POINTS)
    curves = []
    for run in runs:
        if values_key not in run or steps_key not in run:      # e.g. a run without a finished episode has no episode columns
            continue
        steps, values = run[steps_key], run[values_key]
        if smooth_window > 1 and len(values) >= smooth_window:
            values = np.convolve(values, np.ones(smooth_window) / smooth_window, mode="valid")
            steps = steps[smooth_window - 1:]
        valid = ~np.isnan(values)
        if valid.sum() < 2:
            continue
        curves.append(np.interp(grid, steps[valid], values[valid], left=np.nan, right=np.nan))
    if not curves:
        return grid, None, None
    curves = np.array(curves)                                       # (seeds, GRID_POINTS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # grid points before the first value are all NaN
        return grid, np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)


def plot_episode_curves(runs_by_agent, column, title, ylabel, path):
    """One curve per agent (mean over seeds, band = one standard deviation) of a column of episodes.csv."""
    figure, axis = plt.subplots(figsize=(9, 5))
    for agent, runs in sorted(runs_by_agent.items()):
        grid, mean, std = mean_over_seeds(runs, "episode_steps", column, smooth_window=RETURN_WINDOW)
        if mean is None:
            continue
        color = AGENT_COLORS.get(agent, "#7f7f7f")
        axis.plot(grid, mean, color=color, label=f"{AGENT_LABELS.get(agent, agent)} ({len(runs)} seeds)")
        axis.fill_between(grid, mean - std, mean + std, color=color, alpha=0.15)
    axis.set_title(title)
    axis.set_xlabel("Training step")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)
    if axis.get_legend_handles_labels()[0]:
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_episode_curves_per_seed(runs_by_agent, column, title, ylabel, path):
    """One panel per seed, one curve per agent in it, of a column of episodes.csv: the curves the mean figure averages."""
    seeds = sorted({run["seed"] for runs in runs_by_agent.values() for run in runs})
    num_columns = min(len(seeds), 5)                        # at most 5 panels in a row: 10 seeds give 2 rows
    num_rows = int(np.ceil(len(seeds) / num_columns))
    # the same axes in every panel, so that the seeds can be compared by eye
    figure, axes = plt.subplots(num_rows, num_columns, figsize=(4.5 * num_columns, 3.5 * num_rows), sharex=True, sharey=True, squeeze=False)
    for axis in axes.flat[len(seeds):]:
        axis.axis("off")                                    # panels left over when the seeds do not fill the last row
    for axis, seed in zip(axes.flat, seeds):
        for agent, runs in sorted(runs_by_agent.items()):
            for run in runs:
                if run["seed"] != seed:
                    continue
                # the "mean" over this one run is its own smoothed curve on the common step grid
                grid, curve, _ = mean_over_seeds([run], "episode_steps", column, smooth_window=RETURN_WINDOW)
                if curve is not None:
                    axis.plot(grid, curve, color=AGENT_COLORS.get(agent, "#7f7f7f"), linewidth=1, label=AGENT_LABELS.get(agent, agent))
        axis.set_title(f"seed {seed}")
        axis.set_xlabel("Training step")
        axis.tick_params(labelbottom=True)                  # shared x axes hide the step numbers of all rows but the last
        axis.grid(alpha=0.3)
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel)
    if axes[0, 0].get_legend_handles_labels()[0]:
        axes[0, 0].legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_penalty_curves(runs_by_agent, columns, title, ylabel, path, half_line=False):
    """One panel per learned-penalty agent, one curve per column of metrics.csv (mean over seeds)."""
    learned_agents = [agent for agent in sorted(runs_by_agent) if "learned_penalty" in agent]
    if not learned_agents:
        return
    figure, axes = plt.subplots(1, len(learned_agents), figsize=(8 * len(learned_agents), 5), squeeze=False)
    for axis, agent in zip(axes[0], learned_agents):
        for column, label in columns.items():
            grid, mean, std = mean_over_seeds(runs_by_agent[agent], "global_step", column)
            if mean is None:
                continue
            axis.plot(grid, mean, label=label)
            axis.fill_between(grid, mean - std, mean + std, alpha=0.15)
        if half_line:
            axis.axhline(0.5, color="black", linestyle=":", linewidth=1, label="0.5: the penalty is 1 above this line")
        axis.set_title(f"{title}: {AGENT_LABELS.get(agent, agent)}")
        axis.set_xlabel("Training step")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--env-id", default="ALE/DemonAttack-v5")      # ALE/<game>-v5 (Atari) or minatar_<game> (MinAtar)
    parser.add_argument("--plots-dir", default="plots/game_learned_penalty")
    args = parser.parse_args()

    runs_by_agent = load_runs(args.results_dir, args.env_id)
    if not runs_by_agent:
        print(f"No runs of {args.env_id} in {args.results_dir}")
        return
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    game = args.env_id.replace("ALE/", "").replace("minatar_", "MinAtar ")
    print(f"{game}: " + ", ".join(f"{agent} ({len(runs)} seeds)" for agent, runs in sorted(runs_by_agent.items())))

    plot_episode_curves(runs_by_agent, "episodic_return", f"{game}: episodic return (moving average over {RETURN_WINDOW} episodes)",
                        "Episodic return", plots_dir / "episodic_return.png")
    plot_episode_curves_per_seed(runs_by_agent, "episodic_return", f"{game}: episodic return of every seed (moving average over {RETURN_WINDOW} episodes)",
                                 "Episodic return", plots_dir / "episodic_return_per_seed.png")
    plot_episode_curves(runs_by_agent, "episodic_length", f"{game}: episode length (moving average over {RETURN_WINDOW} episodes)",
                        "Steps per episode", plots_dir / "episode_length.png")
    # Atari: the output is rounded at 0.5 to a penalty of 0 or 1, hence the line; MinAtar: the columns hold the penalty size after the rescaling inside each state
    plot_penalty_curves(runs_by_agent, PENALTY_OUTPUT_COLUMNS, "Penalty network output", "Output (0 to 1)",
                        plots_dir / "learned_penalty_values.png", half_line=args.env_id.startswith("ALE/"))
    plot_penalty_curves(runs_by_agent, PENALTY_SHARE_COLUMNS, "Penalty shares at greedy choices", "Share",
                        plots_dir / "learned_penalty_shares.png")
    plot_penalty_curves(runs_by_agent, {"penalty_loss": "loss of the penalty network"}, "Penalty network loss", "Loss",
                        plots_dir / "learned_penalty_loss.png")
    print(f"Plots written to {plots_dir}")


if __name__ == "__main__":
    main()
