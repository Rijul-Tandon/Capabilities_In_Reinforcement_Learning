"""What the penalty network learned, over training: its output for a transition that changes nothing and for the
moving transitions (the penalty is 1 above 0.5), how often the penalty changed the agent's action, and its loss; plus
the stuck rate and the episode length of all agents.  Everything is read from metrics.csv and episodes.csv."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # draw straight to files; no window is opened
import matplotlib.pyplot as plt
import numpy as np

# experiment name, legend label, colour (the same colours as plot_comparison.py)
AGENTS = [
    ("ddqn_baseline", "Baseline DDQN", "#1f77b4"),
    ("ddqn_reward_shaping", "RS-DDQN (manual penalty)", "#ff7f0e"),
    ("ddqn_learned_penalty", "LP-DDQN (learned penalty)", "#2ca02c"),
    # policy-gradient agents (pg_common.py)
    ("pg_baseline", "Baseline PG", "#1f77b4"),
    ("pg_reward_shaping", "RS-PG (manual penalty)", "#ff7f0e"),
]


# ============================================================================
# RUNS
# ============================================================================

def read_csv(path):
    """The rows of a CSV file as dicts; no rows if the file does not exist."""
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def load_runs(results_dir, env_id, exp_name):
    """{seed: run} for every run of one agent on one environment; a run is a dict of run_dir, config, episodes, metrics."""
    runs = {}
    for run_dir in sorted(Path(results_dir).glob(f"{env_id}__{exp_name}__*")):
        if not (run_dir / "config.json").exists():
            continue
        with open(run_dir / "config.json", encoding="utf-8") as config_file:
            config = json.load(config_file)
        # safety check: the folder name and the config must name the same experiment
        if config.get("exp_name") != exp_name:
            continue
        seed = int(config.get("seed", len(runs) + 1))       # a config without a seed is numbered in reading order
        # run folders are read in sorted order, so a later run of the same seed replaces the earlier one
        runs[seed] = {
            "run_dir": run_dir,
            "config": config,
            "episodes": read_csv(run_dir / "episodes.csv"),
            "metrics": read_csv(run_dir / "metrics.csv"),
        }
    return runs


# ============================================================================
# TRAINING CURVES
# ============================================================================

def style_axes(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_curve_over_seeds(ax, runs, log_name, column, bin_edges, colour, label):
    """Draws one logged column against the training step: the mean over seeds with a min..max band."""
    bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2
    seed_curves = []        # one curve per seed, all on the same step bins so that they can be averaged
    for run in runs.values():
        # the logged (step, value) pairs, skipping blank or non-numeric entries
        steps, values = [], []
        for row in run[log_name]:       # log_name is "episodes" or "metrics"
            try:
                step, value = float(row["global_step"]), float(row[column])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(step) and np.isfinite(value):
                steps.append(step)
                values.append(value)
        if not steps:
            continue
        steps, values = np.asarray(steps), np.asarray(values)

        # one value per bin: the mean of the bin where it has data ...
        curve = np.full(len(bin_centres), np.nan)
        for bin_number in range(len(bin_centres)):
            in_bin = (steps >= bin_edges[bin_number]) & (steps < bin_edges[bin_number + 1])
            if in_bin.any():
                curve[bin_number] = values[in_bin].mean()
        # ... and linear interpolation between the logged points elsewhere, so sparse logs still give a continuous curve
        order = np.argsort(steps)
        sorted_steps, sorted_values = steps[order], values[order]
        if len(sorted_steps) >= 2:
            within_log = (bin_centres >= sorted_steps[0]) & (bin_centres <= sorted_steps[-1])
            empty_bins = np.isnan(curve) & within_log
            curve[empty_bins] = np.interp(bin_centres[empty_bins], sorted_steps, sorted_values)
        seed_curves.append(curve)

    if not seed_curves:
        return False        # no seed has data for this column, so nothing was drawn
    seed_curves = np.vstack(seed_curves)        # (num_seeds, num_bins); NaN where a seed has no data
    ax.plot(bin_centres, np.nanmean(seed_curves, axis=0), color=colour, lw=1.8, label=f"{label} (n={len(seed_curves)})")
    if len(seed_curves) > 1:
        ax.fill_between(bin_centres, np.nanmin(seed_curves, axis=0), np.nanmax(seed_curves, axis=0), color=colour, alpha=0.15, lw=0)
    return True


def draw_first_goal_lines(ax, learned_runs):
    """One dashed line per seed at its first goal: the penalty network is trained only from there on."""
    label = "first goal: the penalty network takes its first turn (one line per seed)"
    for run in learned_runs.values():
        goal_steps = [float(row["global_step"]) for row in run["episodes"] if row.get("goal_reached") == "1"]
        if goal_steps:
            ax.axvline(min(goal_steps), color="grey", linestyle="--", linewidth=0.8, label=label)
            label = None            # only the first line gets a legend entry


def plot_training_curves(env_id, runs_by_agent, learned_runs, learned_label, plots_dir, num_bins):
    """learned_runs: the runs of the learned-penalty agent whose penalties are plotted; learned_label: its legend label."""
    last_step = 0
    for runs in runs_by_agent.values():
        for run in runs.values():
            for rows in (run["episodes"], run["metrics"]):
                if rows:
                    last_step = max(last_step, max(float(row["global_step"]) for row in rows if row.get("global_step")))
    if last_step == 0:
        print(f"[plot_learned_penalty] no episode or metric logs found for {env_id}")
        return
    bin_edges = np.linspace(0, last_step + 1, num_bins + 1)     # + 1 so that the last logged step falls inside the last bin

    if learned_runs:
        # The penalty network's output (0 to 1), which is rounded to the penalty: 1 above 0.5, else 0.  Every
        # transition that changes nothing has the same input (s - s' = 0) and so the same output; the moving
        # transitions are averaged over the agent's recent steps.
        fig, ax = plt.subplots(figsize=(7, 4))
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_stuck", bin_edges, "#d62728", "transition that changes nothing (s - s' = 0)")
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_move", bin_edges, "#2ca02c", "moving transitions (mean over recent steps)")
        ax.axhline(0.5, color="black", linestyle=":", linewidth=1.0, label="0.5: the penalty is 1 above this line, 0 below")
        draw_first_goal_lines(ax, learned_runs)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="best", fontsize=9)
        style_axes(ax, "Training step", "output of the penalty network", f"{learned_label}: the learned penalty\n{env_id}")
        fig.tight_layout()
        fig.savefig(plots_dir / "learned_penalty_values.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # How often the penalty mattered: the share of the greedy choices in which argmax [Q - penalty] differed from argmax Q
        fig, ax = plt.subplots(figsize=(7, 4))
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_changed_action_share", bin_edges, "#9467bd", "greedy choices changed by the penalty")
        draw_first_goal_lines(ax, learned_runs)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="best", fontsize=9)
        style_axes(ax, "Training step", "share of the recent greedy choices", f"{learned_label}: how often the penalty changed the action\n{env_id}")
        fig.tight_layout()
        fig.savefig(plots_dir / "learned_penalty_changed_action_share.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # The policy-gradient loss of the penalty network
        fig, ax = plt.subplots(figsize=(7, 4))
        if plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_loss", bin_edges, "#2ca02c", "policy-gradient loss of the penalty network"):
            draw_first_goal_lines(ax, learned_runs)
            ax.legend(loc="best", fontsize=9)
            style_axes(ax, "Training step", "loss of the latest step", f"{learned_label}: penalty-network loss\n{env_id}")
            fig.tight_layout()
            fig.savefig(plots_dir / "learned_penalty_loss.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # All agents side by side: stuck rate and episode length
    for log_name, column, ylabel, title, file_name in (
            ("metrics", "stuck_rate", "Stuck rate (fraction of steps)", "Stuck rate over training", "stuck_rate_by_agent.png"),
            ("episodes", "episodic_length", "Episode length (steps)", "Episode length over training", "episode_length_by_agent.png")):
        fig, ax = plt.subplots(figsize=(7, 4))
        any_curve_drawn = False
        for exp_name, label, colour in AGENTS:
            if plot_curve_over_seeds(ax, runs_by_agent[exp_name], log_name, column, bin_edges, colour, label):
                any_curve_drawn = True
        if any_curve_drawn:
            ax.legend(loc="best", fontsize=9)
            style_axes(ax, "Training step", ylabel, f"{title}\n{env_id}")
            fig.tight_layout()
            fig.savefig(plots_dir / file_name, dpi=150, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--plots-dir", type=str, default="plots/learned_penalty")
    parser.add_argument("--exp-name", type=str, default="ddqn_learned_penalty")     # the learned-penalty agent whose penalty curves are drawn
    parser.add_argument("--bins", type=int, default=40, help="number of training-progress bins for the curves")
    args = parser.parse_args()
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    runs_by_agent = {}
    for exp_name, _, _ in AGENTS:
        runs_by_agent[exp_name] = load_runs(args.results_dir, args.env_id, exp_name)
    if not any(runs_by_agent.values()):
        print(f"[plot_learned_penalty] no runs found for {args.env_id} in {args.results_dir}")
        return

    learned_runs = runs_by_agent.get(args.exp_name, {})
    learned_label = args.exp_name
    for exp_name, label, _ in AGENTS:
        if exp_name == args.exp_name:
            learned_label = label
    plot_training_curves(args.env_id, runs_by_agent, learned_runs, learned_label, plots_dir, args.bins)
    print(f"[plot_learned_penalty] wrote plots to {plots_dir}")


if __name__ == "__main__":
    main()
