"""What the penalty MLP learned: the share of stuck and of moving steps it penalises over training, the stuck rate and
episode length of all agents, and the trained flags drawn on the grid: one mark per action, one panel per facing direction.
plot_penalty_explorer.py shows the same penalties interactively, for every training episode."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # draw straight to files; no window is opened
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np

from dqn_common import action_names, make_env
from learned_penalty import DiscreteStateSpace

# experiment name, legend label, colour (the same colours as plot_comparison.py)
AGENTS = [
    ("ddqn_baseline", "Baseline DDQN", "#1f77b4"),
    ("ddqn_reward_shaping", "RS-DDQN (manual penalty)", "#ff7f0e"),
    ("ddqn_learned_penalty", "LP-DDQN (input s)", "#2ca02c"),
    ("ddqn_learned_penalty_transition", "LP-DDQN (input s, s', s - s')", "#9467bd"),
]
DIRECTION_OFFSETS = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}      # (dx, dy) of one step forward; y grows downwards
DIRECTION_NAMES = ["East", "South", "West", "North"]                    # MiniGrid directions 0..3

PROBABILITY_LABEL = "sigmoid output of the head of the action  (above 0.5: flag 1, penalised)"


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

    # What the network penalises: the share of the agent's stuck steps, and of its moving steps, that had flag 1
    if learned_runs:
        fig, ax = plt.subplots(figsize=(7, 4))
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalised_share_stuck", bin_edges, "#d62728", "stuck steps (observation unchanged)")
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalised_share_move", bin_edges, "#2ca02c", "moving steps")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="best", fontsize=9)
        style_axes(ax, "Training step", "share of the steps penalised (flag = 1)", f"{learned_label}: which steps it penalises\n{env_id}")
        fig.tight_layout()
        fig.savefig(plots_dir / "learned_penalty_penalised_share.png", dpi=150, bbox_inches="tight")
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


# ============================================================================
# THE LEARNED TABLE ON THE GRID
# ============================================================================

def read_grid_layout(env_id, seed, action_set):
    """The grid a run was trained on: its state space, the (W, H) boolean wall map and the marks {(x, y): "S" / "G" / "K" / "D"}."""
    env = make_env(env_id, seed, action_set)
    env.reset(seed=seed)
    space = DiscreteStateSpace(env, env_id)
    grid = env.unwrapped.grid
    walls = np.zeros((space.width, space.height), dtype=bool)
    marks = {tuple(int(coordinate) for coordinate in env.unwrapped.agent_pos): "S"}
    for x in range(space.width):
        for y in range(space.height):
            cell = grid.get(x, y)
            if cell is None:
                continue
            if cell.type == "wall":
                walls[x, y] = True
            elif cell.type == "goal":
                marks[(x, y)] = "G"
            elif cell.type == "key":
                marks[(x, y)] = "K"
            elif cell.type == "door":
                marks[(x, y)] = "D"
    env.close()
    return space, walls, marks


def load_final_scores(run_dir):
    """The trained network on every (state, action) pair the agent tried:
    {(state index, action): (sigmoid output, flag 0 or 1, next state index)}.  None if the run has no such history."""
    history_path = run_dir / "penalty_history.npz"
    if not history_path.exists():
        return None
    history = np.load(history_path)
    if "probabilities" not in history.files:
        return None         # a run of an earlier version, whose penalty was a continuous score, not a flag
    final_probabilities = history["probabilities"][-1]      # the last snapshot is taken after the last training step
    final_flags = history["scores"][-1]                     # the same numbers rounded: 0 or 1
    scores = {}
    # with a fixed layout an action has one outcome, so (s, a) identifies the transition (s, a, s')
    for (state, action, next_state), probability, flag in zip(history["transitions"], final_probabilities, final_flags):
        scores[(int(state), int(action))] = (float(probability), int(flag), int(next_state))
    return scores


def draw_layout(ax, walls, marks):
    """Dark walls, the S / G / K / D marks and the cell grid lines."""
    width, height = walls.shape
    for x in range(width):
        for y in range(height):
            if walls[x, y]:
                ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color="#333333"))
    for (x, y), mark in marks.items():
        ax.text(x - 0.36, y - 0.36, mark, color="white", fontsize=8, fontweight="bold", ha="center", va="center",
                path_effects=[path_effects.withStroke(linewidth=2, foreground="black")])
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)         # reversed limits: y grows downwards, as in MiniGrid
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
    ax.grid(which="minor", color="#888888", linestyle="-", linewidth=0.6)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)


# Outline of the mark of each action, as (distance along the facing direction, distance across it) from the cell centre.
# Across is positive on the agent's right-hand side.
MARK_SHAPES = {
    "forward": [(0.19, -0.04), (0.33, -0.04), (0.33, -0.10), (0.47, 0.0), (0.33, 0.10), (0.33, 0.04), (0.19, 0.04)],  # arrow ahead
    "forward blocked": [(0.30, -0.13), (0.38, -0.13), (0.38, 0.13), (0.30, 0.13)],                                 # bar across the way
    "left": [(-0.10, -0.24), (0.0, -0.42), (0.10, -0.24)],                                                         # triangle on the left
    "right": [(-0.10, 0.24), (0.0, 0.42), (0.10, 0.24)],                                                           # triangle on the right
    "pickup": [(-0.21, 0.0), (-0.32, 0.11), (-0.43, 0.0), (-0.32, -0.11)],                                         # diamond behind
    "toggle": [(-0.10, -0.10), (0.10, -0.10), (0.10, 0.10), (-0.10, 0.10)],                                        # square in the centre
}


def plot_transition_map(env_id, run_title, file_tag, scores, agent_action_names, space, walls, marks, has_key, door_open, plots_dir, subtitle):
    """One figure for one task stage (has_key, door_open): a panel per facing direction of the agent, and in every cell
    one mark per action the agent took from that state, coloured by the sigmoid output of that action's head and
    outlined in black where the flag is 1 (penalised).  Nothing is averaged."""
    width, height = walls.shape
    colour_map = plt.get_cmap("Reds")
    panel_size = max(4.5, 0.62 * width)         # inches; grows with the grid so that the marks stay readable
    fig, axes = plt.subplots(2, 2, figsize=(2 * panel_size + 1.6, 2 * panel_size + 1.5))

    for direction, ax in enumerate(axes.flat):
        draw_layout(ax, walls, marks)
        ax.set_title(f"agent facing {DIRECTION_NAMES[direction]}", fontsize=10, fontweight="bold")
        facing_x, facing_y = DIRECTION_OFFSETS[direction]
        for x in range(width):
            for y in range(height):
                if walls[x, y]:
                    continue
                state = space.index(x, y, direction, has_key, door_open)
                for action, action_name in enumerate(agent_action_names):
                    if (state, action) not in scores:
                        continue                # the agent never took this action in this state
                    probability, flag, next_state = scores[(state, action)]
                    mark = action_name
                    # "forward" that did not leave the cell: the way was blocked
                    if action_name == "forward" and space.decode(next_state)[:2] == (x, y):
                        mark = "forward blocked"
                    if mark not in MARK_SHAPES:
                        continue                # "drop" and "done" of the full action set have no mark
                    corners = [(x + along * facing_x - across * facing_y, y + along * facing_y + across * facing_x)
                               for along, across in MARK_SHAPES[mark]]
                    # fill: the sigmoid output; outline: thick black if it rounds to 1 (penalised), thin grey if not
                    ax.add_patch(plt.Polygon(corners, facecolor=colour_map(probability), edgecolor="black" if flag == 1 else "#999999",
                                             linewidth=1.8 if flag == 1 else 0.5, zorder=3))

    fig.subplots_adjust(left=0.02, right=0.90, bottom=0.075, top=0.90, wspace=0.04, hspace=0.10)     # bottom: room for the three legend lines
    colour_bar = fig.colorbar(plt.cm.ScalarMappable(cmap=colour_map, norm=plt.Normalize(0, 1)), cax=fig.add_axes([0.92, 0.25, 0.018, 0.45]))
    colour_bar.set_label(PROBABILITY_LABEL, fontsize=9)
    colour_bar.ax.axhline(0.5, color="black", linewidth=1.5)       # the rounding threshold
    colour_bar.set_ticks([0, 0.5, 1])
    fig.suptitle(f"{env_id}\nlearned penalty flag of each action, {run_title}\n{subtitle}", fontsize=11, fontweight="bold")
    fig.text(0.46, 0.012, "thick black outline = penalised (flag 1, penalty = PENALTY)   thin grey outline = not penalised (flag 0)\n"
                          "arrow = forward   bar = forward, blocked   triangle = turn to that side   diamond = pickup   square = toggle\n"
                          "S = Start   G = Goal   K = Key   D = Door   dark = wall   nothing drawn = the agent never took that action there",
             ha="center", va="bottom", fontsize=8.5, color="#444444")
    fig.savefig(plots_dir / f"{env_id}_penalty_transitions_{file_tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_transition_maps(env_id, learned_runs, learned_label, plots_dir):
    """One transition map per learned-penalty run; DoorKey gets one per task stage.  Each map has a panel per facing direction."""
    for seed, run in sorted(learned_runs.items()):
        # the grid layout this run was trained on, its state space and the names of the agent's actions
        action_set = run["config"].get("action_set", "task")
        space, walls, marks = read_grid_layout(env_id, seed, action_set)

        # the trained penalty of every transition the agent made
        scores = load_final_scores(run["run_dir"])
        if scores is None:
            print(f"[plot_learned_penalty] {run['run_dir'].name}: no penalty history with flags; skipped")
            continue
        num_actions = 1 + max(action for _, action in scores)
        agent_action_names = action_names(env_id, action_set, num_actions)

        # DoorKey has three task stages and the transitions of each are separate: one map per stage.
        # (file suffix, text for the title, key picked, door opened)
        if space.with_key_door:
            stages = [("_initial", ", before the key is picked up", False, False),
                      ("_key_picked", ", key picked up and door closed", True, False),
                      ("_door_opened", ", door opened", True, True)]
        else:
            stages = [("", "", False, False)]
        num_penalised = sum(flag for _, flag, _ in scores.values())
        subtitle = f"{learned_label}: {num_penalised} of the {len(scores)} (state, action) pairs the agent tried are penalised"
        for stage_suffix, stage_title, has_key, door_open in stages:
            plot_transition_map(env_id, f"seed {seed}{stage_title}", f"seed{seed}{stage_suffix}", scores, agent_action_names,
                                space, walls, marks, has_key, door_open, plots_dir, subtitle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--plots-dir", type=str, default="plots/learned_penalty")
    # the learned-penalty agent whose penalties are drawn: ddqn_learned_penalty or ddqn_learned_penalty_transition
    parser.add_argument("--exp-name", type=str, default="ddqn_learned_penalty")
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

    learned_runs = runs_by_agent[args.exp_name]
    learned_label = args.exp_name
    for exp_name, label, _ in AGENTS:
        if exp_name == args.exp_name:
            learned_label = label
    plot_training_curves(args.env_id, runs_by_agent, learned_runs, learned_label, plots_dir, args.bins)
    if learned_runs:
        plot_transition_maps(args.env_id, learned_runs, learned_label, plots_dir)
    print(f"[plot_learned_penalty] wrote plots to {plots_dir}")


if __name__ == "__main__":
    main()
