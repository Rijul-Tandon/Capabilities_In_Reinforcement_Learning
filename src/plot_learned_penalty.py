"""What the learned penalty head learned: its scores on stuck and moving transitions over training, the stuck rate
and episode length of all agents, and the trained penalty table drawn on the grid (heat maps, transition arrows,
histograms and a per-seed summary)."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # draw straight to files; no window is opened
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import torch

from dqn_common import make_env
from learned_penalty import DiscreteStateSpace

# experiment name, legend label, colour (the same colours as plot_comparison.py)
AGENTS = [
    ("ddqn_baseline", "Baseline DDQN", "#1f77b4"),
    ("ddqn_reward_shaping", "RS-DDQN (manual penalty)", "#ff7f0e"),
    ("ddqn_learned_penalty", "LP-DDQN (learned penalty)", "#2ca02c"),
]
DIRECTION_NAMES = {0: "East", 1: "South", 2: "West", 3: "North"}
DIRECTION_OFFSETS = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}      # (dx, dy) of one step forward; y grows downwards

# Transition types of the learned table that are drawn on the grid
TRANSITION_TYPES = ["stay", "forward", "turn"]
# "pick up key" and "open door" are the two DoorKey transitions that change the task stage; they are in the summary only
TRANSITION_COLOURS = {"stay": "#d62728", "forward": "#2ca02c", "turn": "#1f77b4", "pick up key": "#ff7f0e", "open door": "#9467bd"}
TRANSITION_TITLES = {"stay": "stay in place  s → s", "forward": "move forward one cell", "turn": "turn on the spot"}
SCORE_LABEL = "penalty score  (penalty = scale × score)"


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


def plot_training_curves(env_id, runs_by_agent, plots_dir, num_bins):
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

    # What the head penalises: its score on stuck and on moving transitions
    learned_runs = runs_by_agent["ddqn_learned_penalty"]
    if learned_runs:
        fig, ax = plt.subplots(figsize=(7, 4))
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_prob_stuck", bin_edges, "#d62728", "stuck transitions (observation unchanged)")
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_prob_move", bin_edges, "#2ca02c", "moving transitions")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="best", fontsize=9)
        style_axes(ax, "Training step", "penalty score (penalty = scale × score)", f"Learned penalty head: what it penalises ({env_id})")
        fig.tight_layout()
        fig.savefig(plots_dir / "learned_penalty_probability.png", dpi=150)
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
            style_axes(ax, "Training step", ylabel, f"{title} ({env_id})")
            fig.tight_layout()
            fig.savefig(plots_dir / file_name, dpi=150)
        plt.close(fig)


# ============================================================================
# THE LEARNED TABLE ON THE GRID
# ============================================================================

def load_score_table(head_path, num_states):
    """The trained table as a (num_states, num_states) array: score[s, s'] = sigmoid(logit), NaN for a transition the agent never made."""
    saved_head = torch.load(head_path, map_location="cpu")      # the state dict of TransitionPenaltyHead
    if "transition_states" not in saved_head:
        return None         # a run saved before the table was limited to the observed transitions
    score_table = np.full((num_states, num_states), np.nan)
    transition_states = saved_head["transition_states"].numpy()     # (num_slots, 2): s and s' of every slot, -1 if unused
    scores = torch.sigmoid(saved_head["transition_logits"] + saved_head["bias"][0]).numpy()     # (num_slots,)
    used_slots = transition_states[:, 0] >= 0
    score_table[transition_states[used_slots, 0], transition_states[used_slots, 1]] = scores[used_slots]
    return score_table


def penalty_maps(score_table, space, walls, has_key, door_open):
    """The score of each transition type from every cell, in one task stage (has_key, door_open): per type four
    (W, H) maps, one per facing direction.  NaN for walls, for moves into a wall and for transitions the agent never made."""
    width, height = space.width, space.height
    free = ~walls       # (W, H) boolean: cells the agent can stand on
    stay_maps, move_maps, turn_maps = [], [], []

    for direction in range(4):
        step_x, step_y = DIRECTION_OFFSETS[direction]
        stay_scores = np.full((width, height), np.nan)
        move_scores = np.full((width, height), np.nan)
        turn_scores = np.full((width, height), np.nan)
        for x in range(width):
            for y in range(height):
                if not free[x, y]:
                    continue
                state = space.index(x, y, direction, has_key, door_open)
                stay_scores[x, y] = score_table[state, state]
                ahead_x, ahead_y = x + step_x, y + step_y
                if 0 <= ahead_x < width and 0 <= ahead_y < height and not walls[ahead_x, ahead_y]:
                    move_scores[x, y] = score_table[state, space.index(ahead_x, ahead_y, direction, has_key, door_open)]
                # turning: the mean score of the turn to the left and the turn to the right, over those the agent made
                left_turn_score = score_table[state, space.index(x, y, (direction - 1) % 4, has_key, door_open)]
                right_turn_score = score_table[state, space.index(x, y, (direction + 1) % 4, has_key, door_open)]
                if np.isfinite(left_turn_score) or np.isfinite(right_turn_score):
                    turn_scores[x, y] = np.nanmean([left_turn_score, right_turn_score])
        stay_maps.append(stay_scores)
        move_maps.append(move_scores)
        turn_maps.append(turn_scores)

    return {"stay": stay_maps, "forward": move_maps, "turn": turn_maps}


def draw_layout(ax, walls, marks):
    """Dark walls, the S / G / K / D marks and the cell grid lines."""
    width, height = walls.shape
    for x in range(width):
        for y in range(height):
            if walls[x, y]:
                ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color="#333333"))
    for (x, y), mark in marks.items():
        ax.text(x + 0.33, y - 0.33, mark, color="white", fontsize=9, fontweight="bold", ha="center", va="center",
                path_effects=[path_effects.withStroke(linewidth=2, foreground="black")])
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)         # reversed limits: y grows downwards, as in MiniGrid
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
    ax.grid(which="minor", color="#888888", linestyle="-", linewidth=0.6)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)


def plot_transition_map(env_id, run_title, file_tag, maps, walls, marks, plots_dir, subtitle):
    """One grid: a disc per cell for s -> s and one arrow per direction for the move to the next cell, coloured by score."""
    width, height = walls.shape
    colour_map = plt.get_cmap("Reds")
    stay_maps = np.stack(maps["stay"])      # (4, W, H): one map per facing direction
    move_maps = maps["forward"]

    fig, ax = plt.subplots(figsize=(0.95 * width + 2.4, 0.95 * height + 1.4))
    draw_layout(ax, walls, marks)
    for x in range(width):
        for y in range(height):
            if walls[x, y]:
                continue
            # no disc if the agent never stayed in place in this cell, in any facing direction
            if np.isfinite(stay_maps[:, x, y]).any():
                stay_score = np.nanmean(stay_maps[:, x, y])     # mean over the facing directions
                ax.add_patch(plt.Circle((x, y), 0.17, color=colour_map(stay_score), ec="#555555", lw=0.5, zorder=3))
            for direction in range(4):
                move_score = move_maps[direction][x, y]
                if not np.isfinite(move_score):
                    continue
                step_x, step_y = DIRECTION_OFFSETS[direction]
                ax.annotate("", xy=(x + 0.47 * step_x, y + 0.47 * step_y), xytext=(x + 0.2 * step_x, y + 0.2 * step_y),
                            arrowprops=dict(arrowstyle="-|>", color=colour_map(move_score), lw=1.8, mutation_scale=9, shrinkA=0, shrinkB=0),
                            zorder=4)
    colour_bar = fig.colorbar(plt.cm.ScalarMappable(cmap=colour_map, norm=plt.Normalize(0, 1)), ax=ax, fraction=0.045, pad=0.03)
    colour_bar.set_label(SCORE_LABEL, fontsize=9)
    ax.set_title(f"{env_id} — learned penalty per transition, {run_title}\n"
                 f"disc = stay in place (mean over facing directions);  arrow = move one cell that way\n{subtitle}",
                 fontsize=9.5, fontweight="bold")
    fig.text(0.42, 0.01, "S = Start   G = Goal   K = Key   D = Door   dark = wall   nothing drawn = the agent never made that transition",
             ha="center", va="bottom", fontsize=8, color="#444444")
    fig.savefig(plots_dir / f"{env_id}_penalty_transitions_{file_tag}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_penalty_histogram(env_id, run_title, file_tag, maps, plots_dir):
    """Distribution of the scores over the free cells, one histogram per transition type."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for transition_type in TRANSITION_TYPES:
        scores = np.concatenate([score_map[np.isfinite(score_map)].ravel() for score_map in maps[transition_type]])
        if not len(scores):
            continue
        colour = TRANSITION_COLOURS[transition_type]
        ax.hist(scores, bins=np.linspace(0, 1, 26), color=colour, alpha=0.45,
                label=f"{transition_type} (mean {scores.mean():.2f}, n={len(scores)})")
        ax.axvline(scores.mean(), color=colour, lw=1.5, ls="--")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=9, loc="best")
    style_axes(ax, SCORE_LABEL, "number of (cell, direction) entries", f"Learned penalty distribution by transition type ({env_id}, {run_title})")
    fig.tight_layout()
    fig.savefig(plots_dir / f"{env_id}_penalty_histogram_{file_tag}.png", dpi=150)
    plt.close(fig)


def plot_penalty_tables(env_id, learned_runs, plots_dir):
    """The three figures of every learned-penalty run, then one summary figure over the seeds."""
    mean_scores_by_seed = {}
    for seed, run in sorted(learned_runs.items()):
        config = run["config"]

        # the grid layout this run was trained on, and its state space
        env = make_env(env_id, seed, config.get("action_set", "task"))
        env.reset(seed=seed)
        space = DiscreteStateSpace(env, env_id)
        grid = env.unwrapped.grid
        walls = np.zeros((space.width, space.height), dtype=bool)
        marks = {tuple(env.unwrapped.agent_pos): "S"}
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

        # the trained table
        head_path = run["run_dir"] / "penalty_net.pt"
        if not head_path.exists():
            continue
        score_table = load_score_table(head_path, space.size)
        if score_table is None:
            print(f"[plot_learned_penalty] {run['run_dir'].name}: penalty_net.pt does not match the current table format; skipped")
            continue

        # DoorKey has three task stages and the table holds separate transitions for each: one set of figures per stage.
        # (file suffix, text for the titles, key picked, door opened)
        if space.with_key_door:
            stages = [("_initial", ", before the key is picked up", False, False),
                      ("_key_picked", ", key picked up and door closed", True, False),
                      ("_door_opened", ", door opened", True, True)]
        else:
            stages = [("", "", False, False)]
        subtitle = f"{int(np.isfinite(score_table).sum())} transitions made by the agent in all"
        maps_of_all_stages = {transition_type: [] for transition_type in TRANSITION_TYPES}      # for the summary

        for stage_suffix, stage_title, has_key, door_open in stages:
            maps = penalty_maps(score_table, space, walls, has_key, door_open)
            for transition_type in TRANSITION_TYPES:
                maps_of_all_stages[transition_type].extend(maps[transition_type])
            run_title = f"seed {seed}{stage_title}"
            file_tag = f"seed{seed}{stage_suffix}"
            plot_transition_map(env_id, run_title, file_tag, maps, walls, marks, plots_dir, subtitle)
            plot_penalty_histogram(env_id, run_title, file_tag, maps, plots_dir)

            # the table as heat maps: one row per transition type, one column per facing direction
            fig, axes = plt.subplots(len(TRANSITION_TYPES), 4, figsize=(3.4 * 4 + 1.2, 3.3 * len(TRANSITION_TYPES)), squeeze=False)
            for row, transition_type in enumerate(TRANSITION_TYPES):
                for direction in range(4):
                    ax = axes[row, direction]
                    scores = maps[transition_type][direction]
                    # the maps are indexed [x, y] but imshow expects [row = y, column = x], hence the transpose
                    image = ax.imshow(scores.T, origin="upper", cmap="Reds", vmin=0.0, vmax=1.0, aspect="equal")
                    for x in range(space.width):
                        for y in range(space.height):
                            if not walls[x, y] and np.isfinite(scores[x, y]):
                                ax.text(x, y, f"{scores[x, y]:.3f}", ha="center", va="center", fontsize=6,
                                        color="black" if scores[x, y] < 0.6 else "white")
                    draw_layout(ax, walls, marks)
                    panel_title = TRANSITION_TITLES[transition_type] + f"\nfacing {DIRECTION_NAMES[direction]}"
                    ax.set_title(panel_title, fontsize=10, fontweight="bold", pad=6)
            fig.subplots_adjust(right=0.9, wspace=0.08, hspace=0.3)
            # one colour bar for all panels, in its own narrow axes at the right edge: [left, bottom, width, height]
            colour_bar = fig.colorbar(image, cax=fig.add_axes([0.92, 0.2, 0.015, 0.6]))
            colour_bar.set_label(SCORE_LABEL, fontsize=9)
            fig.suptitle(f"{env_id} — learned penalty table, {run_title}  ({subtitle})", fontsize=11, fontweight="bold", y=0.995)
            fig.text(0.44, 0.005, "S = Start   G = Goal   K = Key   D = Door   dark = wall   no number = the agent never made that transition",
                     ha="center", va="bottom", fontsize=8, color="#444444")
            fig.savefig(plots_dir / f"{env_id}_penalty_table_{file_tag}.png", dpi=170, bbox_inches="tight")
            plt.close(fig)

        # mean score of each transition type over all cells, directions and stages
        mean_scores_by_seed[seed] = {}
        for transition_type in TRANSITION_TYPES:
            mean_scores_by_seed[seed][transition_type] = float(np.nanmean(np.stack(maps_of_all_stages[transition_type])))
        if space.with_key_door:
            # The two transitions that change the stage keep (x, y, direction) and switch one flag on.  A state index
            # ends in the two binary digits (key picked, door opened), so index % 4 is 0, 2 and 3 in the three stages.
            from_states, to_states = np.nonzero(np.isfinite(score_table))       # every transition the agent made
            same_place = from_states // 4 == to_states // 4
            picks_up_key = same_place & (from_states % 4 == 0) & (to_states % 4 == 2)
            opens_door = same_place & (from_states % 4 == 2) & (to_states % 4 == 3)
            if picks_up_key.any():
                mean_scores_by_seed[seed]["pick up key"] = float(score_table[from_states[picks_up_key], to_states[picks_up_key]].mean())
            if opens_door.any():
                mean_scores_by_seed[seed]["open door"] = float(score_table[from_states[opens_door], to_states[opens_door]].mean())
        print(f"[plot_learned_penalty] seed {seed}: "
              + ", ".join(f"{transition_type} {mean_score:.4f}" for transition_type, mean_score in mean_scores_by_seed[seed].items()))

    # Summary: mean score per transition type, one group of bars per seed
    if mean_scores_by_seed:
        seeds = sorted(mean_scores_by_seed)
        bar_types = []      # the types that at least one seed has, in the order of TRANSITION_COLOURS
        for transition_type in TRANSITION_COLOURS:
            if any(transition_type in mean_scores for mean_scores in mean_scores_by_seed.values()):
                bar_types.append(transition_type)
        bar_width = 0.8 / len(bar_types)
        fig, ax = plt.subplots(figsize=(1.4 * len(seeds) + 3.5, 3.6))
        for bar_number, transition_type in enumerate(bar_types):
            # a seed whose agent never picked up the key or opened the door has no bar for that transition
            heights = [mean_scores_by_seed[seed].get(transition_type, np.nan) for seed in seeds]
            # the offset centres each seed's group of bars on its tick
            ax.bar(np.arange(len(seeds)) + (bar_number - (len(bar_types) - 1) / 2) * bar_width, heights,
                   width=bar_width, color=TRANSITION_COLOURS[transition_type], label=transition_type)
        ax.set_xticks(np.arange(len(seeds)))
        ax.set_xticklabels([f"seed {seed}" for seed in seeds])
        ax.set_ylim(0, 1)
        ax.legend(fontsize=9, loc="best")
        style_axes(ax, "", "mean penalty score", f"Learned penalty by transition type ({env_id})")
        fig.tight_layout()
        fig.savefig(plots_dir / f"{env_id}_penalty_table_summary.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--plots-dir", type=str, default="plots/learned_penalty")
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

    plot_training_curves(args.env_id, runs_by_agent, plots_dir, args.bins)
    if runs_by_agent["ddqn_learned_penalty"]:
        plot_penalty_tables(args.env_id, runs_by_agent["ddqn_learned_penalty"], plots_dir)
    print(f"[plot_learned_penalty] wrote plots to {plots_dir}")


if __name__ == "__main__":
    main()
