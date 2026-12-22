"""What the penalty network learned: the penalty size over training (0 to 1; the penalty is -1 times it) for the
transitions that changed nothing, for the moving ones and for those the agent chose greedily, its loss, the stuck
rate and episode length of all agents, and penalty maps: the trained network's penalty size for every action in
the states the actor still visits at the end of training, drawn on the grid (one panel per facing direction, one figure per task stage)."""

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

from dqn_common import HIDDEN_SIZE, PENALTY, TransitionPenaltyNetwork, TransitionTable, action_names, make_env, penalties_of_all_actions

# experiment name, legend label, colour (the same colours as plot_comparison.py)
AGENTS = [
    ("ddqn_baseline", "Baseline DDQN", "#1f77b4"),
    ("ddqn_reward_shaping", "RS-DDQN (manual penalty)", "#ff7f0e"),
    ("ddqn_learned_penalty", "LP-DDQN (learned penalty)", "#2ca02c"),
]
# Penalty maps: a state is drawn only if the actor stood in it at least this often per episode in the last quarter of
# training (0.1 = in one of every 10 episodes).  The states on the actor's path are visited about once per episode;
# a state it only reaches by one of its few random actions (epsilon 0.01) far less often, and is left out.
MIN_VISITS_PER_EPISODE = 0.1
DIRECTION_OFFSETS = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}      # (dx, dy) of one step forward; y grows downwards
DIRECTION_NAMES = ["East", "South", "West", "North"]                    # MiniGrid directions 0..3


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


def draw_phase_lines(ax, learned_runs):
    """Two dashed lines: where the warm-up (no penalty) ends and where the turns of penalty network and actor end."""
    config = next(iter(learned_runs.values()))["config"]        # the schedule is the same for every seed
    if "penalty_start_fraction" not in config:                  # a run of an earlier version of the trainer
        return
    total_timesteps = config["total_timesteps"]
    ax.axvline(config["penalty_start_fraction"] * total_timesteps, color="grey", linestyle="--", linewidth=0.8,
               label="end of the warm-up: the turns of penalty network and actor start")
    ax.axvline(config["penalty_end_fraction"] * total_timesteps, color="grey", linestyle=":", linewidth=0.8,
               label="end of the turns: the actor trains on")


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
        # The penalty size (the network's score, kept in 0 to 1 by its loss; the penalty of a transition is -1 times it), averaged
        # over the agent's recent transitions that changed nothing, its recent moving ones and those made by a greedy choice
        fig, ax = plt.subplots(figsize=(7, 4))
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_stuck", bin_edges, "#d62728", "transitions that changed nothing")
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_move", bin_edges, "#2ca02c", "moving transitions")
        plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_greedy", bin_edges, "#9467bd", "transitions the agent chose greedily")
        draw_phase_lines(ax, learned_runs)
        # MiniGrid: the size is the score itself and can lie a little outside [0, 1] (only the loss holds it there),
        # so the axis covers 0 to 1 and grows with the curves; the two thin lines mark 0 and 1
        ax.axhline(0.0, color="#b0b0b0", lw=0.8, zorder=0)
        ax.axhline(1.0, color="#b0b0b0", lw=0.8, zorder=0)
        lowest_drawn, highest_drawn = ax.get_ylim()
        ax.set_ylim(min(lowest_drawn, -0.02), max(highest_drawn, 1.02))
        ax.legend(loc="best", fontsize=8)
        style_axes(ax, "Training step", "penalty size (0 = none, 1 = full penalty)", f"{learned_label}: the learned penalty\n{env_id}")
        fig.tight_layout()
        fig.savefig(plots_dir / "learned_penalty_values.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # The loss of the penalty network: minus the critic's value of the actor's actions
        fig, ax = plt.subplots(figsize=(7, 4))
        if plot_curve_over_seeds(ax, learned_runs, "metrics", "penalty_loss", bin_edges, "#2ca02c", "loss of the penalty network"):
            draw_phase_lines(ax, learned_runs)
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


# ============================================================================
# PENALTY MAPS: the trained network on the states the actor still visits, drawn on the grid
# ============================================================================

def decode_state(observation, width, height):
    """(x, y, direction, a key lies on the ground, a door is open) of a state, read off its observation vector (dqn_common.FlatImageAndDirectionWrapper)."""
    grid = observation[:width * height * 3].reshape(width, height, 3)     # cell (x, y) holds [object type / 10, colour / 5, state / 3]
    agent_cells = np.argwhere(np.isclose(grid[:, :, 0], 1.0))               # object type 10 = the agent
    x, y = (int(agent_cells[0][0]), int(agent_cells[0][1])) if len(agent_cells) else (-1, -1)
    direction = int(np.argmax(observation[width * height * 3:]))           # the one-hot direction at the end of the vector
    key_on_ground = bool(np.isclose(grid[:, :, 0], 0.5).any())             # object type 5 = key; gone from the grid once it is carried
    door_cells = np.isclose(grid[:, :, 0], 0.4)                            # object type 4 = door
    door_open = bool((door_cells & np.isclose(grid[:, :, 2], 0.0)).any())  # door state 0 = open
    return x, y, direction, key_on_ground, door_open


def read_grid_layout(env_id, seed, action_set):
    """The grid a run was trained on: (width, height), the (W, H) boolean wall map and the marks {(x, y): "S" / "G" / "K" / "D"}."""
    env = make_env(env_id, seed, action_set)
    env.reset(seed=seed)
    width, height = int(env.unwrapped.width), int(env.unwrapped.height)
    walls = np.zeros((width, height), dtype=bool)
    marks = {tuple(int(coordinate) for coordinate in env.unwrapped.agent_pos): "S"}
    for x in range(width):
        for y in range(height):
            cell = env.unwrapped.grid.get(x, y)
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
    return (width, height), walls, marks


def rate_transitions(run_dir, num_actions, width, height, marks, device):
    """The trained network on every (state, action) pair of the run's transition table:
    {(x, y, direction, task stage, action): (penalty size in [0, 1], the action left the state unchanged)}.
    marks: the grid's {(x, y): "S" / "G" / "K" / "D"} (read_grid_layout)."""
    table = TransitionTable.load(run_dir / "transition_table.npz", num_actions)
    observation_dim = next(iter(table.next_observation_of.values())).shape[0]
    penalty_net = TransitionPenaltyNetwork(observation_dim, num_actions, HIDDEN_SIZE).to(device)
    penalty_net.load_state_dict(torch.load(run_dir / "penalty_net.pt", map_location=device, weights_only=True))
    penalty_net.eval()
    ratings = {}
    with torch.no_grad():
        # one state at a time: the table gives s'_a of the actions tried in that state
        states_done = set()
        for observation_bytes, _ in table.next_observation_of:
            if observation_bytes in states_done:
                continue
            states_done.add(observation_bytes)
            observation = np.frombuffer(observation_bytes, dtype=np.float32)
            x, y, direction, key_on_ground, door_open = decode_state(observation, width, height)
            # The agent hides the cell it stands on, so in a doorway the observation shows no door: that door is open
            if marks.get((x, y)) == "D":
                door_open = True
            # The task stage of the state, numbered as the trainer counts its visits (state_action_counts):
            # 0 = start, 1 = key picked up, 2 = door opened.  A grid without a key stays in stage 0 until a door opens.
            grid_has_key = "K" in marks.values()
            if door_open:
                stage = 2
            elif grid_has_key and not key_on_ground:
                stage = 1
            else:
                stage = 0
            next_observations_of_actions, known = table.next_observations(observation[None, :])     # (1, num_actions, observation_dim), (1, num_actions)
            penalties = penalties_of_all_actions(penalty_net, torch.tensor(observation[None, :], device=device),
                                                 torch.tensor(next_observations_of_actions, device=device), torch.tensor(known, device=device))   # (1, num_actions)
            for action in np.flatnonzero(known[0]):
                rating = float(penalties[0, action].item() / PENALTY)                               # penalty size, 0 to 1
                unchanged = bool(np.array_equal(observation, next_observations_of_actions[0, action]))
                ratings[(x, y, direction, stage, int(action))] = (rating, unchanged)
    return ratings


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


def plot_penalty_map(env_id, run_title, file_tag, ratings, agent_action_names, walls, marks, stage, plots_dir, subtitle):
    """One figure for one task stage: a panel per facing direction of the agent, and in every cell one mark per action
    of that state in `ratings`, coloured by its penalty size (the penalty is -1 times it)."""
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
                for action, action_name in enumerate(agent_action_names):
                    if (x, y, direction, stage, action) not in ratings:
                        continue                # the actor does not visit this state, or the action was never tried in it
                    rating, unchanged = ratings[(x, y, direction, stage, action)]
                    mark = action_name
                    if action_name == "forward" and unchanged:
                        mark = "forward blocked"        # "forward" that did not leave the cell: the way was blocked
                    if mark not in MARK_SHAPES:
                        continue                # "drop" and "done" of the full action set have no mark
                    corners = [(x + along * facing_x - across * facing_y, y + along * facing_y + across * facing_x)
                               for along, across in MARK_SHAPES[mark]]
                    # fill: the penalty size (white = no penalty, dark red = the full penalty of -1)
                    ax.add_patch(plt.Polygon(corners, facecolor=colour_map(rating), edgecolor="#777777", linewidth=0.6, zorder=3))

    fig.subplots_adjust(left=0.02, right=0.90, bottom=0.06, top=0.86, wspace=0.04, hspace=0.10)      # top: room for the four title lines; bottom: for the two legend lines
    colour_bar = fig.colorbar(plt.cm.ScalarMappable(cmap=colour_map, norm=plt.Normalize(0, 1)), cax=fig.add_axes([0.92, 0.25, 0.018, 0.45]))
    colour_bar.set_label("penalty size  (penalty in the reward = -1 x size; the action's score)", fontsize=9)
    colour_bar.set_ticks([0, 0.5, 1])
    fig.suptitle(f"{env_id}\nlearned penalty of each action, {run_title}\n{subtitle}", fontsize=11, fontweight="bold")
    fig.text(0.46, 0.012, "arrow = forward   bar = forward, blocked   triangle = turn to that side   diamond = pickup   square = toggle\n"
                          "S = Start   G = Goal   K = Key   D = Door   dark = wall   nothing drawn = the actor does not come to that state at the end of training, or never tried the action",
             ha="center", va="bottom", fontsize=8.5, color="#444444")
    fig.savefig(plots_dir / f"{env_id}_penalty_map_{file_tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_penalty_maps(env_id, learned_runs, learned_label, plots_dir):
    """One penalty map per learned-penalty run; DoorKey gets one per task stage.  Each map has a panel per facing direction."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed, run in sorted(learned_runs.items()):
        if not (run["run_dir"] / "penalty_net.pt").exists() or not (run["run_dir"] / "transition_table.npz").exists():
            print(f"[plot_learned_penalty] {run['run_dir'].name}: no penalty network or transition table; map skipped")
            continue
        # the grid layout this run was trained on, and the names of the agent's actions
        action_set = run["config"].get("action_set", "task")
        (width, height), walls, marks = read_grid_layout(env_id, seed, action_set)
        env = make_env(env_id, seed, action_set)
        num_actions = env.action_space.n
        env.close()
        agent_action_names = action_names(env_id, action_set, num_actions)

        all_ratings = rate_transitions(run["run_dir"], num_actions, width, height, marks, device)

        # ---- the states the actor still visits at the end of training ----
        # Steps the actor stood in each state during the last quarter of training, when it acts on the final penalties
        # and takes only 1 random action in 100.  (The transition table also holds every state that the two agents
        # only reached while they explored at random, e.g. the start cell with the key already picked up.)
        last_quarter_counts = np.load(run["run_dir"] / "state_action_counts_last_quarter.npy")     # (x, y, direction, action, stage)
        visits = last_quarter_counts.sum(axis=3)                                                    # (x, y, direction, stage)
        last_quarter_start = 0.75 * run["config"]["total_timesteps"]
        episodes_in_last_quarter = sum(1 for row in run["episodes"] if float(row["global_step"]) >= last_quarter_start)
        # at least 1 visit, so that a run without a finished episode in the last quarter does not count as visiting every state
        visited = visits >= max(1.0, MIN_VISITS_PER_EPISODE * episodes_in_last_quarter)             # (x, y, direction, stage) bool
        # only the actions of those states are drawn and counted
        ratings = {}
        for (x, y, direction, stage, action), rating in all_ratings.items():
            if visited[x, y, direction, stage]:
                ratings[(x, y, direction, stage, action)] = rating
        if not ratings:
            print(f"[plot_learned_penalty] {run['run_dir'].name}: no visited state in the transition table; map skipped")
            continue

        stuck_outputs = [rating for rating, unchanged in ratings.values() if unchanged]
        moving_outputs = [rating for rating, unchanged in ratings.values() if not unchanged]
        subtitle = (f"{learned_label}, seed {seed}: the {int(visited.sum())} states the actor still visits in the last quarter of training "
                    f"(at least once per {1 / MIN_VISITS_PER_EPISODE:.0f} episodes)\n"
                    f"mean penalty size {np.mean(stuck_outputs) if stuck_outputs else 0.0:.2f} for their {len(stuck_outputs)} actions that change nothing, "
                    f"{np.mean(moving_outputs) if moving_outputs else 0.0:.2f} for their {len(moving_outputs)} other actions")
        # DoorKey has three task stages and the transitions of each are separate: one map per stage.
        # (file suffix, text for the title, task stage: 0 = start, 1 = key picked up, 2 = door opened)
        if "DoorKey" in env_id:
            stages = [("_initial", ", before the key is picked up", 0),
                      ("_key_picked", ", key picked up and door closed", 1),
                      ("_door_opened", ", door opened", 2)]
        else:
            stages = [("", "", 0)]
        for stage_suffix, stage_title, stage in stages:
            plot_penalty_map(env_id, f"seed {seed}{stage_title}", f"seed{seed}{stage_suffix}", ratings, agent_action_names,
                             walls, marks, stage, plots_dir, subtitle)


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
    if learned_runs:
        plot_penalty_maps(args.env_id, learned_runs, learned_label, plots_dir)
    print(f"[plot_learned_penalty] wrote plots to {plots_dir}")


if __name__ == "__main__":
    main()
