"""Navigation test of the trained baseline agents (with and without hindsight goals) as goal-conditioned networks
Q(s, goal, a): the goal of the layout is moved to every free cell in turn and the agent acts greedily from the start.
Writes a map of the cells it reached per run (goal_navigation.png) and the numbers (goal_navigation*.csv)."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from minigrid.core.world_object import Goal

from dqn_common import HIDDEN_SIZE, QNetwork, make_env

matplotlib.use("Agg")

# what a cell of the map shows -> its colour (the keys are the numbers stored in the map array)
WALL, NOT_REACHED, REACHED, START, KEY_OR_DOOR = 0, 1, 2, 3, 4
MAP_COLORS = ["#4d4d4d", "#f4c7b8", "#1b9e77", "#ffffff", "#e6ab02"]


def observation_of(env):
    """The agent's observation of the environment's current state (needed after the goal was moved by hand)."""
    # make_env stacks RecordEpisodeStatistics > FlatImageAndDirectionWrapper > ImgObsWrapper > FullyObsWrapper;
    # the same three observation wrappers are applied here, innermost first
    flat_wrapper = env.env
    image_wrapper = flat_wrapper.env
    full_wrapper = image_wrapper.env
    return flat_wrapper.observation(image_wrapper.observation(full_wrapper.observation(env.unwrapped.gen_obs())))


def evaluate_run(run_dir, config):
    """One row per goal cell of the run's layout: where it is, whether the greedy agent reached it and in how many steps.
    Also returns the map of the layout, (height, width) with the numbers WALL .. KEY_OR_DOOR."""
    seed = int(config["seed"])
    env = make_env(config["env_id"], seed, config["action_set"], config["max_steps"])
    env.reset(seed=seed)                    # the layout the run was trained on (--fixed-layout)
    grid_env = env.unwrapped
    saved_weights = torch.load(run_dir / "q_net.pt", map_location="cpu")
    # a run on a large grid has one more hidden layer (dqn_common.parse_args): its weights are then in the saved file
    q_net = QNetwork(env.observation_space.shape[0], env.action_space.n, HIDDEN_SIZE, "extra_layer.0.weight" in saved_weights)
    q_net.load_state_dict(saved_weights)

    # ---- the layout: start cell, real goal, the door's column, and every cell a goal can be put in ----
    start_cell = (int(grid_env.agent_pos[0]), int(grid_env.agent_pos[1]))
    layout_map = np.full((grid_env.height, grid_env.width), WALL)      # indexed [y, x], as matplotlib draws it
    layout_map[start_cell[1], start_cell[0]] = START
    door_x = None                           # stays None in Empty
    goal_cells = []
    for x in range(grid_env.width):
        for y in range(grid_env.height):
            cell = grid_env.grid.get(x, y)
            if cell is None and (x, y) != start_cell:       # an empty cell
                goal_cells.append((x, y))
            elif cell is not None and cell.type == "goal":
                real_goal_cell = (x, y)
                goal_cells.append((x, y))
            elif cell is not None and cell.type in ("key", "door"):
                layout_map[y, x] = KEY_OR_DOOR
                if cell.type == "door":
                    door_x = x

    # ---- one greedy episode per goal cell ----
    rows = []
    for goal_x, goal_y in goal_cells:
        env.reset(seed=seed)
        grid_env.grid.set(real_goal_cell[0], real_goal_cell[1], None)      # take the real goal away
        grid_env.put_obj(Goal(), goal_x, goal_y)                           # a goal the environment rewards, in the tested cell
        observation = observation_of(env)
        seen_observations = set()
        reached = False
        steps = 0
        while True:
            # The policy is greedy and the environment deterministic, and the observation is the whole state: the
            # same observation a second time means the agent walks in a loop for ever, so the episode is stopped
            observation_bytes = observation.tobytes()
            if observation_bytes in seen_observations:
                break
            seen_observations.add(observation_bytes)
            with torch.no_grad():
                action = int(torch.argmax(q_net(torch.tensor(observation).unsqueeze(0)), dim=1).item())
            observation, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            if terminated or truncated:
                reached = reward > 0        # only the step onto the goal has a positive reward
                break
        layout_map[goal_y, goal_x] = REACHED if reached else NOT_REACHED
        rows.append({
            "agent": config["exp_name"], "seed": seed, "goal_x": goal_x, "goal_y": goal_y,
            "is_real_goal": int((goal_x, goal_y) == real_goal_cell),
            # DoorKey: the wall with the door is one column, the agent starts left of it
            "behind_door": int(door_x is not None and goal_x > door_x),
            "reached": int(reached), "steps": steps,
        })
    env.close()
    return rows, layout_map, real_goal_cell


def share_reached(rows):
    """Share of the goal cells of rows that were reached; empty text if there is no such cell."""
    if not rows:
        return ""
    return float(np.mean([row["reached"] for row in rows]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--env-id", default="MiniGrid-DoorKey-20x20-v0")
    parser.add_argument("--plots-dir", default="plots/her")
    args = parser.parse_args()

    # ---- the trained baseline runs of the environment: {agent: {seed: run folder}}, the latest run per seed ----
    # Every experiment name that starts with ddqn_baseline is a baseline agent: ddqn_baseline (no hindsight goals),
    # ddqn_baseline_her, and ddqn_baseline_her_share_<value> of the search workflow.
    run_dirs = {}
    for run_dir in sorted(Path(args.results_dir).glob(f"{args.env_id}__ddqn_baseline*")):
        if (run_dir / "q_net.pt").exists():     # missing if the run was stopped before its end
            with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
                config = json.load(config_file)
            run_dirs.setdefault(config["exp_name"], {})[int(config["seed"])] = (run_dir, config)
    if not run_dirs:
        print(f"No finished {args.env_id} baseline run in {args.results_dir}")
        return
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    agents = sorted(run_dirs)
    seeds = sorted({seed for runs_of_agent in run_dirs.values() for seed in runs_of_agent})

    # ---- evaluate every run; one map per run, rows = seeds (layouts), columns = agents ----
    all_rows = []
    summary_rows = []
    # constrained_layout keeps the two-line titles of a row clear of the maps of the row above
    figure, axes = plt.subplots(len(seeds), len(agents), figsize=(4.2 * len(agents), 4.6 * len(seeds)), squeeze=False, constrained_layout=True)
    for column, agent in enumerate(agents):
        for row_number, seed in enumerate(seeds):
            axis = axes[row_number, column]
            axis.set_xticks([])
            axis.set_yticks([])
            if seed not in run_dirs[agent]:
                axis.set_title(f"{agent}, seed {seed}: no finished run", fontsize=8)
                continue
            run_dir, config = run_dirs[agent][seed]
            rows, layout_map, real_goal_cell = evaluate_run(run_dir, config)
            all_rows.extend(rows)
            summary = {
                "agent": agent, "seed": seed, "goal_cells": len(rows), "reached_share": share_reached(rows),
                "real_goal_reached": [row["reached"] for row in rows if row["is_real_goal"]][0],
                # DoorKey only (both empty in Empty): the cells on the agent's side of the door, and those behind it
                "reached_share_start_room": share_reached([row for row in rows if not row["behind_door"]]) if "DoorKey" in args.env_id else "",
                "reached_share_behind_door": share_reached([row for row in rows if row["behind_door"]]),
                "mean_steps_when_reached": float(np.mean([row["steps"] for row in rows if row["reached"]])) if any(row["reached"] for row in rows) else "",
            }
            summary_rows.append(summary)
            print(f"{agent} seed {seed}: reached {100 * summary['reached_share']:.0f} % of {len(rows)} goal cells, "
                  f"real goal {'reached' if summary['real_goal_reached'] else 'NOT reached'}")
            axis.imshow(layout_map, cmap=ListedColormap(MAP_COLORS), vmin=0, vmax=len(MAP_COLORS) - 1)
            # thin white lines between the cells: minor ticks at the cell borders (cell k spans k - 0.5 .. k + 0.5)
            axis.set_xticks(np.arange(-0.5, layout_map.shape[1]), minor=True)
            axis.set_yticks(np.arange(-0.5, layout_map.shape[0]), minor=True)
            axis.grid(which="minor", color="white", linewidth=0.4)
            axis.tick_params(which="minor", length=0)
            start_y, start_x = np.argwhere(layout_map == START)[0]
            axis.text(start_x, start_y, "S", ha="center", va="center", fontsize=7)
            axis.text(real_goal_cell[0], real_goal_cell[1], "G", ha="center", va="center", fontsize=7, fontweight="bold")
            axis.set_title(f"{agent}, seed {seed}\nreached {100 * summary['reached_share']:.0f} % of {len(rows)} goal cells", fontsize=8)
    figure.suptitle(f"{args.env_id}: goal cells the greedy agent reaches from the start S when the goal is moved there\n"
                    "green: reached, pale red: not reached, G: the goal it was trained on, yellow: key and door, grey: wall", fontsize=10)
    figure.savefig(plots_dir / "goal_navigation.png", dpi=150)
    plt.close(figure)

    # ---- the numbers: one row per (run, goal cell), and one row per run ----
    for file_name, rows in [("goal_navigation_cells.csv", all_rows), ("goal_navigation.csv", summary_rows)]:
        with open(plots_dir / file_name, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"goal_navigation.png, goal_navigation.csv and goal_navigation_cells.csv written to {plots_dir}")


if __name__ == "__main__":
    main()
