"""Writes one interactive HTML page per learned-penalty run: the agent is walked through the grid by hand and the
page shows, for each action at its current state, the sigmoid output of the penalty network, the flag it rounds to and
the resulting penalty (0 or PENALTY), for any training episode, next to the return curves.
The page (penalty_explorer_template.html filled with the run's data) opens in any browser, without internet."""

import argparse
import json
from pathlib import Path

import numpy as np

from dqn_common import action_names
from plot_learned_penalty import load_runs, read_grid_layout

MAX_FRAMES = 150            # snapshots of the penalties kept in the page; more only make the file larger
MAX_CURVE_POINTS = 400      # points of each return curve kept in the page
ROLLING_EPISODES = 20       # the return curves are means over this many episodes, as in plot_comparison.py
STAGE_NAMES = ["Before the key is picked up", "Key picked up, door closed", "Door opened"]


def transition_type(action_name, from_state, to_state):
    """Names what an action did; each state is (x, y, direction, has_key, door_open)."""
    from_x, from_y, from_direction, from_has_key, from_door_open = from_state
    to_x, to_y, to_direction, to_has_key, to_door_open = to_state
    if action_name == "left":
        return "turn left"
    if action_name == "right":
        return "turn right"
    if action_name == "forward":
        return "forward" if (from_x, from_y) != (to_x, to_y) else "forward blocked"     # blocked: a wall or the closed door ahead
    if action_name == "pickup":
        return "pick up key" if to_has_key and not from_has_key else "pickup no effect"
    if action_name == "toggle":
        if to_door_open and not from_door_open:
            return "open door"
        if from_door_open and not to_door_open:
            return "close door"
        return "toggle no effect"
    return "other"                                      # "drop" and "done" of the full action set


def rolling_mean(values, window):
    """Mean of the last `window` values at every position; fewer values at the start."""
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - window)
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)


def build_run_data(env_id, seed, run):
    """Everything the page shows for one run, as one JSON-serialisable dict.  None if the run has no penalty history."""
    history_path = run["run_dir"] / "penalty_history.npz"
    if not history_path.exists():
        return None
    history = np.load(history_path)
    if "probabilities" not in history.files:
        return None             # a run of an earlier version, whose penalty was a continuous score, not a flag
    config = run["config"]
    action_set = config.get("action_set", "task")
    space, walls, marks = read_grid_layout(env_id, seed, action_set)
    num_actions = 1 + int(history["transitions"][:, 1].max())
    agent_action_names = action_names(env_id, action_set, num_actions)

    # ---- the transitions (s, a, s') the agent made: where each starts, where it leads, and what the action did ----
    transitions = []
    for state_index, action, next_state_index in history["transitions"]:
        from_state = space.decode(state_index)
        to_state = space.decode(next_state_index)
        from_x, from_y, from_direction, from_has_key, from_door_open = from_state
        to_x, to_y, to_direction, to_has_key, to_door_open = to_state
        transitions.append({
            "x": from_x, "y": from_y, "d": from_direction,
            "g": int(from_has_key) + int(from_door_open),       # task stage 0, 1, 2: an index into STAGE_NAMES
            "type": transition_type(agent_action_names[action], from_state, to_state),
            "tx": to_x, "ty": to_y, "td": to_direction, "tg": int(to_has_key) + int(to_door_open),
        })

    # ---- snapshots of the penalties, thinned to at most MAX_FRAMES evenly spaced ones ----
    num_snapshots = len(history["steps"])
    frames = np.unique(np.linspace(0, num_snapshots - 1, min(MAX_FRAMES, num_snapshots)).round().astype(int))

    # ---- return curves: rolling means over episodes, thinned to at most MAX_CURVE_POINTS points ----
    episodes = run["episodes"]
    episode_steps = np.array([float(row["global_step"]) for row in episodes])
    original_return = rolling_mean(np.array([float(row["episodic_return"]) for row in episodes]), ROLLING_EPISODES)
    goal_rate = rolling_mean(np.array([float(row["goal_reached"]) for row in episodes]), ROLLING_EPISODES)
    shaped_return = None        # runs logged before the shaped return was added to episodes.csv do not have it
    if episodes and episodes[0].get("shaped_episodic_return"):
        shaped_return = rolling_mean(np.array([float(row["shaped_episodic_return"]) for row in episodes]), ROLLING_EPISODES)
    points = np.unique(np.linspace(0, len(episodes) - 1, min(MAX_CURVE_POINTS, len(episodes))).round().astype(int))

    # ---- the page counts training time in episodes: the episode the agent was in when each snapshot was taken ----
    # (episodes finished before the snapshot's step, plus one; episode numbers start at 1)
    snapshot_steps = history["steps"][frames]
    frame_episodes = np.minimum(np.searchsorted(episode_steps, snapshot_steps, side="right") + 1, len(episodes))

    return {
        "env_id": env_id,
        "seed": seed,
        # what the penalty MLP reads: s alone, or the whole transition
        "penalty_input": "s, s', s - s'" if config.get("penalty_type") == "learned_transition" else "s",
        "penalty": config["penalty"],                           # the penalty of an action is penalty * flag, so 0 or this
        "total_timesteps": config["total_timesteps"],
        "width": space.width,
        "height": space.height,
        "walls": [[int(x), int(y)] for x, y in np.argwhere(walls)],
        "marks": [{"x": x, "y": y, "label": label} for (x, y), label in marks.items()],
        "stages": STAGE_NAMES if space.with_key_door else ["All"],
        "num_episodes": len(episodes),
        "steps": snapshot_steps.tolist(),                       # training step of each snapshot of the penalties
        "frame_episodes": frame_episodes.tolist(),              # episode number of each snapshot
        "transitions": transitions,
        "probabilities": np.round(history["probabilities"][frames].astype(float), 4).tolist(),    # [frame][transition]: sigmoid output, in (0, 1)
        "scores": history["scores"][frames].astype(int).tolist(),                     # [frame][transition]: the flag, 0 or 1
        "visits": history["visits"][frames].tolist(),                                 # [frame][transition], cumulative
        "curve_episodes": (points + 1).tolist(),                # episode number of each point of the return curves
        "original_return": np.round(original_return[points], 4).tolist(),
        "shaped_return": None if shaped_return is None else np.round(shaped_return[points], 4).tolist(),
        "goal_rate": np.round(goal_rate[points], 4).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--plots-dir", type=str, default="plots/penalty_explorer")
    # the learned-penalty agent the pages are built for: ddqn_learned_penalty or ddqn_learned_penalty_transition
    parser.add_argument("--exp-name", type=str, default="ddqn_learned_penalty")
    args = parser.parse_args()
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    template = (Path(__file__).parent / "penalty_explorer_template.html").read_text(encoding="utf-8")

    learned_runs = load_runs(args.results_dir, args.env_id, args.exp_name)
    if not learned_runs:
        print(f"[plot_penalty_explorer] no {args.exp_name} runs found for {args.env_id} in {args.results_dir}")
        return
    for seed, run in sorted(learned_runs.items()):
        run_data = build_run_data(args.env_id, seed, run)
        if run_data is None:
            print(f"[plot_penalty_explorer] {run['run_dir'].name}: no penalty history with flags; skipped")
            continue
        # "</" would end the <script> block that holds the JSON, so it is written as "<\/"
        run_json = json.dumps(run_data, separators=(",", ":")).replace("</", "<\\/")
        page = template.replace("__RUN_DATA__", run_json).replace("__PAGE_TITLE__", f"Penalties {args.env_id} seed {seed}")
        output_path = plots_dir / f"{args.env_id}_penalty_explorer_seed{seed}.html"
        output_path.write_text(page, encoding="utf-8")
        print(f"[plot_penalty_explorer] wrote {output_path} ({len(page) / 1e6:.1f} MB, {len(run_data['transitions'])} transitions, "
              f"{len(run_data['steps'])} training steps)")


if __name__ == "__main__":
    main()
