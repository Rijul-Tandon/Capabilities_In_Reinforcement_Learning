"""No sigmoid on the penalty network's score (penalty = -score, any real number) against the sigmoid version, both
with layer normalisation: how the penalties end up, and how the actor does.
Run: python no_sigmoid_analysis.py <no-sigmoid runs> <sigmoid runs> <baseline runs> <folder of dqn_common.py> <output folder> <env id>"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

runs_of_version = {"no sigmoid": Path(sys.argv[1]), "sigmoid": Path(sys.argv[2])}
baseline_runs = Path(sys.argv[3])
sys.path.insert(0, sys.argv[4])
output_dir = Path(sys.argv[5])
env_id = sys.argv[6]
output_dir.mkdir(parents=True, exist_ok=True)

import dqn_common

COLOURS = {"no sigmoid": "#d9730d", "sigmoid": "#257de0"}
GREEDY_ROLLOUT_STEPS = 100          # the fixed 6x6 layouts need 3 to 15 steps


def read_csv(path):
    with open(path, "r", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def number(text):
    return float(text) if text not in ("", "nan") else np.nan


summary_rows = []
curves = {}                         # (version, seed) -> the time series drawn below
for version, runs_folder in runs_of_version.items():
    for run_dir in sorted((runs_folder / "results").glob(f"{env_id}__ddqn_learned_penalty__*")):
        if not (run_dir / "penalty_net.pt").exists():
            continue
        with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        seed = int(config["seed"])
        total_timesteps = int(config["total_timesteps"])
        env = dqn_common.make_env(env_id, seed, config["action_set"])
        num_actions = env.action_space.n
        observation_dim = env.observation_space.shape[0]
        names = dqn_common.action_names(env_id, config["action_set"], num_actions)
        table = dqn_common.TransitionTable.load(run_dir / "transition_table.npz", num_actions)
        penalty_net = dqn_common.TransitionPenaltyNetwork(observation_dim, num_actions, int(config["hidden_size"]))
        penalty_net.load_state_dict(torch.load(run_dir / "penalty_net.pt", map_location="cpu"))
        critic_net = dqn_common.QNetwork(observation_dim, num_actions, int(config["hidden_size"]))
        critic_net.load_state_dict(torch.load(run_dir / "critic_net.pt", map_location="cpu"))
        q_net = dqn_common.QNetwork(observation_dim, num_actions, int(config["hidden_size"]))
        q_net.load_state_dict(torch.load(run_dir / "q_net.pt", map_location="cpu"))

        # ---- the trained penalty network on every state the two agents visited ----
        state_bytes = sorted({observation_bytes for observation_bytes, _ in table.next_observation_of})
        states = np.array([np.frombuffer(observation_bytes, dtype=np.float32) for observation_bytes in state_bytes])
        next_states, known = table.next_observations(states)        # (states, num_actions, observation_dim), (states, num_actions)
        with torch.no_grad():
            scores = dqn_common.scores_of_all_actions(penalty_net, torch.tensor(states), torch.tensor(next_states)).numpy()   # (states, num_actions)
            critic_q_values = critic_net(torch.tensor(states)).numpy()
            actor_q_values = q_net(torch.tensor(states)).numpy()
        # penalty = PENALTY * size; the size is the score itself without the sigmoid
        sizes = scores if version == "no sigmoid" else 1.0 / (1.0 + np.exp(-scores))
        penalties = dqn_common.PENALTY * sizes
        complete = known.all(axis=1)                                # only states in which every action has been tried
        unchanged = (next_states == states[:, None, :]).all(axis=2) & known     # True where the action changes nothing
        is_critic_best = np.eye(num_actions, dtype=bool)[critic_q_values.argmax(axis=1)]
        # the spread of the penalties inside one state: what the loss sets (it cannot see their common level)
        spread_in_state = penalties[complete].max(axis=1) - penalties[complete].min(axis=1)

        # ---- the final actor, acting greedily from the start of the fixed layout ----
        observation, _ = env.reset(seed=seed)
        greedy_steps = "never"
        for step in range(GREEDY_ROLLOUT_STEPS):
            with torch.no_grad():
                action = int(q_net(torch.tensor(observation[None, :])).argmax(dim=1).item())
            observation, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                greedy_steps = str(step + 1) if reward > 0 else "never"
                break
        env.close()

        episodes = read_csv(run_dir / "episodes.csv")
        episode_steps = np.array([int(row["global_step"]) for row in episodes])
        goal_reached = np.array([float(row["goal_reached"]) for row in episodes])
        episode_lengths = np.array([float(row["episodic_length"]) for row in episodes])
        in_turns = (episode_steps >= 0.25 * total_timesteps) & (episode_steps < 0.75 * total_timesteps)
        in_final_quarter = episode_steps >= 0.75 * total_timesteps
        metrics = read_csv(run_dir / "metrics.csv")
        metric_steps = np.array([float(row["global_step"]) for row in metrics])
        final_metrics = [row for row in metrics if float(row["global_step"]) >= 0.75 * total_timesteps]

        summary_row = {
            "version": version, "seed": seed,
            "goal_rate_in_the_turns": float(goal_reached[in_turns].mean()),
            "goal_rate_final_quarter": float(goal_reached[in_final_quarter].mean()),
            "steps_per_episode_final_quarter": float(episode_lengths[in_final_quarter].mean()),
            "stuck_rate_final_quarter": float(np.mean([float(row["stuck_rate"]) for row in final_metrics])),
            "penalty_per_step_final_quarter": float(np.mean([float(row["mean_penalty"]) for row in final_metrics])),
            "final_greedy_policy_steps": greedy_steps,
            "lowest_penalty": float(penalties[known].min()), "highest_penalty": float(penalties[known].max()),
            "share_of_penalties_above_0_a_bonus": float((penalties[complete] > 0).mean()),
            "share_of_penalties_below_minus_1": float((penalties[complete] < -1).mean()),
            "mean_spread_of_the_penalties_in_a_state": float(spread_in_state.mean()),
            "penalty_of_critic_best_action": float(penalties[complete][is_critic_best[complete]].mean()),
            "penalty_of_other_actions": float(penalties[complete][~is_critic_best[complete]].mean()),
            "penalty_where_nothing_changes": float(penalties[complete][unchanged[complete]].mean()),
            "penalty_where_something_changes": float(penalties[complete][~unchanged[complete]].mean()),
            # the actor's own Q-values at the end: the original return is at most 1
            "lowest_actor_q": float(actor_q_values.min()), "highest_actor_q": float(actor_q_values.max()),
            "highest_critic_q": float(critic_q_values.max()),
        }
        for action, name in enumerate(names):
            summary_row[f"penalty_{name}"] = float(penalties[complete, action].mean())
        summary_rows.append(summary_row)

        # goal rate over windows of 5,000 steps, and the logged series
        window_edges = np.arange(0, total_timesteps + 1, 5000)
        window_goal_rate = [goal_reached[(episode_steps >= start) & (episode_steps < end)].mean()
                            if ((episode_steps >= start) & (episode_steps < end)).any() else np.nan
                            for start, end in zip(window_edges[:-1], window_edges[1:])]
        curves[(version, seed)] = {
            "window_steps": (window_edges[:-1] + window_edges[1:]) / 2, "goal_rate": np.array(window_goal_rate),
            "metric_steps": metric_steps,
            # the logged "penalty size" of recent transitions; the penalty is PENALTY times it
            "penalty_stuck": np.array([dqn_common.PENALTY * number(row["penalty_stuck"]) for row in metrics]),
            "penalty_move": np.array([dqn_common.PENALTY * number(row["penalty_move"]) for row in metrics]),
            "actor_q": np.array([number(row["q_value"]) for row in metrics]),
            "total_timesteps": total_timesteps,
        }

# ---- the baseline of the same seeds ----
baseline_steps = []
for run_dir in sorted((baseline_runs / "results").glob(f"{env_id}__ddqn_baseline__*")):
    with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
        total_timesteps = int(json.load(config_file)["total_timesteps"])
    lengths = [float(row["episodic_length"]) for row in read_csv(run_dir / "episodes.csv") if int(row["global_step"]) >= 0.75 * total_timesteps]
    baseline_steps.append(float(np.mean(lengths)))
print(f"{env_id}: baseline steps per episode, last quarter:", " / ".join(f"{value:.1f}" for value in baseline_steps))

columns = list(summary_rows[0].keys())
with open(output_dir / f"no_sigmoid_{env_id}.csv", "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(summary_rows)
for column in columns[2:]:
    cells = []
    for version in runs_of_version:
        values = [row[column] for row in summary_rows if row["version"] == version]
        cells.append(f"{version}: " + " / ".join(f"{value:.3f}" if isinstance(value, float) else str(value) for value in values))
    print(f"  {column:45s} " + "   |   ".join(cells))

# ---- figure: one colour per version, one line per seed ----
figure, (goal_axis, penalty_axis, q_axis) = plt.subplots(1, 3, figsize=(18, 5.2))
for (version, seed), curve in curves.items():
    colour = COLOURS[version]
    goal_axis.plot(curve["window_steps"], curve["goal_rate"], color=colour, linewidth=1.6, alpha=0.9)
    penalty_axis.plot(curve["metric_steps"], curve["penalty_stuck"], color=colour, linewidth=1.4)
    penalty_axis.plot(curve["metric_steps"], curve["penalty_move"], color=colour, linewidth=1.4, linestyle=(0, (4, 3)))
    q_axis.plot(curve["metric_steps"], curve["actor_q"], color=colour, linewidth=1.4)
total_timesteps = next(iter(curves.values()))["total_timesteps"]
for axis in (goal_axis, penalty_axis, q_axis):
    axis.axvspan(0.25 * total_timesteps, 0.75 * total_timesteps, color="#000000", alpha=0.04, linewidth=0)       # the turns
    axis.set_xlabel("Environment step (shaded: the turns)")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
goal_axis.set_ylabel("Share of episodes that reach the goal (per 5,000 steps)")
goal_axis.set_title("Goal reached by the actor (one line per seed)", fontsize=11, loc="left")
penalty_axis.set_ylabel("Mean penalty of the actor's recent transitions")
penalty_axis.set_title("Penalty in the actor's reward (above 0 = a bonus)", fontsize=11, loc="left")
style_lines = [plt.Line2D([], [], color="#444444", linewidth=1.4, label="steps that change nothing"),
               plt.Line2D([], [], color="#444444", linewidth=1.4, linestyle=(0, (4, 3)), label="steps that change the state")]
penalty_axis.legend(handles=style_lines, frameon=False, fontsize=9.5, loc="lower left")
penalty_axis.axhline(0, color="#555555", linewidth=0.8)
penalty_axis.axhline(-1, color="#555555", linewidth=0.8, linestyle=":")
q_axis.set_ylabel("Mean Q(s, a) of the actor's training batch")
q_axis.set_title("The actor's Q-values (the return without penalty is at most 1)", fontsize=11, loc="left")
legend_lines = [plt.Line2D([], [], color=COLOURS[version], linewidth=2, label=version) for version in runs_of_version]
goal_axis.legend(handles=legend_lines, frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(0.2 * total_timesteps, 0.45), bbox_transform=goal_axis.transData)
figure.suptitle(f"{env_id}, fixed layout, 3 seeds: penalty = -score (no sigmoid) against penalty = -sigmoid(score); layer normalisation in both", fontsize=12, x=0.01, ha="left")
figure.tight_layout(rect=(0, 0, 1, 0.95))
figure.savefig(output_dir / f"no_sigmoid_{env_id}.png", dpi=130)
print("saved", output_dir / f"no_sigmoid_{env_id}.png")
