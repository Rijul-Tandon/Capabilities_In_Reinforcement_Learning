"""The learned-penalty agent with a sigmoid on each action's score against the softmax over the actions of a state:
the penalty size the trained network gives each action (left, right, forward, pickup, toggle), split by whether the
action changes the state, and how often the actor reaches the goal.
Run: python sigmoid_penalty_analysis.py <softmax runs folder> <sigmoid runs folder> <folder of dqn_common.py> <plots folder> <env id>"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

softmax_runs_folder = Path(sys.argv[1])
sigmoid_runs_folder = Path(sys.argv[2])
sys.path.insert(0, sys.argv[3])
plots_dir = Path(sys.argv[4])
env_id = sys.argv[5]
plots_dir.mkdir(parents=True, exist_ok=True)

import dqn_common

# version -> (folder of its runs, legend label, colour)
VERSIONS = {"softmax": (softmax_runs_folder, "softmax over the actions of a state (before)", "#6b7280"),
            "sigmoid": (sigmoid_runs_folder, "sigmoid of each action's score (new)", "#257de0")}
STEP_BIN = 10_000                   # episodes grouped by the step they ended at

figure, (action_axis, goal_axis) = plt.subplots(1, 2, figsize=(15, 5.6))
summary_rows = []
for version_number, (version, (runs_folder, version_label, color)) in enumerate(VERSIONS.items()):
    run_dirs = [run_dir for run_dir in sorted((runs_folder / "results").glob(f"{env_id}__ddqn_learned_penalty__*"))
                if (run_dir / "penalty_net.pt").exists()]
    if not run_dirs:
        continue
    sizes_per_seed, goal_curves = [], []            # one row per seed
    for run_dir in run_dirs:
        with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        seed = int(config["seed"])
        total_timesteps = int(config["total_timesteps"])

        # ---- the trained penalty network on every state the two agents visited ----
        env = dqn_common.make_env(env_id, seed, config["action_set"])
        num_actions = env.action_space.n
        observation_dim = env.observation_space.shape[0]
        env.close()
        names = dqn_common.action_names(env_id, config["action_set"], num_actions)
        table = dqn_common.TransitionTable.load(run_dir / "transition_table.npz", num_actions)
        penalty_net = dqn_common.TransitionPenaltyNetwork(observation_dim, num_actions, int(config["hidden_size"]))
        penalty_net.load_state_dict(torch.load(run_dir / "penalty_net.pt", map_location="cpu"))
        # the distinct states of the table, as one batch: (states, observation_dim)
        state_bytes = sorted({observation_bytes for observation_bytes, _ in table.next_observation_of})
        states = np.array([np.frombuffer(observation_bytes, dtype=np.float32) for observation_bytes in state_bytes])
        next_states, known = table.next_observations(states)                # (states, num_actions, observation_dim), (states, num_actions)
        with torch.no_grad():
            scores = dqn_common.scores_of_all_actions(penalty_net, torch.tensor(states), torch.tensor(next_states))     # (states, num_actions)
            known_tensor = torch.tensor(known)
            if version == "softmax":
                # the rule these runs were trained with: softmax over the known actions, times the known share k / n
                shares = torch.softmax(scores.masked_fill(~known_tensor, float("-inf")), dim=1)
                sizes = (shares * known_tensor.float().mean(dim=1, keepdim=True)).numpy()
            else:
                # the trainer's own rule (the sigmoid): penalty = PENALTY * size
                sizes = (dqn_common.penalties_of_all_actions(penalty_net, torch.tensor(states), torch.tensor(next_states), known_tensor) / dqn_common.PENALTY).numpy()
        scores = scores.numpy()
        # True where the action changes nothing in that state (s'_a = s)
        unchanged = (next_states == states[:, None, :]).all(axis=2) & known
        # only states in which every action has been tried (as in the softmax analysis, where the sizes then sum to 1)
        complete = known.all(axis=1)
        mean_size_per_action = sizes[complete].mean(axis=0)                 # (num_actions,)
        sizes_per_seed.append(mean_size_per_action)

        # ---- the actor over training ----
        with open(run_dir / "episodes.csv", "r", encoding="utf-8") as episode_file:
            episodes = list(csv.DictReader(episode_file))
        episode_steps = np.array([int(row["global_step"]) for row in episodes])
        goal_reached = np.array([float(row["goal_reached"]) for row in episodes])
        episode_lengths = np.array([float(row["episodic_length"]) for row in episodes])
        goal_curve = []
        for bin_start in np.arange(0, total_timesteps, STEP_BIN):
            in_bin = (episode_steps >= bin_start) & (episode_steps < bin_start + STEP_BIN)
            goal_curve.append(goal_reached[in_bin].mean() if in_bin.any() else np.nan)
        goal_curves.append(goal_curve)
        in_turns = (episode_steps >= 0.25 * total_timesteps) & (episode_steps < 0.75 * total_timesteps)
        in_final_quarter = episode_steps >= 0.75 * total_timesteps
        with open(run_dir / "metrics.csv", "r", encoding="utf-8") as metrics_file:
            last_metrics = list(csv.DictReader(metrics_file))[-1]

        summary_row = {"version": version, "seed": seed, "states_with_all_actions_tried": int(complete.sum()),
                       "goal_rate_in_the_turns": float(goal_reached[in_turns].mean()),
                       "goal_rate_final_quarter": float(goal_reached[in_final_quarter].mean()),
                       "steps_per_episode_final_quarter": float(episode_lengths[in_final_quarter].mean()),
                       "stuck_rate_at_the_end": float(last_metrics["stuck_rate"]),
                       "size_of_greedy_steps_at_the_end": float(last_metrics["penalty_greedy"]),
                       "sum_of_sizes_per_state": float(sizes[complete].sum(axis=1).mean()),
                       "lowest_score": float(scores[known].min()), "highest_score": float(scores[known].max()),
                       "size_where_nothing_changes": float(sizes[complete][unchanged[complete]].mean()),
                       "size_where_something_changes": float(sizes[complete][~unchanged[complete]].mean())}
        for action, name in enumerate(names):
            summary_row[f"mean_size_{name}"] = float(mean_size_per_action[action])
        # per action: its mean size where it changes nothing, and where it changes something
        for action, name in enumerate(names):
            nothing = complete & unchanged[:, action]
            something = complete & ~unchanged[:, action]
            summary_row[f"{name}_changes_nothing_states"] = int(nothing.sum())
            summary_row[f"{name}_changes_nothing_size"] = float(sizes[nothing, action].mean()) if nothing.any() else float("nan")
            summary_row[f"{name}_changes_something_states"] = int(something.sum())
            summary_row[f"{name}_changes_something_size"] = float(sizes[something, action].mean()) if something.any() else float("nan")
        summary_rows.append(summary_row)

    # ---- left panel: one group of bars per action, one bar per version; dots = the seeds ----
    sizes_per_seed = np.array(sizes_per_seed)                               # (seeds, num_actions)
    bar_width = 0.38
    bar_positions = np.arange(num_actions) + (version_number - 0.5) * bar_width
    action_axis.bar(bar_positions, sizes_per_seed.mean(axis=0), width=bar_width - 0.03, color=color, label=f"{version_label}: mean of {len(run_dirs)} seeds (dots: each seed)")
    for seed_sizes in sizes_per_seed:
        action_axis.scatter(bar_positions, seed_sizes, color="white", edgecolor="#111111", s=22, zorder=3, linewidth=0.8)
    # the mean is written above the highest seed dot of its bar, so that it does not cover a dot
    for position, value, highest_seed in zip(bar_positions, sizes_per_seed.mean(axis=0), sizes_per_seed.max(axis=0)):
        action_axis.text(position, highest_seed + 0.012, f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    # ---- right panel: the actor's goal rate, one line per seed ----
    # no mean line: with three seeds a mean of 1, 1 and 0 would describe none of the runs
    bin_centres = np.arange(0, total_timesteps, STEP_BIN) + STEP_BIN / 2
    for seed_number, seed_curve in enumerate(goal_curves):
        goal_axis.plot(bin_centres, seed_curve, color=color, linewidth=1.8, alpha=0.85,
                       label=f"{version}: one line per seed" if seed_number == 0 else None)      # short label: the legend must fit beside the lines
        # a seed that ends below one half is named at the end of its line
        if seed_curve[-1] < 0.5:
            seed = json.load(open(run_dirs[seed_number] / "config.json", encoding="utf-8"))["seed"]
            goal_axis.text(bin_centres[-1], seed_curve[-1] + 0.03, f"{version}, seed {seed}: the actor stands still", ha="right", va="bottom", fontsize=9)

environment_name = env_id.replace("MiniGrid-", "").replace("-v0", "")
action_axis.set_xticks(np.arange(num_actions))
action_axis.set_xticklabels(names)
action_axis.set_ylabel("Mean penalty size over the states (0 = free, 1 = full penalty)")
action_axis.set_title(f"{environment_name}: penalty size the trained network gives each action", fontsize=11, loc="left")
action_axis.set_ylim(0, 1.2)                                   # room above the highest dot for its label and for the legend
action_axis.grid(axis="y", alpha=0.25)
action_axis.legend(fontsize=9, frameon=False, loc="upper left")
goal_axis.set_title(f"{environment_name}: the actor reaches the goal", fontsize=11, loc="left")
goal_axis.set_xlabel(f"Training step (episodes grouped in bins of {STEP_BIN:,} steps)")
goal_axis.set_ylabel("Share of episodes that reach the goal")
goal_axis.set_ylim(-0.03, 1.03)
goal_axis.grid(alpha=0.25)
goal_axis.axvspan(0.25 * total_timesteps, 0.75 * total_timesteps, color="#000000", alpha=0.04, linewidth=0)   # the turns of the penalty network and the actor
goal_axis.legend(fontsize=9, frameon=False, loc="center right")
figure.suptitle("Learned penalty: a sigmoid on each action's score against the softmax over the actions of a state (step reward 0)", fontsize=13)
figure.tight_layout()
figure.savefig(plots_dir / "sigmoid_vs_softmax.png", dpi=150)
plt.close(figure)

with open(plots_dir / "sigmoid_vs_softmax.csv", "w", newline="", encoding="utf-8") as summary_file:
    writer = csv.DictWriter(summary_file, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)
for row in summary_rows:
    print(" | ".join(f"{key} {value:.3f}" if isinstance(value, float) else f"{key} {value}" for key, value in row.items()))
    print()
