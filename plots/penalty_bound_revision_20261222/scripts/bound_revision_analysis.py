# The learned-penalty agent without the sigmoid (2026-12-22): the score is the penalty size, a bound term of the loss
# keeps it in [0, 1] and a revision term keeps the transitions that change nothing at 1.  Per run: how well the actor
# learned, the logged penalty sizes, and the scores of every (state, action) pair of the transition table.
# usage: python bound_revision_analysis.py <repository src folder> <output csv> <output txt> <folder that holds results/> ...
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, sys.argv[1])
import dqn_common       # noqa: E402

csv_path, text_path = sys.argv[2], sys.argv[3]
run_parents = [Path(folder) for folder in sys.argv[4:]]

rows = []
block_lines = []
for run_parent in run_parents:
    for run_dir in sorted((run_parent / "results").glob("*__ddqn_learned_penalty__*")):
        if not (run_dir / "q_net.pt").exists():
            print(f"not finished: {run_dir.name}")
            continue
        config = json.load(open(run_dir / "config.json", encoding="utf-8"))
        total_timesteps = config["total_timesteps"]

        # ---- the actor: goal rate and episode length in the last quarter, first step with a goal rate of 0.95 ----
        episodes = list(csv.DictReader(open(run_dir / "episodes.csv", newline="", encoding="utf-8")))
        steps = np.array([float(row["global_step"]) for row in episodes])
        reached = np.array([float(row["goal_reached"]) for row in episodes])
        lengths = np.array([float(row["episodic_length"]) for row in episodes])
        last_quarter = steps >= 0.75 * total_timesteps
        rolling = np.array([reached[max(0, index - 99):index + 1].mean() for index in range(len(reached))])     # last 100 episodes
        reached_095 = np.where((rolling >= 0.95) & (np.arange(len(rolling)) >= 99))[0]
        first_step_095 = steps[reached_095[0]] if len(reached_095) else float("nan")
        # the lowest goal rate (last 100 episodes) between the end of the warm-up (25%) and the end of training
        lowest_after_warm_up = rolling[steps >= 0.25 * total_timesteps].min()

        # ---- the logged penalty sizes of the last quarter: steps that change nothing / that change the state ----
        all_metrics = list(csv.DictReader(open(run_dir / "metrics.csv", newline="", encoding="utf-8")))
        metrics = [row for row in all_metrics if float(row["global_step"]) >= 0.75 * total_timesteps]
        stuck_rate = float(np.mean([float(row["stuck_rate"]) for row in metrics]))      # share of the actor's steps that change nothing
        penalty_means = {}
        for column in ("penalty_stuck", "penalty_move"):
            values = [float(row[column]) for row in metrics if row[column] not in ("", "nan")]
            penalty_means[column] = float(np.mean(values)) if values else float("nan")

        # ---- the scores of every (state, action) pair of the transition table: after the pre-training and at the end ----
        table = np.load(run_dir / "transition_table.npz")
        observations = torch.tensor(table["observations"])                  # (pairs, observation_dim)
        next_observations = torch.tensor(table["next_observations"])
        # the hidden layer of the penalty network reads 4 latents and the one-hot action
        final_weights = torch.load(run_dir / "penalty_net.pt", map_location="cpu", weights_only=True)
        num_actions = final_weights["hidden_layer.0.weight"].shape[1] - 4 * dqn_common.LATENT_SIZE
        one_hot_actions = F.one_hot(torch.tensor(table["actions"]), num_actions).float()
        changes_nothing = (observations == next_observations).all(dim=1)
        scores = {}
        for name, file_name in (("final", "penalty_net.pt"), ("pretrained", "penalty_net_pretrained.pt")):
            penalty_net = dqn_common.TransitionPenaltyNetwork(observations.shape[1], num_actions, dqn_common.HIDDEN_SIZE)
            penalty_net.load_state_dict(torch.load(run_dir / file_name, map_location="cpu", weights_only=True))
            with torch.no_grad():
                scores[name] = penalty_net(observations, next_observations, one_hot_actions)
        final = scores["final"]
        # how far a score lies outside [0, 1] (0 inside)
        distance_outside = torch.relu(-final) + torch.relu(final - 1.0)

        rows.append({"env_id": config["env_id"], "total_timesteps": total_timesteps, "seed": config["seed"],
                     "goal_rate_last_quarter": round(float(reached[last_quarter].mean()), 3),
                     "steps_per_episode_last_quarter": round(float(lengths[last_quarter].mean()), 1),
                     "first_step_goal_rate_095": first_step_095,
                     "lowest_goal_rate_after_warm_up": round(float(lowest_after_warm_up), 2),
                     "share_of_steps_that_change_nothing_last_quarter": round(stuck_rate, 4),
                     "penalty_size_stuck_last_quarter": round(penalty_means["penalty_stuck"], 3),
                     "penalty_size_move_last_quarter": round(penalty_means["penalty_move"], 3),
                     "table_pairs": len(final),
                     "table_pairs_that_change_nothing": int(changes_nothing.sum()),
                     "pretrained_score_pairs_that_change_nothing": round(float(scores["pretrained"][changes_nothing].mean()), 3),
                     "pretrained_score_pairs_that_change_the_state": round(float(scores["pretrained"][~changes_nothing].mean()), 3),
                     "final_score_pairs_that_change_nothing": round(float(final[changes_nothing].mean()), 3),
                     "lowest_final_score_pairs_that_change_nothing": round(float(final[changes_nothing].min()), 3),
                     "final_score_pairs_that_change_the_state": round(float(final[~changes_nothing].mean()), 3),
                     "share_of_changing_pairs_with_final_score_above_05": round(float((final[~changes_nothing] > 0.5).float().mean()), 3),
                     "lowest_score": round(float(final.min()), 2), "highest_score": round(float(final.max()), 2),
                     "share_of_pairs_outside_0_1_by_more_than_005": round(float((distance_outside > 0.05).float().mean()), 3),
                     "mean_score_change_since_pretraining": round(float((final - scores["pretrained"]).abs().mean()), 3)})

        # ---- the run in blocks of a tenth of training ----
        block_size = total_timesteps // 10
        block_lines.append(f"\n{config['env_id']}, seed {config['seed']}, {total_timesteps} steps: warm-up and pre-training end at step {0.25 * total_timesteps:.0f}, "
                           f"turns of 5,000 steps (penalty network first) until {0.75 * total_timesteps:.0f}")
        block_lines.append("block start   goal rate  steps/episode  stuck rate  size(stuck)  size(move)  penalty loss  critic goal rate")
        for block_start in range(0, total_timesteps, block_size):
            block_episodes = [row for row in episodes if block_start <= float(row["global_step"]) < block_start + block_size]
            block_metrics = [row for row in all_metrics if block_start <= float(row["global_step"]) < block_start + block_size]
            block_means = {}
            for column in ("stuck_rate", "penalty_stuck", "penalty_move", "penalty_loss", "critic_goal_rate"):
                values = [float(row[column]) for row in block_metrics if row[column] not in ("", "nan")]
                block_means[column] = float(np.mean(values)) if values else float("nan")
            goal_rate = np.mean([float(row["goal_reached"]) for row in block_episodes]) if block_episodes else float("nan")
            length = np.mean([float(row["episodic_length"]) for row in block_episodes]) if block_episodes else float("nan")
            block_lines.append(f"{block_start:11d}   {goal_rate:9.3f}  {length:13.1f}  {block_means['stuck_rate']:10.3f}  {block_means['penalty_stuck']:11.3f}  "
                               f"{block_means['penalty_move']:10.3f}  {block_means['penalty_loss']:12.4f}  {block_means['critic_goal_rate']:16.3f}")

with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
with open(text_path, "w", encoding="utf-8") as text_file:
    text_file.write("\n".join(block_lines) + "\n")

print(f"{'environment':30} {'steps':>7} seed {'goal':>6} {'len':>6} {'95% at':>8} {'lowest':>6} {'stuckrate':>9} {'stuck':>6} {'move':>6} | pre-trained: {'nothing':>7} {'change':>7} | final: {'nothing':>7} {'(min)':>6} {'change':>7} {'>0.5':>5} {'scores':>14} {'outside':>7} {'|change|':>8}")
for row in rows:
    print(f"{row['env_id']:30} {row['total_timesteps']:7d} {row['seed']:4d} {row['goal_rate_last_quarter']:6.3f} {row['steps_per_episode_last_quarter']:6.1f} "
          f"{row['first_step_goal_rate_095']:8.0f} {row['lowest_goal_rate_after_warm_up']:6.2f} {row['share_of_steps_that_change_nothing_last_quarter']:9.4f} "
          f"{row['penalty_size_stuck_last_quarter']:6.3f} {row['penalty_size_move_last_quarter']:6.3f} |              "
          f"{row['pretrained_score_pairs_that_change_nothing']:7.3f} {row['pretrained_score_pairs_that_change_the_state']:7.3f} |        "
          f"{row['final_score_pairs_that_change_nothing']:7.3f} {row['lowest_final_score_pairs_that_change_nothing']:6.3f} {row['final_score_pairs_that_change_the_state']:7.3f} "
          f"{row['share_of_changing_pairs_with_final_score_above_05']:5.2f} {row['lowest_score']:6.2f} to {row['highest_score']:<5.2f} "
          f"{row['share_of_pairs_outside_0_1_by_more_than_005']:7.3f} {row['mean_score_change_since_pretraining']:8.3f}")
print("\n".join(block_lines))
print("written", csv_path, text_path)
