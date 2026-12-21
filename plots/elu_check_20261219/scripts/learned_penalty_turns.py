# One line per turn of 5,000 steps for one learned-penalty run: who trains, goal rate, penalties, Q-values.
# usage: python learned_penalty_turns.py <run folder> <first step> <last step>
import csv
import sys
from pathlib import Path

import numpy as np

run_dir, first_step, last_step = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
episodes = list(csv.DictReader(open(run_dir / "episodes.csv", newline="", encoding="utf-8")))
metrics = list(csv.DictReader(open(run_dir / "metrics.csv", newline="", encoding="utf-8")))
for turn_start in range(first_step, last_step, 5000):
    in_turn = [row for row in episodes if turn_start <= float(row["global_step"]) < turn_start + 5000]
    metric_rows = [row for row in metrics if turn_start <= float(row["global_step"]) < turn_start + 5000]

    def turn_mean(column):
        values = [float(row[column]) for row in metric_rows if row[column] not in ("", "nan")]
        return np.mean(values) if values else float("nan")

    if turn_start < 50_000:
        who = "warm-up"
    elif turn_start >= 150_000:
        who = "actor alone"
    else:
        who = "penalty net" if ((turn_start - 50_000) // 5000) % 2 == 0 else "actor"
    goal_rate = np.mean([float(row["goal_reached"]) for row in in_turn]) if in_turn else float("nan")
    print(f"{turn_start:7d} {who:11} goal {goal_rate:5.2f} ({len(in_turn):3d} ep) | actor maxQ {turn_mean('max_q'):7.3f} meanQ {turn_mean('q_value'):7.3f} | critic goal {turn_mean('critic_goal_rate'):5.2f} |"
          f" penalty size: greedy {turn_mean('penalty_greedy'):5.3f} stuck {turn_mean('penalty_stuck'):5.3f} move {turn_mean('penalty_move'):5.3f} | reward penalty per step {turn_mean('mean_penalty'):6.3f}")
