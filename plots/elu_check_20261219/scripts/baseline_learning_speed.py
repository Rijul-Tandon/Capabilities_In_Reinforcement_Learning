# Learning speed of the baseline, ELU against ReLU: goal rate in tenths of training, the step at which the goal rate
# of the last 100 episodes first reaches 0.95, and the step from which it stays at 0.95 or above until the end.
# usage: python baseline_learning_speed.py <scratchpad folder>
import csv
import sys
from pathlib import Path

import numpy as np

scratch = Path(sys.argv[1])
RUN_GROUPS = [
    ("DoorKey 6x6", "relu", scratch / "step_reward/no_step_penalty", "MiniGrid-DoorKey-6x6-v0", 200_000),
    ("DoorKey 6x6", "elu", scratch / "elu/doorkey_6x6/elu", "MiniGrid-DoorKey-6x6-v0", 200_000),
    ("DoorKey 8x8", "relu", scratch / "elu/doorkey_8x8/relu", "MiniGrid-DoorKey-8x8-v0", 500_000),
    ("DoorKey 8x8", "elu", scratch / "elu/doorkey_8x8/elu", "MiniGrid-DoorKey-8x8-v0", 500_000),
]
for label, activation, run_parent, env_id, total_timesteps in RUN_GROUPS:
    for seed in (1, 2, 3):
        run_dir = sorted((run_parent / "results").glob(f"{env_id}__ddqn_baseline__{seed}__*"))[-1]
        episodes = list(csv.DictReader(open(run_dir / "episodes.csv", newline="", encoding="utf-8")))
        steps = np.array([float(row["global_step"]) for row in episodes])
        reached = np.array([float(row["goal_reached"]) for row in episodes])
        window_rates = []
        for window_start in range(0, total_timesteps, total_timesteps // 10):
            in_window = (steps >= window_start) & (steps < window_start + total_timesteps // 10)
            window_rates.append(f"{reached[in_window].mean():4.2f}" if in_window.any() else " nan")
        # rolling goal rate of the last 100 episodes; the step after which it never drops below 0.95 again
        rolling = np.array([reached[max(0, index - 99):index + 1].mean() for index in range(len(reached))])
        below = np.where(rolling < 0.95)[0]
        solved_from = steps[below[-1] + 1] if len(below) and below[-1] + 1 < len(steps) else (steps[0] if not len(below) else float("nan"))
        reached_095 = np.where((rolling >= 0.95) & (np.arange(len(rolling)) >= 99))[0]      # only once 100 episodes exist
        first_reached = steps[reached_095[0]] if len(reached_095) else float("nan")
        print(f"{label} {activation:5} seed {seed}: tenths of training {' '.join(window_rates)} | first reaches 0.95 at step {first_reached:7.0f} |"
              f" stays >= 0.95 from step {solved_from:7.0f} | episodes {len(episodes)}")
