# Figure of the ELU check: hidden units in use at the end of training (top), and the goal rate over training of the
# baseline and of the learned-penalty actor (bottom), ELU against ReLU, one dot / line per seed.
# usage: python elu_figure.py <scratchpad folder> <units csv written by elu_analysis.py> <output png>
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

scratch, units_csv_path, output_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
COLOURS = {"relu": "#257de0", "elu": "#d9730d"}             # checked with the dataviz palette validator
LABELS = {"relu": "ReLU", "elu": "ELU"}
HIDDEN_SIZE = 256

figure = plt.figure(figsize=(14, 8.6))
grid = figure.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.22, left=0.06, right=0.985, top=0.9, bottom=0.075)
units_axis = figure.add_subplot(grid[0, :])
curve_axes = [figure.add_subplot(grid[1, column]) for column in range(3)]

# ---- top: units whose input is above 0 in at least one state of the layout ----
unit_rows = list(csv.DictReader(open(units_csv_path, newline="", encoding="utf-8")))
# (label under the axis, value of the "runs" column, value of the "network" column)
UNIT_GROUPS = [("DoorKey 6x6\nbaseline", "DoorKey 6x6 baseline", "q_net"),
               ("DoorKey 8x8\nbaseline", "DoorKey 8x8 baseline", "q_net"),
               ("DoorKey 6x6 learned penalty\nactor", "DoorKey 6x6 learned penalty", "q_net"),
               ("DoorKey 6x6 learned penalty\ncritic", "DoorKey 6x6 learned penalty", "critic_net")]
# position of each (activation, layer) inside a group, in units of the group spacing
OFFSETS = {("relu", 1): -0.27, ("relu", 2): -0.09, ("elu", 1): 0.09, ("elu", 2): 0.27}
for group_number, (group_label, runs_value, network_value) in enumerate(UNIT_GROUPS):
    for (activation, layer_number), offset in OFFSETS.items():
        counts = [int(row[f"layer{layer_number}_active_units"]) for row in unit_rows
                  if row["runs"] == runs_value and row["network"] == network_value and row["activation"] == activation]
        position = group_number + offset
        # first hidden layer: filled dots; second hidden layer: hollow dots
        units_axis.scatter([position] * len(counts), counts, s=52, zorder=3, linewidth=1.6, edgecolor=COLOURS[activation],
                           color=COLOURS[activation] if layer_number == 1 else "white")
        units_axis.text(position, max(counts) + 9, f"{np.mean(counts):.0f}", ha="center", va="bottom", fontsize=9, color="#222222")
# the same count for networks that were not trained (first layer, both grid sizes, 3 seeds)
untrained = [int(row["layer1_active_units"]) for row in unit_rows if row["network"] == "untrained"]
units_axis.axhspan(min(untrained), max(untrained), color="#000000", alpha=0.08, linewidth=0)
units_axis.text(1.5, max(untrained) + 4, f"grey band = first layer before training: {min(untrained)} to {max(untrained)}", ha="center", va="bottom", fontsize=9, color="#444444")
# the learned-penalty actor of seed 2 with ELU never reached the goal at the end: name its two dots
failed_row = [row for row in unit_rows if row["runs"] == "DoorKey 6x6 learned penalty" and row["network"] == "q_net"
              and row["activation"] == "elu" and row["seed"] == "2"][0]
failed_height = (int(failed_row["layer1_active_units"]) + int(failed_row["layer2_active_units"])) / 2
units_axis.text(2 + OFFSETS[("elu", 2)] + 0.06, failed_height, "seed 2: the run\nthat failed", ha="left", va="center", fontsize=9, color="#444444")
units_axis.axhline(HIDDEN_SIZE, color="#555555", linewidth=0.8, linestyle=":")
units_axis.text(-0.47, HIDDEN_SIZE - 5, "all 256 units", ha="left", va="top", fontsize=9, color="#444444")
units_axis.set_xticks(range(len(UNIT_GROUPS)))
units_axis.set_xticklabels([group[0] for group in UNIT_GROUPS], fontsize=10)
units_axis.set_xlim(-0.5, 3.5)
units_axis.set_ylim(0, 285)
units_axis.set_yticks([0, 64, 128, 192, 256])
units_axis.set_ylabel("units of 256")
units_axis.set_title("Hidden units whose input is above 0 in at least one state, at the end of training (one dot per seed, mean above)", fontsize=11, loc="left")
legend_marks = [plt.Line2D([], [], marker="o", linestyle="", markersize=7.5, markeredgewidth=1.6, markeredgecolor=COLOURS[activation],
                           markerfacecolor=COLOURS[activation] if layer_number == 1 else "white",
                           label=f"{LABELS[activation]}, {'first' if layer_number == 1 else 'second'} hidden layer")
                for (activation, layer_number) in OFFSETS]
units_axis.legend(handles=legend_marks, frameon=False, fontsize=9.5, loc="lower left", ncol=4, bbox_to_anchor=(0.0, 0.0))

# ---- bottom: goal rate over training ----
# (title, environment, experiment, total timesteps, {activation: folder that holds results/})
CURVE_PANELS = [
    ("Baseline, DoorKey 6x6", "MiniGrid-DoorKey-6x6-v0", "ddqn_baseline", 200_000,
     {"relu": scratch / "step_reward/no_step_penalty", "elu": scratch / "elu/doorkey_6x6/elu"}),
    ("Baseline, DoorKey 8x8", "MiniGrid-DoorKey-8x8-v0", "ddqn_baseline", 500_000,
     {"relu": scratch / "elu/doorkey_8x8/relu", "elu": scratch / "elu/doorkey_8x8/elu"}),
    ("Learned-penalty actor, DoorKey 6x6", "MiniGrid-DoorKey-6x6-v0", "ddqn_learned_penalty", 200_000,
     {"relu": scratch / "layer_norm/sigmoid_layer_norm", "elu": scratch / "elu/learned_penalty_6x6/elu"}),
]
for axis, (title, env_id, exp_name, total_timesteps, run_parents) in zip(curve_axes, CURVE_PANELS):
    window = total_timesteps // 40                          # goal rate of the episodes that ended in each 2.5 % of training
    for activation, run_parent in run_parents.items():
        for seed in (1, 2, 3):
            run_dir = sorted((run_parent / "results").glob(f"{env_id}__{exp_name}__{seed}__*"))[-1]
            episodes = list(csv.DictReader(open(run_dir / "episodes.csv", newline="", encoding="utf-8")))
            steps = np.array([float(row["global_step"]) for row in episodes])
            reached = np.array([float(row["goal_reached"]) for row in episodes])
            window_ends, window_rates = [], []
            for window_start in range(0, total_timesteps, window):
                in_window = (steps >= window_start) & (steps < window_start + window)
                if in_window.any():
                    window_ends.append(window_start + window)
                    window_rates.append(reached[in_window].mean())
            axis.plot(window_ends, window_rates, color=COLOURS[activation], linewidth=1.8, alpha=0.9)
    if exp_name == "ddqn_learned_penalty":
        # the turns of the penalty network and the actor: 25 % to 75 % of training
        axis.axvspan(0.25 * total_timesteps, 0.75 * total_timesteps, color="#000000", alpha=0.05, linewidth=0)
        axis.text(0.5 * total_timesteps, 0.5, "turns of the penalty\nnetwork and the actor", ha="center", va="center", fontsize=9, color="#444444")
    axis.set_title(title, fontsize=11, loc="left")
    axis.set_xlim(0, total_timesteps)
    axis.set_ylim(-0.03, 1.05)
    axis.set_xticks(np.linspace(0, total_timesteps, 5))
    axis.set_xticklabels([f"{int(step / 1000)}k" for step in np.linspace(0, total_timesteps, 5)])
    axis.set_xlabel("environment steps")
curve_axes[0].set_ylabel("share of episodes that reach the goal")
legend_lines = [plt.Line2D([], [], color=COLOURS[activation], linewidth=2.2, label=LABELS[activation]) for activation in ("relu", "elu")]
curve_axes[0].legend(handles=legend_lines, frameon=False, fontsize=10, loc="lower right")

for axis in [units_axis] + curve_axes:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#000000", alpha=0.08, linewidth=0.8)
    axis.set_axisbelow(True)
figure.suptitle("ELU in place of ReLU in the Q-network: fixed layout, seeds 1 to 3, same hyperparameters", fontsize=13, x=0.06, ha="left")
figure.savefig(output_path, dpi=130)
print("written", output_path)
