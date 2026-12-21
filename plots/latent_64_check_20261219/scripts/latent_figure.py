# Figure of the 64-unit first layer check: the share of each layer's units that are active at the end of training
# (top), and the goal rate over training of the baseline and of the learned-penalty actor (bottom), one dot / line
# per seed.
# usage: python latent_figure.py <scratchpad folder> <csv written by latent_analysis.py> <output png>
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

scratch, units_csv_path, output_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
# The reference (the layers used until 2026-12-19) in grey; the new layers in the first three colours of the dataviz
# palette, which are told apart in every pairing, also with a colour-vision deficiency.
COLOURS = {"256-256": "#7a7a7a", "64-256": "#257de0", "64-256 + extra layer": "#f47230", "64-256, layer norm": "#00b894"}
LEGEND_LABELS = {"256-256": "256 → 256 (until now)", "64-256": "64 → 256 (new)",
                 "64-256 + extra layer": "64 → 256 → + 256 (new, large grids)", "64-256, layer norm": "64 → 256, layer norm in both (tried)"}
LAYER_MARKERS = {1: "o", 2: "s", 3: "^"}              # first, second, third hidden layer
LAYER_NAMES = {1: "first layer", 2: "second layer", 3: "third layer"}

figure = plt.figure(figsize=(15, 9))
grid = figure.add_gridspec(2, 3, hspace=0.42, wspace=0.2, left=0.055, right=0.975, top=0.9, bottom=0.07)
units_axis = figure.add_subplot(grid[0, :])
curve_axes = [figure.add_subplot(grid[1, column]) for column in range(3)]

# ---- top: share of the units of each layer whose input is above 0 in at least one state ----
unit_rows = list(csv.DictReader(open(units_csv_path, newline="", encoding="utf-8")))
# (label under the axis, value of the "runs" column, value of the "network" column)
UNIT_GROUPS = [("DoorKey 6x6 baseline", "DoorKey 6x6 baseline", "q_net"),
               ("DoorKey 8x8 baseline", "DoorKey 8x8 baseline", "q_net"),
               ("DoorKey 6x6 learned penalty: actor", "DoorKey 6x6 learned penalty", "q_net"),
               ("DoorKey 6x6 learned penalty: critic", "DoorKey 6x6 learned penalty", "critic_net")]
position = 0.0
group_centres = []
for group_label, runs_value, network_value in UNIT_GROUPS:
    group_start = position
    for layers in COLOURS:
        rows_here = [row for row in unit_rows if row["runs"] == runs_value and row["network"] == network_value and row["layers"] == layers]
        if not rows_here:
            continue
        for layer_number in (1, 2, 3):
            if rows_here[0][f"layer{layer_number}_units"] == "":
                continue
            units = int(rows_here[0][f"layer{layer_number}_units"])
            active = np.array([int(row[f"layer{layer_number}_active_units"]) for row in rows_here])
            units_axis.scatter([position] * len(active), 100 * active / units, s=46, zorder=3, linewidth=1.5, marker=LAYER_MARKERS[layer_number],
                               edgecolor=COLOURS[layers], color=COLOURS[layers] if layer_number == 1 else "white")
            # the mean count of active units and the size of the layer
            units_axis.text(position, 100 * active.max() / units + 4, f"{active.mean():.0f}/{units}", ha="center", va="bottom", fontsize=8, color="#222222")
            position += 1.0
        position += 0.5                 # gap between two networks
    group_centres.append((group_start + position - 1.5) / 2)
    position += 1.2                     # gap between two groups of runs
units_axis.set_xticks(group_centres)
units_axis.set_xticklabels([group[0] for group in UNIT_GROUPS], fontsize=10)
units_axis.set_xlim(-1.0, position - 1.4)
units_axis.set_ylim(0, 118)
units_axis.set_yticks([0, 25, 50, 75, 100])
units_axis.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
units_axis.set_ylabel("share of the layer's units")
units_axis.set_title("Units whose input is above 0 in at least one state, at the end of training (one mark per seed; above: mean count / units of the layer)", fontsize=11, loc="left")
colour_marks = [plt.Line2D([], [], marker="o", linestyle="", markersize=7.5, markeredgewidth=1.5, color=COLOURS[layers], label=LEGEND_LABELS[layers]) for layers in COLOURS]
layer_marks = [plt.Line2D([], [], marker=LAYER_MARKERS[n], linestyle="", markersize=7.5, markeredgewidth=1.5, markeredgecolor="#333333",
                          markerfacecolor="#333333" if n == 1 else "white", label=LAYER_NAMES[n]) for n in (1, 2, 3)]
units_axis.legend(handles=colour_marks + layer_marks, frameon=False, fontsize=9, loc="lower left", ncol=7, columnspacing=1.2, handletextpad=0.3)

# ---- bottom: goal rate over training ----
# (title, environment, experiment, total timesteps, {layers: folder that holds results/})
CURVE_PANELS = [
    ("Baseline, DoorKey 6x6", "MiniGrid-DoorKey-6x6-v0", "ddqn_baseline", 200_000,
     {"256-256": scratch / "step_reward/no_step_penalty", "64-256": scratch / "latent/baseline_6x6/latent"}),
    ("Baseline, DoorKey 8x8", "MiniGrid-DoorKey-8x8-v0", "ddqn_baseline", 500_000,
     {"256-256": scratch / "elu/doorkey_8x8/relu", "64-256": scratch / "latent/baseline_8x8/latent",
      "64-256 + extra layer": scratch / "latent/baseline_8x8/extra_layer", "64-256, layer norm": scratch / "latent/baseline_8x8/layer_norm"}),
    ("Learned-penalty actor, DoorKey 6x6", "MiniGrid-DoorKey-6x6-v0", "ddqn_learned_penalty", 200_000,
     {"256-256": scratch / "layer_norm/sigmoid_layer_norm", "64-256": scratch / "latent/learned_penalty_6x6/latent"}),
]
for axis, (title, env_id, exp_name, total_timesteps, run_parents) in zip(curve_axes, CURVE_PANELS):
    window = total_timesteps // 40                          # goal rate of the episodes that ended in each 2.5 % of training
    for layers, run_parent in run_parents.items():
        for seed in (1, 2, 3):
            run_dirs = sorted((run_parent / "results").glob(f"{env_id}__{exp_name}__{seed}__*"))
            if not run_dirs:
                continue
            episodes = list(csv.DictReader(open(run_dirs[-1] / "episodes.csv", newline="", encoding="utf-8")))
            steps = np.array([float(row["global_step"]) for row in episodes])
            reached = np.array([float(row["goal_reached"]) for row in episodes])
            window_ends, window_rates = [], []
            for window_start in range(0, total_timesteps, window):
                in_window = (steps >= window_start) & (steps < window_start + window)
                if in_window.any():
                    window_ends.append(window_start + window)
                    window_rates.append(reached[in_window].mean())
            axis.plot(window_ends, window_rates, color=COLOURS[layers], linewidth=1.8, alpha=0.9, zorder=2 if layers == "256-256" else 3)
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
    legend_lines = [plt.Line2D([], [], color=COLOURS[layers], linewidth=2.2, label=LEGEND_LABELS[layers]) for layers in run_parents]
    axis.legend(handles=legend_lines, frameon=False, fontsize=9, loc="lower right")
curve_axes[0].set_ylabel("share of episodes that reach the goal")

for axis in [units_axis] + curve_axes:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#000000", alpha=0.08, linewidth=0.8)
    axis.set_axisbelow(True)
figure.suptitle("A first layer of 64 units (the latent of the state) in every network: fixed layout, seeds 1 to 3, same hyperparameters", fontsize=13, x=0.055, ha="left")
figure.savefig(output_path, dpi=130)
print("written", output_path)
