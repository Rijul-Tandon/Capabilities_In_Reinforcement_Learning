"""Snapshot of the learned penalty from the middle of training, for one seed of one environment (MiniGrid or MinAtar):
a few states of one episode of the actor, each drawn as a picture of the grid, with the penalty size of every action in
that state beside it (MinAtar: and the raw score it comes from).  Reads penalty_snapshot.npz."""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

STATES_DRAWN = 8                    # states of the recorded episode that are drawn, spread evenly over the recorded steps
STATES_PER_ROW = 4
TAKEN_COLOR = "#1f77b4"             # bar of the action the actor took in the state
OTHER_COLOR = "#f4a582"             # bars of the other actions
# MinAtar: colour (red, green, blue) of each observation channel in the picture of a state; a cell without any object is white
CHANNEL_COLORS = [(31, 119, 180), (214, 39, 40), (255, 187, 120), (44, 160, 44), (148, 103, 189), (140, 86, 75),
                  (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--env-id", required=True)      # e.g. MiniGrid-DoorKey-8x8-v0 or minatar_breakout
    parser.add_argument("--plots-dir", default="plots/learned_penalty")
    args = parser.parse_args()

    # ---- the run to draw: the learned-penalty run of the lowest seed (its latest run, if that seed ran twice) ----
    # run folders are named <env_id>__<agent>__<seed>__<unix time of the start>
    snapshot_runs = []
    for run_dir in Path(args.results_dir).glob(f"{args.env_id}__ddqn_learned_penalty__*"):
        if (run_dir / "penalty_snapshot.npz").exists():
            seed, start_time = run_dir.name.split("__")[2:4]
            snapshot_runs.append((int(seed), -int(start_time), run_dir))    # minus: the smallest tuple is the latest run of the lowest seed
    if not snapshot_runs:
        print(f"No penalty_snapshot.npz of {args.env_id} in {args.results_dir}")
        return
    seed, _, run_dir = min(snapshot_runs)

    # ---- the snapshot: one row per recorded step, one column per action ----
    snapshot = np.load(run_dir / "penalty_snapshot.npz")
    actions = snapshot["actions"]               # (steps,): the action the actor took
    greedy = snapshot["greedy"]                 # (steps,): False where that action was a random one
    known = snapshot["known"]                   # (steps, num_actions): False where s'_a was not known yet (MiniGrid only)
    raw_scores = snapshot["raw_scores"]         # (steps, num_actions): the penalty network's scores
    penalty_sizes = snapshot["penalty_sizes"]   # (steps, num_actions): the penalty sizes: the scores, with 0 for an unknown s'_a
    action_names = snapshot["action_names"]
    if len(actions) == 0:
        print(f"The snapshot of {run_dir} is empty (no episode started in the second half of training)")
        return
    num_steps, num_actions = known.shape

    # ---- a picture of every recorded state ----
    channel_names = []
    if "frames" in snapshot.files:
        state_images = snapshot["frames"]       # MiniGrid: (steps, height, width, 3), drawn by the environment itself
    else:
        # MinAtar: the observation is (channels, 10, 10) of 0 / 1; every channel gets its colour, a later channel
        # is painted over an earlier one in the same cell
        observations = snapshot["observations"]                                     # (steps, channels, 10, 10)
        channel_names = list(snapshot["channel_names"])
        state_images = np.full((num_steps, 10, 10, 3), 255, dtype=np.uint8)         # white
        for channel in range(observations.shape[1]):
            state_images[observations[:, channel] == 1] = CHANNEL_COLORS[channel]

    # ---- the steps that are drawn ----
    # A state the actor was in more than once (e.g. it stood still) is drawn once, at its first step.  Two steps are
    # the same state when their pictures are equal.
    first_steps = [step for step in range(num_steps)
                   if not any(np.array_equal(state_images[step], state_images[earlier_step]) for earlier_step in range(step))]
    # STATES_DRAWN of these, spread evenly from the first to the last one
    chosen = np.unique(np.linspace(0, len(first_steps) - 1, min(STATES_DRAWN, len(first_steps))).round().astype(int))
    drawn_steps = [first_steps[position] for position in chosen]
    num_rows = int(np.ceil(len(drawn_steps) / STATES_PER_ROW))
    # per state two panels, one above the other: the picture (3 parts of the height) and the bars (2 parts)
    figure, axes = plt.subplots(2 * num_rows, STATES_PER_ROW, figsize=(4.6 * STATES_PER_ROW, 6.2 * num_rows),
                                gridspec_kw={"height_ratios": [3, 2] * num_rows}, squeeze=False)
    for axis in axes.flat:
        axis.axis("off")                        # switched on again for the panels that are used
    for panel_number, step in enumerate(drawn_steps):
        row, column = divmod(panel_number, STATES_PER_ROW)
        image_axis, bar_axis = axes[2 * row, column], axes[2 * row + 1, column]

        image_axis.axis("on")
        image_axis.imshow(state_images[step], interpolation="nearest")
        image_axis.set_xticks([])
        image_axis.set_yticks([])
        image_axis.set_title(f"step {step + 1} of the episode: actor takes '{action_names[actions[step]]}'"
                             + ("" if greedy[step] else " (random)"), fontsize=10)

        bar_axis.axis("on")
        # an action whose next state was not known yet has no penalty: no bar
        bar_lengths = np.where(known[step], penalty_sizes[step], 0.0)
        bar_colors = [TAKEN_COLOR if action == actions[step] else OTHER_COLOR for action in range(num_actions)]
        bar_axis.barh(range(num_actions), bar_lengths, color=bar_colors)
        for action in range(num_actions):
            if known[step, action] and np.isclose(penalty_sizes[step, action], raw_scores[step, action]):
                # MiniGrid: the score is the penalty size itself (no sigmoid), so one number is enough
                label = f"{penalty_sizes[step, action]:.2f}"
            elif known[step, action]:
                # MinAtar: the size is the sigmoid of the raw score
                label = f"{penalty_sizes[step, action]:.2f}   (raw {raw_scores[step, action]:+.3f})"
            else:
                label = "not tried yet"
            # the taken action is also marked in the text, because its bar is often too short to see (penalty 0)
            taken = action == actions[step]
            # the number starts right of the bar, or right of 0 for a size below 0 (MiniGrid: a score can be slightly negative)
            bar_axis.text(max(bar_lengths[action], 0.0) + 0.03, action, label + ("   <- taken" if taken else ""), va="center", fontsize=8,
                          color=TAKEN_COLOR if taken else "black", fontweight="bold" if taken else "normal")
        bar_axis.set_yticks(range(num_actions))
        bar_axis.set_yticklabels(action_names, fontsize=9)
        bar_axis.invert_yaxis()                 # first action on top
        bar_axis.set_xlim(0, 1.75)              # the bars end at 1; the rest is room for the numbers
        bar_axis.set_xticks([0, 0.5, 1])
        bar_axis.set_xlabel("penalty size (0 = none, 1 = the full penalty of -1)", fontsize=8)

    figure.suptitle(f"{args.env_id}, seed {seed}: the learned penalty in the middle of training\n"
                    f"Under each state: the penalty size of every action.  "
                    f"Blue = the action the actor took.", fontsize=11)
    figure.tight_layout(rect=(0, 0.05, 1, 1))       # the bottom 5 % of the figure is kept free for the legend below
    if channel_names:
        # MinAtar: which colour in the pictures of the state is which object of the game
        legend_patches = [plt.Rectangle((0, 0), 1, 1, color=np.array(CHANNEL_COLORS[channel]) / 255, label=name)
                          for channel, name in enumerate(channel_names)]
        figure.legend(handles=legend_patches, loc="lower center", ncol=len(legend_patches), fontsize=9, title="objects in the pictures of the state")

    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    output_path = plots_dir / f"{args.env_id}_penalty_snapshot_seed{seed}.png"
    figure.savefig(output_path, dpi=130)
    plt.close(figure)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
