"""Draws the networks of every finished learned-penalty run of an environment, two figures per seed: the actor and
the critic, and the penalty network.  For each layer: its weights as a heat map, with the inputs grouped by what they
stand for (direction, key cell, wall cells, ...), and the output of every unit in every state the run visited; a unit
whose output is 0 in all of them is inactive (grey column).  The penalty figure also compares the score of every
(state, action) pair after the pre-training with its score at the end."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # draw straight to files; no window is opened
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from minigrid.core.constants import OBJECT_TO_IDX       # MiniGrid's number of every object type (wall 2, door 4, key 5, ...)

from dqn_common import HIDDEN_SIZE, QNetwork, TransitionPenaltyNetwork, action_names

MAX_ROWS_DRAWN = 1000           # rows of an activity map; a run with more states (or pairs) is drawn with every k-th one
INACTIVE_COLOR = "#b0b0b0"      # the column of a unit that is 0 in every state
MIN_PART_SHARE = 0.07           # least share of a weights map's height that one part of the input gets; a part of 3 inputs would otherwise be a thin line
CHANGES_STATE_COLOR = "#257de0"     # (state, action) pairs whose action changes the state
CHANGES_NOTHING_COLOR = "#f47230"   # pairs whose action changes nothing (s' = s): label 1 of the pre-training
# written under the title of both figures: how to read the blocks of rows of a weights map
STATE_PARTS_NOTE = ("Rows of a weights map = inputs of the layer, grouped by the part of the input they belong to (number of inputs in brackets); "
                    "a small part is drawn taller than its share.\n"
                    "Latent: a cell of the grid gives 3 inputs (object type, colour, state); the cells are grouped by what they hold.")


def draw_layer(figure, weight_cell, activity_cell, title_start, weights, outputs, row_label, input_parts):
    """Draws one layer into two cells of the figure's grid: its weights as a heat map and, below, the output of each of
    its units in every row of `outputs`.  weights: (units, inputs); outputs: (rows, units), after the ReLU.
    input_parts: (name, numbers of its inputs) of every part of the layer's input; each part is drawn as a block of rows.
    Returns which units are active, (units,) bool."""
    num_units, num_inputs = weights.shape
    # a unit is active if its output is above 0 in at least one of the rows
    active = (outputs > 0).any(axis=0)                            # (units,) bool

    # weights: one column per unit of the layer, one row per input, so that a unit is the same column here and in
    # the activity map below.  The rows of each part of the input are a block of their own, stacked from the top.
    # Colour limits: the same on both sides of 0 (white = a weight of 0), at the 99.5th percentile of the sizes, so
    # that a few very large weights do not make all the others look alike.
    weight_limit = np.percentile(np.abs(weights), 99.5)
    # Height of a block: its share of the inputs, but at least MIN_PART_SHARE.  The heights therefore do not show how
    # many inputs a part has; the number behind its name does.
    part_heights = [max(len(input_numbers) / num_inputs, MIN_PART_SHARE) for _, input_numbers in input_parts]
    part_cells = weight_cell.subgridspec(len(input_parts), 1, height_ratios=part_heights, hspace=0.07)
    part_axes = []
    for part_number, (part_name, input_numbers) in enumerate(input_parts):
        part_axis = figure.add_subplot(part_cells[part_number])
        # weights[:, input_numbers].T: (inputs of this part, units)
        weight_image = part_axis.imshow(weights[:, input_numbers].T, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-weight_limit, vmax=weight_limit)
        if len(input_parts) == 1:
            part_axis.set_ylabel(part_name)
        else:
            # the name lies flat, left of its block.  No row numbers: the rows of a block need not be consecutive inputs.
            part_axis.set_ylabel(f"{part_name} ({len(input_numbers)})", rotation=0, ha="right", va="center", fontsize=8)
            part_axis.set_yticks([])
        if part_number < len(input_parts) - 1:
            part_axis.set_xticks([])        # the unit numbers are written once, under the last block
        part_axes.append(part_axis)
    part_axes[0].set_title(f"{title_start}: weights ({num_inputs} inputs, {num_units} units)", fontsize=10, loc="left")
    figure.colorbar(weight_image, ax=part_axes, fraction=0.03, pad=0.015)

    # activity: one row per state (or pair), one column per unit; white = the unit gives 0 in that row
    activity_axis = figure.add_subplot(activity_cell)
    draw_every = max(1, len(outputs) // MAX_ROWS_DRAWN)           # 1 = every row is drawn
    activity_limit = max(np.percentile(outputs, 99.5), 1e-6)      # 1e-6: a layer that is 0 everywhere
    activity_image = activity_axis.imshow(outputs[::draw_every], aspect="auto", interpolation="nearest", cmap="Blues", vmin=0, vmax=activity_limit)
    for unit in np.where(~active)[0]:
        activity_axis.axvspan(unit - 0.5, unit + 0.5, color=INACTIVE_COLOR, linewidth=0)
    activity_axis.set_title(f"{title_start}: outputs, {int(active.sum())} of {num_units} units active", fontsize=10, loc="left")
    activity_axis.set_xlabel("unit of the layer")
    activity_axis.set_ylabel(row_label if draw_every == 1 else f"{row_label} (1 of every {draw_every} drawn)")
    figure.colorbar(activity_image, ax=activity_axis, fraction=0.03, pad=0.015)
    return active


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--plots-dir", type=str, default="plots/network_weights")
    args = parser.parse_args()
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # run folders are named <env_id>__<agent>__<seed>__<unix time of the start>; only a finished run has critic_net.pt
    run_dirs = [run_dir for run_dir in sorted(Path(args.results_dir).glob(f"{args.env_id}__ddqn_learned_penalty__*"))
                if (run_dir / "critic_net.pt").exists()]
    if not run_dirs:
        print(f"[plot_network_weights] no finished learned-penalty run of {args.env_id} in {args.results_dir}")
        return

    for run_dir in run_dirs:
        seed = run_dir.name.split("__")[2]
        with open(run_dir / "config.json", encoding="utf-8") as config_file:
            config = json.load(config_file)

        # ---- the data: every (state, action) pair the actor or the critic made, and every state among them ----
        table = np.load(run_dir / "transition_table.npz")
        pair_observations = torch.tensor(table["observations"])              # (pairs, observation_dim): s of each pair
        pair_next_observations = torch.tensor(table["next_observations"])    # (pairs, observation_dim): s' of each pair
        # The table holds the observation of a state once per action taken in it; the dictionary keeps one copy of each.
        unique_observations = {}
        for observation in table["observations"]:
            unique_observations[observation.tobytes()] = observation
        observations = torch.tensor(np.array(list(unique_observations.values())))            # (states, observation_dim)
        num_states, observation_dim = observations.shape
        num_pairs = len(pair_observations)

        # ---- the parts of the state vector: what each input of a latent layer stands for ----
        # The vector is the grid cell by cell, 3 values per cell (object type, colour, state), then 4 values for the
        # agent's direction (FlatImageAndDirectionWrapper).  So the inputs of the key or of the walls are not next to
        # each other in the vector: input number 3 * cell + channel belongs to cell number x * grid side + y.
        num_cells = (observation_dim - 4) // 3
        direction_part = ("direction", np.arange(observation_dim - 4, observation_dim))
        if config["fixed_layout"]:
            # object type of every cell in every visited state, as MiniGrid's numbers (the wrapper divided them by 10): (states, cells)
            cell_object_types = np.rint(observations.numpy()[:, :-4].reshape(num_states, num_cells, 3)[:, :, 0] * 10).astype(int)
            # What a cell holds.  A wall cell is a wall in every state.  A cell where a key, a door, ... was seen in at
            # least one state is that object's cell (the key's cell is empty once the key is picked up, and the image
            # does not show the carried key anywhere else).  Every other cell is floor: empty, or the agent stands on it.
            part_of_cell = np.full(num_cells, "floor", dtype=object)
            part_of_cell[(cell_object_types == OBJECT_TO_IDX["wall"]).all(axis=0)] = "wall"
            for object_name in ("key", "door", "goal", "ball", "box", "lava"):
                part_of_cell[(cell_object_types == OBJECT_TO_IDX[object_name]).any(axis=0)] = object_name
            state_parts = [direction_part]
            for cell_part, part_name in (("key", "key cell"), ("door", "door cell"), ("goal", "goal cell"), ("ball", "ball cell"), ("box", "box cell"),
                                         ("lava", "lava cells"), ("floor", "position:\nfloor cells"), ("wall", "map:\nwall cells")):
                cells_of_part = np.where(part_of_cell == cell_part)[0]
                if len(cells_of_part) > 0:
                    # the 3 inputs of each of these cells: (cells of the part, 3) -> (3 * cells of the part,)
                    state_parts.append((part_name, (3 * cells_of_part[:, None] + np.arange(3)).flatten()))
        else:
            # without --fixed-layout the walls, the key and the door are in other cells in every episode
            state_parts = [direction_part, ("grid cells", np.arange(observation_dim - 4))]

        # ================= figure 1: the actor and the critic =================
        # two rows of panels per network (weights, activity), one column per layer
        num_hidden_layers = 3 if config["extra_hidden_layer"] else 2        # latent, hidden layer, and the extra layer of large grids
        figure = plt.figure(figsize=(7 + 5 * num_hidden_layers, 15))
        # left: room for the names of the parts of the state, written left of the first column
        grid = figure.add_gridspec(4, num_hidden_layers + 1, width_ratios=[1.0] + [2.0] * (num_hidden_layers - 1) + [0.6],
                                   hspace=0.38, wspace=0.3, left=0.075, right=0.955, top=0.9, bottom=0.06)

        for network_number, (network_name, weights_file) in enumerate([("Actor", "q_net.pt"), ("Critic", "critic_net.pt")]):
            saved_weights = torch.load(run_dir / weights_file, map_location="cpu", weights_only=True)
            num_actions = saved_weights["output_layer.weight"].shape[0]
            q_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE, config["extra_hidden_layer"])
            q_net.load_state_dict(saved_weights)
            with torch.no_grad():
                # the output of each layer for every state, after its ReLU (0 or above): (states, units of the layer)
                latent_outputs = q_net.state_encoder(observations)
                hidden_outputs = q_net.hidden_layer(latent_outputs)
                # (name, weights (units, inputs), outputs (states, units)) of every layer that has a ReLU
                layers = [("latent", q_net.state_encoder[0].weight.numpy(), latent_outputs.numpy()),
                          ("hidden layer", q_net.hidden_layer[0].weight.numpy(), hidden_outputs.numpy())]
                if q_net.extra_layer is not None:
                    layers.append(("extra layer", q_net.extra_layer[0].weight.numpy(), q_net.extra_layer(hidden_outputs).numpy()))
                output_weights = q_net.output_layer.weight.numpy()            # (num_actions, hidden_size)

            for column, (layer_name, weights, outputs) in enumerate(layers):
                # the latent reads the state vector; the inputs of a later layer are the units of the layer before it, one part
                input_parts = state_parts if layer_name == "latent" else [("input of the layer (unit of the layer before)", np.arange(weights.shape[1]))]
                active = draw_layer(figure, grid[2 * network_number, column], grid[2 * network_number + 1, column],
                                    f"{network_name}, {layer_name}", weights, outputs, "state", input_parts)
                print(f"[plot_network_weights] seed {seed} {network_name:7} {layer_name:12} {int(active.sum()):3d} of {len(active)} units active")

            # output layer: one column per action, one row per value it reads from the last hidden layer
            output_axis = figure.add_subplot(grid[2 * network_number:2 * network_number + 2, num_hidden_layers])
            weight_limit = np.percentile(np.abs(output_weights), 99.5)
            output_image = output_axis.imshow(output_weights.T, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-weight_limit, vmax=weight_limit)
            output_axis.set_title(f"{network_name}, output: weights", fontsize=10, loc="left")
            output_axis.set_xticks(range(num_actions))
            output_axis.set_xticklabels(action_names(args.env_id, config["action_set"], num_actions), rotation=90, fontsize=9)
            output_axis.set_ylabel("input of the layer (unit of the last hidden layer)")
            figure.colorbar(output_image, ax=output_axis, fraction=0.1, pad=0.06)

        figure.suptitle(f"{args.env_id}, learned-penalty agent, seed {seed}: the weights of every layer of the actor and the critic, "
                        f"and the output of every unit (after its ReLU) in the {num_states} states the run visited\n"
                        f"grey column = inactive unit: its output is 0 in every one of these states, so it adds nothing to the Q-values and gets no gradient\n"
                        f"{STATE_PARTS_NOTE}",
                        fontsize=12, x=0.04, ha="left")
        figure_path = plots_dir / f"{args.env_id}_network_weights_seed{seed}.png"
        figure.savefig(figure_path, dpi=110)
        plt.close(figure)
        print(f"[plot_network_weights] wrote {figure_path}")

        # ================= figure 2: the penalty network =================
        if not (run_dir / "penalty_net_pretrained.pt").exists():
            # a run that started from a loaded penalty network (transfer learning) has no pre-training
            print(f"[plot_network_weights] seed {seed}: no penalty_net_pretrained.pt in the run, so no figure of the penalty network")
            continue
        pair_one_hot_actions = F.one_hot(torch.tensor(table["actions"]), num_actions).float()            # (pairs, num_actions)
        # True where the action changed nothing (s' = s): the pairs with label 1 in the pre-training
        changes_nothing = (pair_observations == pair_next_observations).all(dim=1).numpy()               # (pairs,) bool
        penalty_net = TransitionPenaltyNetwork(observation_dim, num_actions, HIDDEN_SIZE)                # at the end of training
        penalty_net.load_state_dict(torch.load(run_dir / "penalty_net.pt", map_location="cpu", weights_only=True))
        pretrained_net = TransitionPenaltyNetwork(observation_dim, num_actions, HIDDEN_SIZE)             # right after the pre-training
        pretrained_net.load_state_dict(torch.load(run_dir / "penalty_net_pretrained.pt", map_location="cpu", weights_only=True))
        with torch.no_grad():
            # the steps of TransitionPenaltyNetwork.forward one by one, to keep the output of each layer
            state_latents = penalty_net.state_encoder(observations)               # (states, LATENT_SIZE): z of every state
            pair_latents = penalty_net.state_encoder(pair_observations)           # (pairs, LATENT_SIZE): z
            pair_next_latents = penalty_net.state_encoder(pair_next_observations) # (pairs, LATENT_SIZE): z'
            hidden_inputs = torch.cat([pair_latents, pair_next_latents, pair_latents - pair_next_latents, pair_next_latents - pair_latents, pair_one_hot_actions], dim=-1)
            hidden_outputs = penalty_net.hidden_layer(hidden_inputs)              # (pairs, hidden_size)
            final_scores = penalty_net.output_layer(hidden_outputs).squeeze(-1).numpy()                  # (pairs,)
            pretrained_scores = pretrained_net(pair_observations, pair_next_observations, pair_one_hot_actions).numpy()   # (pairs,)
            latent_weights = penalty_net.state_encoder[0].weight.numpy()          # (LATENT_SIZE, observation_dim)
            hidden_weights = penalty_net.hidden_layer[0].weight.numpy()           # (hidden_size, 4 * LATENT_SIZE + num_actions)
            output_weights = penalty_net.output_layer.weight.numpy()[0]           # (hidden_size,): the one output, the score

        figure = plt.figure(figsize=(22, 11.5))
        grid = figure.add_gridspec(2, 3, width_ratios=[1.0, 2.0, 1.4], hspace=0.34, wspace=0.22, left=0.05, right=0.985, top=0.85, bottom=0.1)
        latent_active = draw_layer(figure, grid[0, 0], grid[1, 0], "Penalty network, latent", latent_weights, state_latents.numpy(), "state", state_parts)
        # the hidden layer reads [z, z', z - z', z' - z, one-hot action], in this order (hidden_inputs above)
        latent_size = latent_weights.shape[0]
        hidden_input_parts = [("z", np.arange(0, latent_size)),
                              ("z'", np.arange(latent_size, 2 * latent_size)),
                              ("z − z'", np.arange(2 * latent_size, 3 * latent_size)),
                              ("z' − z", np.arange(3 * latent_size, 4 * latent_size)),
                              ("action", np.arange(4 * latent_size, 4 * latent_size + num_actions))]
        hidden_active = draw_layer(figure, grid[0, 1], grid[1, 1], "Penalty network, hidden layer", hidden_weights, hidden_outputs.numpy(),
                                   "(state, action) pair", hidden_input_parts)

        # output layer: it has one output, so one weight per unit of the hidden layer
        output_axis = figure.add_subplot(grid[0, 2])
        output_axis.bar(np.arange(len(output_weights)), output_weights, width=1.0, color=np.where(hidden_active, "#333333", INACTIVE_COLOR))
        output_axis.axhline(0, color="#333333", linewidth=0.8)
        output_axis.set_title("Penalty network, output: weight of each hidden unit (grey: inactive unit)", fontsize=10, loc="left")
        output_axis.set_xlabel("unit of the hidden layer")
        output_axis.set_ylabel("weight")
        output_axis.set_xlim(-1, len(output_weights))

        # The score of every pair right after the pre-training (x) against its score at the end of training (y).  A
        # point on the diagonal was not changed by the turns.
        # The score is the penalty size, and the bound term of the loss keeps it in [0, 1].
        # Share of the pairs whose score lies outside [0, 1] by more than 0.05, at both moments
        outside_after_pretraining = float(((pretrained_scores < -0.05) | (pretrained_scores > 1.05)).mean())
        outside_at_the_end = float(((final_scores < -0.05) | (final_scores > 1.05)).mean())
        score_axis = figure.add_subplot(grid[1, 2])
        lowest_score = min(pretrained_scores.min(), final_scores.min(), -0.2)
        highest_score = max(pretrained_scores.max(), final_scores.max(), 1.2)
        margin = 0.05 * (highest_score - lowest_score)
        # grey: one of the two scores is outside [0, 1]; the white square is where both are inside
        score_axis.set_facecolor("#ececec")
        score_axis.fill_between([0, 1], 0, 1, color="white", zorder=1)
        score_axis.plot([lowest_score - margin, highest_score + margin], [lowest_score - margin, highest_score + margin],
                        color="#555555", linewidth=1, linestyle="--", zorder=2)
        score_axis.scatter(pretrained_scores[~changes_nothing], final_scores[~changes_nothing], s=22, color=CHANGES_STATE_COLOR, alpha=0.7,
                           edgecolors="white", linewidths=0.4, zorder=3, label=f"action changes the state ({int((~changes_nothing).sum())} pairs)")
        score_axis.scatter(pretrained_scores[changes_nothing], final_scores[changes_nothing], s=22, color=CHANGES_NOTHING_COLOR, alpha=0.7,
                           edgecolors="white", linewidths=0.4, zorder=3, label=f"action changes nothing ({int(changes_nothing.sum())} pairs)")
        score_axis.set_xlim(lowest_score - margin, highest_score + margin)
        score_axis.set_ylim(lowest_score - margin, highest_score + margin)
        score_axis.set_xlabel("score (= penalty size) right after the pre-training")
        score_axis.set_ylabel("score (= penalty size) at the end of training")
        score_axis.set_title(f"Score of each of the {num_pairs} (state, action) pairs; dashed line: no change\n"
                             f"grey: outside [0, 1], where the bound term of the loss pulls the score back\n"
                             f"outside by more than 0.05: {100 * outside_after_pretraining:.0f}% of the pairs after the pre-training, {100 * outside_at_the_end:.0f}% at the end",
                             fontsize=10, loc="left")
        # below the panel, so that it covers no point
        score_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9, frameon=False)

        figure.suptitle(f"{args.env_id}, learned-penalty agent, seed {seed}: the penalty network at the end of training. The weights of its layers, "
                        f"the output of every unit (after its ReLU) in the {num_states} states and {num_pairs} (state, action) pairs the run made,\n"
                        f"and what the turns changed after the pre-training.  grey column = inactive unit: its output is 0 in every row, "
                        f"so it adds nothing to the score and gets no gradient\n"
                        f"{STATE_PARTS_NOTE}  Hidden layer: z and z' are the latents of s and s'.",
                        fontsize=12, x=0.04, ha="left")
        figure_path = plots_dir / f"{args.env_id}_penalty_network_seed{seed}.png"
        figure.savefig(figure_path, dpi=110)
        plt.close(figure)
        print(f"[plot_network_weights] seed {seed} Penalty latent       {int(latent_active.sum()):3d} of {len(latent_active)} units active")
        print(f"[plot_network_weights] seed {seed} Penalty hidden layer {int(hidden_active.sum()):3d} of {len(hidden_active)} units active")
        print(f"[plot_network_weights] seed {seed} Penalty scores outside [0, 1] by more than 0.05: {outside_after_pretraining:.3f} of the pairs after the pre-training, {outside_at_the_end:.3f} at the end")
        print(f"[plot_network_weights] seed {seed} Penalty scores at the end: {final_scores[changes_nothing].mean():.3f} on average for the pairs that change nothing, "
              f"{final_scores[~changes_nothing].mean():.3f} for the others; lowest {final_scores.min():.3f}, highest {final_scores.max():.3f}")
        print(f"[plot_network_weights] wrote {figure_path}")


if __name__ == "__main__":
    main()
