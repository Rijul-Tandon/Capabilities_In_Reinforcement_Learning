"""How the hindsight goals of a batch change when the goal is taken from the next K steps instead of the whole rest of
the episode.  Buffer filled by a random policy; the rule for which cells can be a goal is the committed one.
Run: python horizon_check.py <folder of dqn_common.py> <plots folder>"""

import sys

sys.path.insert(0, sys.argv[1])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from minigrid.core.constants import OBJECT_TO_IDX

from dqn_common import BATCH_SIZE, BUFFER_SIZE, HER_SHARE, ReplayBuffer, make_env

SAMPLES = 100_000
# environment id -> (legend label, colour, marker)
STYLES = {"MiniGrid-DoorKey-6x6-v0": ("DoorKey 6x6 (episode limit 360 steps)", "#257de0", "o"),
          "MiniGrid-DoorKey-20x20-v0": ("DoorKey 20x20 (episode limit 4000 steps)", "#f47230", "^")}
figure, (reward_axis, distance_axis) = plt.subplots(1, 2, figsize=(13, 4.8))
for env_id, random_steps in [("MiniGrid-DoorKey-6x6-v0", 10_000), ("MiniGrid-DoorKey-20x20-v0", 30_000)]:
    seed = 1
    np.random.seed(seed)
    env = make_env(env_id, seed, "task")
    observation, _ = env.reset(seed=seed)
    width, height = env.unwrapped.width, env.unwrapped.height
    buffer = ReplayBuffer(BUFFER_SIZE, env.observation_space.shape, "cpu", width, height)
    for step in range(random_steps):
        action = env.action_space.sample()
        next_observation, reward, terminated, truncated, _ = env.step(action)
        buffer.add(observation, action, float(reward), next_observation, float(terminated), env.unwrapped.agent_pos)
        observation = next_observation
        if terminated or truncated:
            buffer.end_episode()
            observation, _ = env.reset(seed=seed)
    print(f"\n{env_id}: episode limit {env.unwrapped.max_steps} steps, buffer of {buffer.size} random-policy transitions")
    print("goal taken from the next K steps | share of batch relabelled | rewarded hindsight transitions per batch of 128 | batches with none | mean distance agent -> goal (cells)")

    image_size = width * height * 3
    horizons, rewarded_per_batch, goal_distances = [], [], []
    for horizon in sorted({1, 2, 4, 8, 16, 32, 64, 128, 256, min(1024, env.unwrapped.max_steps), env.unwrapped.max_steps}):
        rows = np.arange(SAMPLES)
        buffer_indices = np.random.randint(0, buffer.size, size=SAMPLES)
        transition_numbers = buffer.transition_numbers[buffer_indices]
        episode_last_numbers = buffer.episode_last_numbers[buffer_indices].copy()
        episode_last_numbers[episode_last_numbers < 0] = buffer.transitions_added - 1
        # the later step: this step or one of the horizon - 1 that follow it, never past the end of the episode
        last_candidates = np.minimum(episode_last_numbers, transition_numbers + horizon - 1)
        later_numbers = np.random.randint(transition_numbers, last_candidates + 1)
        goal_cells = buffer.next_agent_cells[later_numbers % buffer.capacity]

        types = np.rint(buffer.observations[buffer_indices, :image_size].reshape(SAMPLES, width, height, 3)[..., 0] * 10).astype(np.int64)
        next_types = np.rint(buffer.next_observations[buffer_indices, :image_size].reshape(SAMPLES, width, height, 3)[..., 0] * 10).astype(np.int64)
        type_at_goal = types[rows, goal_cells[:, 0], goal_cells[:, 1]]
        next_type_at_goal = next_types[rows, goal_cells[:, 0], goal_cells[:, 1]]
        reached = next_type_at_goal == OBJECT_TO_IDX["agent"]
        goal_can_be_drawn = (type_at_goal == OBJECT_TO_IDX["empty"]) & ((next_type_at_goal == OBJECT_TO_IDX["empty"]) | reached)
        gets_hindsight_goal = (np.random.random(SAMPLES) < HER_SHARE) & goal_can_be_drawn
        reached = reached & gets_hindsight_goal

        agent_cells = np.array([np.argwhere(types[row] == OBJECT_TO_IDX["agent"])[0] for row in rows[gets_hindsight_goal][:5000]])
        distances = np.abs(agent_cells - goal_cells[gets_hindsight_goal][:5000]).sum(axis=1)
        per_batch = BATCH_SIZE * reached.mean()
        print(f"K = {horizon:5d} | {gets_hindsight_goal.mean():.3f} | {per_batch:6.2f} | {np.exp(-per_batch):.2f} | {distances.mean():.1f}")
        horizons.append(horizon)
        rewarded_per_batch.append(per_batch)
        goal_distances.append(distances.mean())

    # ---- one line per environment; the last point (K = the episode limit) is what the committed code does ----
    label, color, marker = STYLES[env_id]
    for axis, values in [(reward_axis, rewarded_per_batch), (distance_axis, goal_distances)]:
        axis.plot(horizons, values, color=color, marker=marker, markersize=6, linewidth=2, label=label)
        axis.scatter([horizons[-1]], [values[-1]], s=160, facecolors="none", edgecolors="#191919", linewidths=1.5, zorder=3)
        axis.annotate(f"committed: {values[-1]:.2f}" if axis is reward_axis else f"committed: {values[-1]:.1f}", (horizons[-1], values[-1]),
                      textcoords="offset points", xytext=(-10, 12) if axis is reward_axis else (-12, -16), ha="right", fontsize=8, color="#191919")

for axis, ylabel, title in [(reward_axis, f"Transitions per batch of {BATCH_SIZE} that reach their hindsight goal", "How much reward the hindsight goals put into a batch"),
                            (distance_axis, "Mean distance from the agent to its hindsight goal (cells)", "How far away the hindsight goal is")]:
    axis.set_xscale("log", base=2)
    axis.set_xlabel("K: the hindsight goal is taken from this step or the K - 1 steps after it")
    axis.set_ylabel(ylabel)
    axis.set_title(title, fontsize=11, loc="left")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, frameon=False)
figure.suptitle("Random-policy buffer: effect of how far ahead the hindsight goal is taken (circled: the committed rule, the whole rest of the episode)", fontsize=11)
figure.tight_layout()
figure.savefig(sys.argv[2] + "/hindsight_goal_horizon.png", dpi=150)
