"""Checks the relabelled batches of her_static_goal.py on a buffer filled by a random policy.
Run: python check_static_goal.py <second_square | goal_input> <folder of dqn_common.py> <env id>"""

import sys

env_id = sys.argv[3]
sys.argv = sys.argv[:3]
import her_static_goal      # installs the variant's sample (and make_env) into dqn_common
import numpy as np
from minigrid.core.constants import OBJECT_TO_IDX

import dqn_common
from dqn_common import BATCH_SIZE, BUFFER_SIZE, HER_SHARE, ReplayBuffer

variant = her_static_goal.variant
for seed in [1, 2, 3]:
    np.random.seed(seed)
    env = dqn_common.make_env(env_id, seed, "task")
    observation, _ = env.reset(seed=seed)
    width, height = env.unwrapped.width, env.unwrapped.height
    image_size = width * height * 3
    buffer = ReplayBuffer(BUFFER_SIZE, env.observation_space.shape, "cpu", width, height)
    for step in range(5000):
        action = env.action_space.sample()
        next_observation, reward, terminated, truncated, _ = env.step(action)
        buffer.add(observation, action, float(reward), next_observation, float(terminated), env.unwrapped.agent_pos)
        observation = next_observation
        if terminated or truncated:
            buffer.end_episode()
            observation, _ = env.reset(seed=seed)

    relabelled_total, reached_total, goal_cell_kinds = 0, 0, {}
    for batch in range(300):
        # the same random numbers for the plain and the relabelled draw, so both hold the same transitions
        random_state = np.random.get_state()
        plain_observations, _, plain_rewards, plain_next_observations, plain_terminated = [t.numpy() for t in buffer.sample(BATCH_SIZE, 0.0)]
        np.random.set_state(random_state)
        observations, _, rewards, next_observations, terminated_flags = [t.numpy() for t in buffer.sample(BATCH_SIZE, HER_SHARE)]

        changed = (observations != plain_observations).any(axis=1) | (next_observations != plain_next_observations).any(axis=1)
        types = np.rint(observations[:, :image_size].reshape(BATCH_SIZE, width, height, 3)[..., 0] * 10).astype(int)
        plain_types = np.rint(plain_observations[:, :image_size].reshape(BATCH_SIZE, width, height, 3)[..., 0] * 10).astype(int)
        next_types = np.rint(next_observations[:, :image_size].reshape(BATCH_SIZE, width, height, 3)[..., 0] * 10).astype(int)
        for row in range(BATCH_SIZE):
            # the real goal is where it was, in every row (hidden only where the agent stands on it in s')
            assert (types[row] == OBJECT_TO_IDX["goal"]).sum() >= 1
            assert ((plain_types[row] == OBJECT_TO_IDX["goal"]) <= (types[row] == OBJECT_TO_IDX["goal"])).all()
            if not changed[row]:
                assert rewards[row] == plain_rewards[row] and terminated_flags[row] == plain_terminated[row]
                continue
            relabelled_total += 1
            agent_cell = tuple(np.argwhere(types[row] == OBJECT_TO_IDX["agent"])[0])
            next_agent_cell = tuple(np.argwhere(next_types[row] == OBJECT_TO_IDX["agent"])[0])
            if variant == "second_square":
                assert (observations[row, image_size:] == plain_observations[row, image_size:]).all()      # nothing outside the image changed
                new_squares = np.argwhere((types[row] == OBJECT_TO_IDX["goal"]) & (plain_types[row] != OBJECT_TO_IDX["goal"]))
                assert len(new_squares) == 1 and plain_types[row][tuple(new_squares[0])] == OBJECT_TO_IDX["empty"]
                goal_cell = tuple(new_squares[0])
                assert (types[row] == OBJECT_TO_IDX["goal"]).sum() == 2                                 # the real goal and the hindsight goal
            else:
                assert (observations[row, :-2] == plain_observations[row, :-2]).all()                   # image and direction untouched
                assert (next_observations[row, :-2] == plain_next_observations[row, :-2]).all()
                assert (observations[row, -2:] == next_observations[row, -2:]).all()                    # the same goal in s and s'
                goal_cell = (int(round(observations[row, -2] * width)), int(round(observations[row, -1] * height)))
                kind = {v: k for k, v in OBJECT_TO_IDX.items()}[plain_types[row][goal_cell]]
                goal_cell_kinds[kind] = goal_cell_kinds.get(kind, 0) + 1
            assert goal_cell != agent_cell                                                              # never a goal the agent already stands on
            reached = next_agent_cell == goal_cell
            reached_total += reached
            assert plain_rewards[row] < 0 and plain_terminated[row] == 0                                # it did not reach the real goal
            assert terminated_flags[row] == float(reached)
            assert np.isclose(rewards[row], dqn_common.GOAL_REWARD if reached else dqn_common.STEP_REWARD)
    print(f"{variant} {env_id} seed {seed}: all checks passed on {relabelled_total} relabelled transitions "
          f"({relabelled_total / (300 * BATCH_SIZE):.3f} of the batch), {reached_total} reached their goal "
          f"({reached_total / 300:.2f} per batch)" + (f", goal cell showed in s: {goal_cell_kinds}" if goal_cell_kinds else ""))
