"""Hindsight experience replay with a STATIC real goal: the real goal's square is never erased or moved in the image.
The hindsight goal reaches the network in one of two ways (first argument): second_square = drawn as a second goal
square; goal_input = two extra inputs (x, y) after the observation.  Scratch experiment: dqn_common is changed from
outside, the project files stay as they are.
Run: python her_static_goal.py <second_square | goal_input> <folder of dqn_common.py> --env-id ... (the trainer's arguments)"""

import sys

variant = sys.argv[1]
sys.path.insert(0, sys.argv[2])
sys.argv = [sys.argv[0]] + sys.argv[3:]         # what is left are the trainer's own arguments

import gymnasium as gym
import numpy as np
import torch
from minigrid.core.constants import OBJECT_TO_IDX

import dqn_common
from dqn_common import GOAL_CELL, GOAL_REWARD, STEP_REWARD


class RealGoalInputWrapper(gym.ObservationWrapper):
    """goal_input only: appends the real goal's cell to the observation as two numbers, x / width and y / height."""

    def __init__(self, env):
        super().__init__(env)
        observation_dim = env.observation_space.shape[0] + 2
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(observation_dim,), dtype=np.float32)

    def observation(self, observation):
        grid_env = self.env.unwrapped
        for x in range(grid_env.width):
            for y in range(grid_env.height):
                cell = grid_env.grid.get(x, y)
                if cell is not None and cell.type == "goal":
                    real_goal_input = np.array([x / grid_env.width, y / grid_env.height], dtype=np.float32)
        return np.concatenate([observation, real_goal_input])


def sample_with_static_real_goal(self, batch_size, hindsight_share):
    """Stands in for ReplayBuffer.sample: the same batch and the same hindsight goals, but the real goal stays in the image."""
    buffer_indices = np.random.randint(0, self.size, size=batch_size)
    observations = self.observations[buffer_indices]            # indexing with an array copies the rows
    actions = self.actions[buffer_indices]
    rewards = self.rewards[buffer_indices]
    next_observations = self.next_observations[buffer_indices]
    terminated = self.terminated[buffer_indices]

    if hindsight_share > 0:
        batch_rows = np.arange(batch_size)
        # ---- the hindsight goal: the agent's cell after a later step of the same episode, exactly as ReplayBuffer.sample ----
        transition_numbers = self.transition_numbers[buffer_indices]
        episode_last_numbers = self.episode_last_numbers[buffer_indices]
        episode_last_numbers[episode_last_numbers < 0] = self.transitions_added - 1      # episode still running
        later_numbers = np.random.randint(transition_numbers, episode_last_numbers + 1)
        goal_cells = self.next_agent_cells[later_numbers % self.capacity]                # (batch, 2)
        goal_x = goal_cells[:, 0]
        goal_y = goal_cells[:, 1]

        # ---- what s and s' show in the goal cell ----
        image_size = self.grid_width * self.grid_height * 3
        images = observations[:, :image_size].reshape(batch_size, self.grid_width, self.grid_height, 3).copy()
        next_images = next_observations[:, :image_size].reshape(batch_size, self.grid_width, self.grid_height, 3).copy()
        type_at_goal = np.rint(images[batch_rows, goal_x, goal_y, 0] * 10.0).astype(np.int64)             # (batch,)
        next_type_at_goal = np.rint(next_images[batch_rows, goal_x, goal_y, 0] * 10.0).astype(np.int64)   # (batch,)
        reached_goal = next_type_at_goal == OBJECT_TO_IDX["agent"]      # s' shows the agent in the goal cell

        if variant == "second_square":
            # a square can only be drawn into a cell that is empty in s (it would erase the key or the door), as in ReplayBuffer.sample
            goal_allowed = (type_at_goal == OBJECT_TO_IDX["empty"]) & ((next_type_at_goal == OBJECT_TO_IDX["empty"]) | reached_goal)
        else:
            # Nothing is drawn, so every cell the agent later stood in can be the goal, also the doorway and the cell the
            # key lay in.  Left out: the cell the agent already stands in, and the real goal's cell (that is the real task).
            goal_allowed = (type_at_goal != OBJECT_TO_IDX["agent"]) & (type_at_goal != OBJECT_TO_IDX["goal"])
        gets_hindsight_goal = (np.random.random(batch_size) < hindsight_share) & goal_allowed
        reached_goal = reached_goal & gets_hindsight_goal

        if variant == "second_square":
            # the real goal's square is left where it is; the hindsight goal is one more square
            images[batch_rows[gets_hindsight_goal], goal_x[gets_hindsight_goal], goal_y[gets_hindsight_goal]] = GOAL_CELL
            still_ahead = gets_hindsight_goal & ~reached_goal           # an agent on the goal hides it, as in MiniGrid
            next_images[batch_rows[still_ahead], goal_x[still_ahead], goal_y[still_ahead]] = GOAL_CELL
            observations[:, :image_size] = images.reshape(batch_size, image_size)
            next_observations[:, :image_size] = next_images.reshape(batch_size, image_size)
        else:
            # the image is not touched at all; the last two inputs name the goal, in s and in s'
            observations[gets_hindsight_goal, -2] = goal_x[gets_hindsight_goal] / self.grid_width
            observations[gets_hindsight_goal, -1] = goal_y[gets_hindsight_goal] / self.grid_height
            next_observations[gets_hindsight_goal, -2] = goal_x[gets_hindsight_goal] / self.grid_width
            next_observations[gets_hindsight_goal, -1] = goal_y[gets_hindsight_goal] / self.grid_height

        # a transition with a hindsight goal did not reach the real goal, so its stored reward is STEP_REWARD
        rewards[reached_goal] += GOAL_REWARD - STEP_REWARD
        terminated[reached_goal] = 1.0
        self.last_hindsight_share = float(gets_hindsight_goal.mean())
        self.last_hindsight_reached = float(reached_goal.mean())

    return (
        torch.tensor(observations, device=self.device),
        torch.tensor(actions, device=self.device),
        torch.tensor(rewards, device=self.device),
        torch.tensor(next_observations, device=self.device),
        torch.tensor(terminated, device=self.device),
    )


# ---- put the two pieces into the trainer ----
dqn_common.ReplayBuffer.sample = sample_with_static_real_goal
if variant == "goal_input":
    original_make_env = dqn_common.make_env

    def make_env_with_goal_input(env_id, seed, action_set, max_steps=-1):
        return RealGoalInputWrapper(original_make_env(env_id, seed, action_set, max_steps))

    dqn_common.make_env = make_env_with_goal_input

if __name__ == "__main__":
    args = dqn_common.parse_args(default_exp_name=f"ddqn_baseline_her_{variant}")
    args.her = True
    dqn_common.train(args, double_dqn=True, penalty_type="none")
