"""Shortest number of steps from the start to the real goal in DoorKey layouts (breadth-first search over the agent's
cell, direction, key and door), and what that leaves of the goal reward at the start state.
Run: python path_length_check.py <folder of dqn_common.py>"""

import sys
from collections import deque

sys.path.insert(0, sys.argv[1])
import numpy as np

from dqn_common import GAMMA, GOAL_REWARD, STEP_REWARD, make_env

DIRECTIONS = [(1, 0), (0, 1), (-1, 0), (0, -1)]         # MiniGrid's agent_dir 0..3: right, down, left, up

for env_id, seeds in [("MiniGrid-DoorKey-6x6-v0", range(1, 21)), ("MiniGrid-DoorKey-20x20-v0", [1, 2, 3])]:
    path_lengths = []
    for seed in seeds:
        env = make_env(env_id, seed, "task")
        env.reset(seed=seed)
        grid_env = env.unwrapped
        walls, key_cell, door_cell, goal_cell = set(), None, None, None
        for x in range(grid_env.width):
            for y in range(grid_env.height):
                cell = grid_env.grid.get(x, y)
                if cell is None:
                    continue
                if cell.type == "wall":
                    walls.add((x, y))
                elif cell.type == "key":
                    key_cell = (x, y)
                elif cell.type == "door":
                    door_cell = (x, y)
                elif cell.type == "goal":
                    goal_cell = (x, y)

        # state: (x, y, direction, has the key, door is open); every action costs one step
        start_state = (int(grid_env.agent_pos[0]), int(grid_env.agent_pos[1]), int(grid_env.agent_dir), False, False)
        steps_to = {start_state: 0}
        queue = deque([start_state])
        path_length = None
        while queue and path_length is None:
            x, y, direction, has_key, door_open = queue.popleft()
            ahead = (x + DIRECTIONS[direction][0], y + DIRECTIONS[direction][1])
            next_states = [(x, y, (direction - 1) % 4, has_key, door_open), (x, y, (direction + 1) % 4, has_key, door_open)]   # left, right
            if ahead == key_cell and not has_key:
                next_states.append((x, y, direction, True, door_open))                                   # pickup
            if ahead == door_cell and has_key and not door_open:
                next_states.append((x, y, direction, has_key, True))                                     # toggle: the key opens the door
            # forward: not into a wall, not onto the key while it lies there, not through the closed door
            blocked = ahead in walls or (ahead == key_cell and not has_key) or (ahead == door_cell and not door_open)
            if not blocked:
                if ahead == goal_cell:
                    path_length = steps_to[(x, y, direction, has_key, door_open)] + 1
                next_states.append((ahead[0], ahead[1], direction, has_key, door_open))
            for next_state in next_states:
                if next_state not in steps_to:
                    steps_to[next_state] = steps_to[(x, y, direction, has_key, door_open)] + 1
                    queue.append(next_state)
        path_lengths.append(path_length)
        env.close()

    print(f"\n{env_id}")
    for seed, path_length in zip(seeds, path_lengths):
        if env_id.endswith("20x20-v0") or seed <= 3:
            # optimal value of the start state: -0.01 for path_length - 1 steps, then +1, discounted
            value_never = STEP_REWARD / (1 - GAMMA)
            start_value = (GOAL_REWARD - value_never) * GAMMA ** (path_length - 1) + value_never
            # what one wasted step costs at the start: V - (STEP_REWARD + GAMMA * V)
            action_gap = start_value - (STEP_REWARD + GAMMA * start_value)
            print(f"  seed {seed}: shortest path {path_length} steps | optimal value of the start state {start_value:+.3f} "
                  f"(never reaching the goal: {value_never:+.2f}) | best action minus a wasted step: {action_gap:.4f}")
    print(f"  shortest path over the seeds: mean {np.mean(path_lengths):.1f}, min {np.min(path_lengths)}, max {np.max(path_lengths)}")
