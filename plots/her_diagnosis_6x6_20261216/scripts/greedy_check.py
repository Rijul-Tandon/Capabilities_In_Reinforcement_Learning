"""What the trained greedy agent does on the REAL goal: where it gets stuck and what value it believes it has there.
Run: python greedy_check.py <folder of dqn_common.py> <results folder> <env id>"""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np
import torch

from dqn_common import GAMMA, HIDDEN_SIZE, STEP_REWARD, QNetwork, action_names, make_env

results_dir = Path(sys.argv[2])
env_id = sys.argv[3]
arms = ["ddqn_baseline", "ddqn_baseline_her", "ddqn_baseline_her_second_square", "ddqn_baseline_her_goal_input"]
value_of_never_reaching = STEP_REWARD / (1 - GAMMA)      # -0.01 per step for ever = -0.2: the true value of a state the agent is stuck in

for arm in arms:
    run_dirs = [run_dir for run_dir in sorted(results_dir.glob(f"{env_id}__{arm}__*")) if run_dir.name.split("__")[1] == arm and (run_dir / "q_net.pt").exists()]
    start_values, stuck_values, stuck_actions, bumping, got_key, opened_door, reached, steps_before_loop = [], [], [], [], [], [], [], []
    for run_dir in run_dirs:
        with open(run_dir / "config.json", "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        seed = int(config["seed"])
        env = make_env(env_id, seed, config["action_set"], config["max_steps"])
        observation, _ = env.reset(seed=seed)
        grid_env = env.unwrapped
        goal_input = None
        if arm.endswith("goal_input"):
            for x in range(grid_env.width):
                for y in range(grid_env.height):
                    cell = grid_env.grid.get(x, y)
                    if cell is not None and cell.type == "goal":
                        goal_input = np.array([x / grid_env.width, y / grid_env.height], dtype=np.float32)
        q_net = QNetwork(env.observation_space.shape[0] + (2 if goal_input is not None else 0), env.action_space.n, HIDDEN_SIZE)
        q_net.load_state_dict(torch.load(run_dir / "q_net.pt", map_location="cpu"))
        names = action_names(env_id, config["action_set"], env.action_space.n)

        seen_observations = set()
        steps = 0
        while True:
            network_input = observation if goal_input is None else np.concatenate([observation, goal_input])
            with torch.no_grad():
                q_values = q_net(torch.tensor(network_input).unsqueeze(0))[0].numpy()
            if steps == 0:
                start_values.append(q_values.max())
            if observation.tobytes() in seen_observations:      # the greedy agent is in a loop: it will never reach the goal
                stuck_values.append(q_values.max())
                stuck_actions.append(names[int(q_values.argmax())])
                next_observation, _, _, _, _ = env.step(int(q_values.argmax()))
                bumping.append(np.array_equal(next_observation, observation))     # the action changes nothing
                got_key.append(grid_env.carrying is not None)
                opened_door.append(any(cell is not None and cell.type == "door" and cell.is_open for cell in grid_env.grid.grid))
                reached.append(False)
                steps_before_loop.append(steps)
                break
            seen_observations.add(observation.tobytes())
            observation, reward, terminated, truncated, _ = env.step(int(q_values.argmax()))
            steps += 1
            if terminated or truncated:
                reached.append(reward > 0)
                break
        env.close()

    stuck_actions = np.array(stuck_actions)
    action_counts = {name: int((stuck_actions == name).sum()) for name in sorted(set(stuck_actions))}
    print(f"{arm:34s} {len(run_dirs)} seeds | greedy reaches the real goal: {int(np.sum(reached))} | "
          f"max Q at the start state: mean {np.mean(start_values):+.3f} | "
          f"stuck in a loop: {len(stuck_values)} (true value there {value_of_never_reaching:+.2f}), believed max Q there: mean {np.mean(stuck_values):+.3f}, "
          f"min {np.min(stuck_values):+.3f}, max {np.max(stuck_values):+.3f} | action in the loop state {action_counts}, changes nothing in {int(np.sum(bumping))} | "
          f"holds the key {int(np.sum(got_key))}, door open {int(np.sum(opened_door))} | steps before the loop: mean {np.mean(steps_before_loop):.1f}")
