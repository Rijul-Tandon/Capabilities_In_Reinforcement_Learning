"""Random-action baseline on MiniGrid: the floor of performance.  It writes episodes.csv in the format of the DQN
agents; the epsilon column holds the value a DQN agent would have had at that step and is otherwise unused."""

import csv
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from dqn_common import START_EPSILON, make_env, parse_args


if __name__ == "__main__":
    # the same arguments and grid-size settings as the DQN agents (--load-model is not used here)
    args = parse_args(default_exp_name="random_agent")
    np.random.seed(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.results_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(vars(args), config_file, indent=2)

    env = make_env(args.env_id, args.seed, args.action_set, args.max_steps)
    env.reset(seed=args.seed)
    num_actions = env.action_space.n

    # how often each action was taken in each (x, y, direction)
    counts_shape = (env.unwrapped.width, env.unwrapped.height, 4, num_actions)
    state_action_counts = np.zeros(counts_shape, dtype=np.int64)
    state_action_counts_second_half = np.zeros(counts_shape, dtype=np.int64)

    episode_file = open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8")
    episode_writer = csv.DictWriter(episode_file, fieldnames=["global_step", "episodic_return", "episodic_length", "goal_reached", "epsilon"])
    episode_writer.writeheader()

    episode_return = 0.0
    episode_length = 0
    decay_steps = args.exploration_fraction * args.total_timesteps
    for global_step in tqdm(range(args.total_timesteps), desc=args.exp_name):
        # epsilon of a DQN agent at this step (linear decay from START_EPSILON to args.end_epsilon, as in dqn_common.train)
        logged_epsilon = max((args.end_epsilon - START_EPSILON) / decay_steps * global_step + START_EPSILON, args.end_epsilon)

        action = env.action_space.sample()

        agent_x, agent_y = env.unwrapped.agent_pos
        agent_direction = env.unwrapped.agent_dir
        state_action_counts[agent_x, agent_y, agent_direction, action] += 1
        if global_step >= args.total_timesteps / 2:
            state_action_counts_second_half[agent_x, agent_y, agent_direction, action] += 1

        _, env_reward, terminated, truncated, _ = env.step(action)
        episode_return += float(env_reward)
        episode_length += 1

        if terminated or truncated:
            episode_writer.writerow({
                "global_step": global_step,
                "episodic_return": episode_return,
                "episodic_length": episode_length,
                "goal_reached": int(env_reward > 0),      # the reward is positive only on the step that reaches the goal
                "epsilon": logged_epsilon,
            })
            episode_file.flush()
            if args.fixed_layout:
                env.reset(seed=args.seed)
            else:
                env.reset()
            episode_return = 0.0
            episode_length = 0

    episode_file.close()
    np.save(run_dir / "state_action_counts.npy", state_action_counts)
    np.save(run_dir / "state_action_counts_second_half.npy", state_action_counts_second_half)
    env.close()
    print(f"Done. Results: {run_dir}")
