"""What the hindsight relabelling does to batches drawn from a buffer filled by a random policy."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from dqn_common import BATCH_SIZE, BUFFER_SIZE, HER_SHARE, ReplayBuffer, make_env

for env_id, random_steps in [("MiniGrid-DoorKey-6x6-v0", 5000), ("MiniGrid-Empty-Random-6x6-v0", 5000), ("MiniGrid-DoorKey-20x20-v0", 30000)]:
    for seed in [1, 2, 3]:
        np.random.seed(seed)
        env = make_env(env_id, seed, "task")
        observation, _ = env.reset(seed=seed)
        buffer = ReplayBuffer(BUFFER_SIZE, env.observation_space.shape, "cpu", env.unwrapped.width, env.unwrapped.height)
        moved_into_new_cell = 0
        for step in range(random_steps):
            cell_before = tuple(env.unwrapped.agent_pos)
            action = env.action_space.sample()
            next_observation, reward, terminated, truncated, _ = env.step(action)
            moved_into_new_cell += tuple(env.unwrapped.agent_pos) != cell_before
            buffer.add(observation, action, float(reward), next_observation, float(terminated), env.unwrapped.agent_pos)
            observation = next_observation
            if terminated or truncated:
                buffer.end_episode()
                observation, _ = env.reset(seed=seed)
        shares, reached, rewards_positive = [], [], []
        for batch in range(500):
            _, _, rewards, _, _ = buffer.sample(BATCH_SIZE, HER_SHARE)
            shares.append(buffer.last_hindsight_share)
            reached.append(buffer.last_hindsight_reached)
            rewards_positive.append(float((rewards > 0).float().mean()))
        _, _, plain_rewards, _, _ = buffer.sample(20000, 0.0)
        print(f"{env_id} seed {seed}: steps that moved the agent to another cell {moved_into_new_cell / random_steps:.3f} | "
              f"batch share with hindsight goal {np.mean(shares):.3f} | reached it {np.mean(reached):.4f} "
              f"(= {BATCH_SIZE * np.mean(reached):.2f} per batch; batches with none: {np.mean(np.array(reached) == 0):.2f}) | "
              f"reward +1 in batch with HER {np.mean(rewards_positive):.4f}, without {float((plain_rewards > 0).float().mean()):.4f}")
