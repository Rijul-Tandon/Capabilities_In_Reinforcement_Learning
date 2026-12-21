# One learned-penalty run with the pre-trained penalty network: (1) per block of 10,000 steps the actor's goal rate,
# episode length, share of steps that change nothing and the logged penalty sizes; (2) the trained actor acting
# greedily from the start of the fixed layout, with the penalty size of every action of each state right after the
# pre-training and at the end of training, and the Q-values of the actor and the critic.
# usage: python pretrain_rollout.py <repository src folder> <run folder> <number of greedy steps>
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
import dqn_common       # noqa: E402

run_dir, num_steps = Path(sys.argv[2]), int(sys.argv[3])
config = json.load(open(run_dir / "config.json", encoding="utf-8"))

# ---- (1) the run in blocks of 10,000 steps ----
episodes = list(csv.DictReader(open(run_dir / "episodes.csv", newline="", encoding="utf-8")))
metrics = list(csv.DictReader(open(run_dir / "metrics.csv", newline="", encoding="utf-8")))
print(f"seed {config['seed']}: warm-up and pre-training end at step {0.25 * config['total_timesteps']:.0f}, turns of 5,000 steps (penalty network first) until {0.75 * config['total_timesteps']:.0f}")
print("block start   goal rate  steps/episode  stuck rate  size(stuck)  size(move)  critic goal rate")
for block_start in range(0, config["total_timesteps"], 10000):
    block_episodes = [row for row in episodes if block_start <= float(row["global_step"]) < block_start + 10000]
    block_metrics = [row for row in metrics if block_start <= float(row["global_step"]) < block_start + 10000]

    def mean_of(column):
        values = [float(row[column]) for row in block_metrics if row[column] not in ("", "nan")]
        return float(np.mean(values)) if values else float("nan")
    goal_rate = np.mean([float(row["goal_reached"]) for row in block_episodes]) if block_episodes else float("nan")
    length = np.mean([float(row["episodic_length"]) for row in block_episodes]) if block_episodes else float("nan")
    print(f"{block_start:11d}   {goal_rate:9.3f}  {length:13.1f}  {mean_of('stuck_rate'):10.3f}  {mean_of('penalty_stuck'):11.3f}  {mean_of('penalty_move'):10.3f}  {mean_of('critic_goal_rate'):16.3f}")

# ---- (2) the greedy actor on the fixed layout ----
env = dqn_common.make_env(config["env_id"], config["seed"], config["action_set"])
num_actions = env.action_space.n
observation_dim = env.observation_space.shape[0]
names = dqn_common.action_names(config["env_id"], config["action_set"], num_actions)
networks = {}
for name, file_name in (("actor", "q_net.pt"), ("critic", "critic_net.pt")):
    networks[name] = dqn_common.QNetwork(observation_dim, num_actions, dqn_common.HIDDEN_SIZE, config["extra_hidden_layer"])
    networks[name].load_state_dict(torch.load(run_dir / file_name, map_location="cpu", weights_only=True))
for name, file_name in (("final", "penalty_net.pt"), ("pretrained", "penalty_net_pretrained.pt")):
    networks[name] = dqn_common.TransitionPenaltyNetwork(observation_dim, num_actions, dqn_common.HIDDEN_SIZE)
    networks[name].load_state_dict(torch.load(run_dir / file_name, map_location="cpu", weights_only=True))
table = dqn_common.TransitionTable.load(run_dir / "transition_table.npz", num_actions)

observation, _ = env.reset(seed=config["seed"])
print("\ngreedy actor; per action: size after pre-training -> size at the end (* = the action changes nothing, ? = never tried) [actor Q | critic Q]")
print("step position dir carrying   " + "   ".join(f"{name:^30s}" for name in names) + "   actor takes | critic would take")
seen_states = set()
for step in range(num_steps):
    next_states, known = table.next_observations(observation[None, :])
    with torch.no_grad():
        observation_tensor = torch.tensor(observation[None, :])
        final_sizes = (dqn_common.penalties_of_all_actions(networks["final"], observation_tensor, torch.tensor(next_states), torch.tensor(known))[0] / dqn_common.PENALTY).numpy()
        pretrained_sizes = (dqn_common.penalties_of_all_actions(networks["pretrained"], observation_tensor, torch.tensor(next_states), torch.tensor(known))[0] / dqn_common.PENALTY).numpy()
        actor_q = networks["actor"](observation_tensor)[0].numpy()
        critic_q = networks["critic"](observation_tensor)[0].numpy()
    action, critic_action = int(actor_q.argmax()), int(critic_q.argmax())
    unchanged = (next_states[0] == observation[None, :]).all(axis=1) & known[0]
    cells = []
    for a in range(num_actions):
        mark = "?" if not known[0, a] else ("*" if unchanged[a] else " ")
        cells.append(f"{pretrained_sizes[a]:5.2f}->{final_sizes[a]:5.2f}{mark} [{actor_q[a]:6.2f}|{critic_q[a]:5.2f}]")
    position = tuple(int(coordinate) for coordinate in env.unwrapped.agent_pos)
    carrying = "key" if env.unwrapped.carrying is not None else "-"
    print(f"{step:4d} {str(position):8s} {env.unwrapped.agent_dir:3d} {carrying:8s}   " + "   ".join(cells) + f"   {names[action]:11s} | {names[critic_action]}")
    state_key = observation.tobytes()
    observation, reward, terminated, truncated, _ = env.step(action)
    if terminated or truncated:
        print(f"episode ended after {step + 1} steps, reward {reward}")
        break
    if state_key in seen_states and (observation.tobytes() == state_key):
        print("the actor stays in this state: its greedy action changes nothing")
        break
    seen_states.add(state_key)
