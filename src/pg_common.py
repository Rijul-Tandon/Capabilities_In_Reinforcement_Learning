"""The policy-gradient (REINFORCE) trainer of the MiniGrid agents pg_baseline.py and pg_reward_shaping.py: a policy
network is trained on whole episodes, every action weighted by the rewards that followed it (reward-to-go).  The
entry scripts choose the penalty that is added to those rewards: none, or the manual stuck penalty."""

import csv
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# the environment, its reward and the settings shared with the DQN agents are defined in dqn_common.py
from dqn_common import HIDDEN_SIZE, LOG_INTERVAL, MAX_GRADIENT_NORM, PENALTY, action_names, make_env, update_key_door_flags


# ============================================================================
# CONFIGURATION
# ============================================================================
# Shared with the DQN agents and decided in dqn_common.py: the environment and its reward, the network size
# (HIDDEN_SIZE), the training length of each grid size (parse_args), LOG_INTERVAL, MAX_GRADIENT_NORM and the manual
# penalty PENALTY (-1).  The settings that only the policy-gradient agents have are decided here and nowhere else.

POLICY_LEARNING_RATE = 0.001        # Adam learning rate of the policy network
EPISODES_PER_UPDATE = 8             # N: episodes sampled with the current policy for one gradient step

# The two agents differ only in the penalty that is added to the reward the policy learns from:
#   pg_baseline.py         no penalty: the policy maximises the original reward
#   pg_reward_shaping.py   PENALTY whenever the observation does not change (s - s' = 0)


# ============================================================================
# NETWORK
# ============================================================================

class PolicyNetwork(nn.Module):
    """MLP that maps an observation to one logit per action: (batch, observation_dim) -> (batch, num_actions).  pi(a | s) = softmax(logits)."""

    def __init__(self, observation_dim, num_actions, hidden_size):
        super().__init__()
        # the same layers and attribute name as QNetwork (dqn_common.py); only the meaning of the outputs differs.
        # plot_q_values.py and plot_state_action_freq.py load policy_net.pt into a QNetwork, so the two must stay identical.
        self.network = nn.Sequential(
            nn.Linear(observation_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions),
        )

    def forward(self, observations):
        return self.network(observations.float())


# ============================================================================
# TRAINING
# ============================================================================

def train(args, penalty_type):
    """Trains one policy-gradient agent and writes its logs and trained network to <results_dir>/<env_id>__<exp_name>__<seed>__<timestamp>/.
    penalty_type: "none" or "stuck" (see the configuration section)."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)        # the actions are sampled with torch, so this seed makes a run repeatable
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- run folder and loggers ----
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.results_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # the settings of parse_args, the fixed hyperparameters, and the choice made by the entry script
    config = dict(
        vars(args),
        hidden_size=HIDDEN_SIZE, policy_learning_rate=POLICY_LEARNING_RATE, episodes_per_update=EPISODES_PER_UPDATE,
        penalty=PENALTY, penalty_type=penalty_type,
    )
    # parse_args also sets the epsilon schedule of the DQN agents.  A policy-gradient agent has no epsilon: it
    # explores by sampling its actions from the policy.
    del config["exploration_fraction"], config["end_epsilon"]
    with open(run_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)

    episode_file = open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8")
    metric_file = open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8")
    # episodic_return is the original environment reward; shaped_episodic_return is the reward the policy is
    # trained on (original reward + penalty).  The two are equal for pg_baseline.py.
    episode_writer = csv.DictWriter(episode_file, fieldnames=["global_step", "episodic_return", "shaped_episodic_return",
                                                              "episodic_length", "goal_reached"])
    metric_writer = csv.DictWriter(metric_file, fieldnames=["global_step", "policy_loss", "entropy", "mean_weight", "stuck_rate", "mean_penalty"])
    episode_writer.writeheader()
    metric_writer.writeheader()

    # ---- environment ----
    env = make_env(args.env_id, args.seed, args.action_set, args.max_steps)
    observation, _ = env.reset(seed=args.seed)
    observation_dim = int(np.prod(env.observation_space.shape))
    num_actions = env.action_space.n
    print(f"[{args.exp_name}] env={args.env_id}")
    print(f"[{args.exp_name}] State Space Size: {observation_dim} features")
    print(f"[{args.exp_name}] Action Space Size: {num_actions} actions {action_names(args.env_id, args.action_set, num_actions)}")
    print(f"[{args.exp_name}] device={device}")

    # ---- policy network ----
    policy_net = PolicyNetwork(observation_dim, num_actions, HIDDEN_SIZE).to(device)
    if args.load_model:
        print(f"[{args.exp_name}] Loading pre-trained policy from {args.load_model}")
        policy_net.load_state_dict(torch.load(args.load_model, map_location=device))
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=POLICY_LEARNING_RATE)

    # ---- counters ----
    # How often each action was taken in each (x, y, direction), split by task stage:
    # 0 = start, 1 = key picked up, 2 = door opened.  Environments without a key stay in stage 0.
    counts_shape = (env.unwrapped.width, env.unwrapped.height, 4, num_actions, 3)
    state_action_counts = np.zeros(counts_shape, dtype=np.int64)
    state_action_counts_last_half = np.zeros(counts_shape, dtype=np.int64)
    state_action_counts_last_quarter = np.zeros(counts_shape, dtype=np.int64)

    recent_goals = deque(maxlen=100)        # 1 / 0 per episode: goal reached
    recent_stuck = deque(maxlen=1000)       # 1 / 0 per step: observation unchanged
    recent_penalty = deque(maxlen=1000)     # penalty of each step
    best_goal_rate = 0.0
    has_picked_key = False
    has_opened_door = False
    last_policy_loss = np.nan
    last_entropy = np.nan
    last_mean_weight = np.nan

    # s_t, a_t, r_t (the original reward) and the penalty of the episode in progress.  The weight of an action depends
    # on the rest of its episode, so nothing can be learned from a step before its episode has ended.
    episode_observations, episode_actions, episode_rewards, episode_penalties = [], [], [], []
    # every step of the finished episodes that wait for the next gradient step: s_t, a_t and the weight of a_t
    batch_observations, batch_actions, batch_weights = [], [], []
    episodes_in_batch = 0

    progress_bar = tqdm(range(args.total_timesteps), desc=args.exp_name)
    for global_step in progress_bar:

        # ---- choose an action: sample a_t from pi(. | s_t) ----
        with torch.no_grad():       # log pi(a_t | s_t) is computed again, with its gradient, at the gradient step
            logits = policy_net(torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0))    # (1, num_actions)
        action = int(torch.distributions.Categorical(logits=logits).sample().item())

        # ---- count the (state, action) pair ----
        has_picked_key, has_opened_door = update_key_door_flags(env, has_picked_key, has_opened_door)
        if has_opened_door:
            stage = 2
        elif has_picked_key:
            stage = 1
        else:
            stage = 0
        agent_x, agent_y = env.unwrapped.agent_pos
        agent_direction = env.unwrapped.agent_dir
        state_action_counts[agent_x, agent_y, agent_direction, action, stage] += 1
        if global_step >= args.total_timesteps * 0.50:
            state_action_counts_last_half[agent_x, agent_y, agent_direction, action, stage] += 1
        if global_step >= args.total_timesteps * 0.75:
            state_action_counts_last_quarter[agent_x, agent_y, agent_direction, action, stage] += 1

        # ---- act ----
        next_observation, env_reward, terminated, truncated, _ = env.step(action)
        observation_unchanged = bool(np.array_equal(observation, next_observation))     # s - s' = 0, e.g. the agent walked into a wall

        # ---- penalty of this transition (zero or negative), added to the reward the policy learns from ----
        if penalty_type == "stuck" and observation_unchanged:
            penalty = PENALTY                           # r + PENALTY whenever the observation does not change
        else:
            penalty = 0.0                               # "none", or a "stuck" agent that moved: the environment reward r alone
        recent_stuck.append(float(observation_unchanged))
        recent_penalty.append(penalty)

        # ---- remember the step ----
        episode_observations.append(observation)
        episode_actions.append(action)
        episode_rewards.append(float(env_reward))
        episode_penalties.append(penalty)
        observation = next_observation

        # ---- end of episode: the weight of every action of the episode ----
        if terminated or truncated:
            episode_length = len(episode_rewards)           # T

            # Reward-to-go of step t: the sum of the rewards from step t to the end of the episode, filled from the
            # last step backwards.  It is computed twice:
            #   original_rewards_to_go[t] = r_t + r_{t+1} + ... + r_{T-1}                               (logged)
            #   weights[t]                = (r_t + penalty_t) + ... + (r_{T-1} + penalty_{T-1})         (learned from)
            # weights[t] is the weight of log pi(a_t | s_t) in the policy gradient.  Without a penalty (pg_baseline.py)
            # the two are equal.
            original_rewards_to_go = np.zeros(episode_length)       # (T,)
            weights = np.zeros(episode_length)                      # (T,)
            original_running_sum = 0.0
            shaped_running_sum = 0.0
            for t in reversed(range(episode_length)):
                original_running_sum += episode_rewards[t]
                shaped_running_sum += episode_rewards[t] + episode_penalties[t]
                original_rewards_to_go[t] = original_running_sum
                weights[t] = shaped_running_sum

            batch_observations.extend(episode_observations)
            batch_actions.extend(episode_actions)
            batch_weights.extend(weights)
            episodes_in_batch += 1

            # The reward is positive only on the step that reaches the goal.  (The episode return cannot be used:
            # with -0.01 per step it is negative for a goal reached after more than 100 steps.)
            reached_goal = env_reward > 0
            recent_goals.append(float(reached_goal))
            goal_rate = float(np.mean(recent_goals))
            best_goal_rate = max(best_goal_rate, goal_rate)

            episode_writer.writerow({
                "global_step": global_step,
                "episodic_return": original_rewards_to_go[0],    # reward-to-go of the first step = the sum of all original rewards of the episode
                "shaped_episodic_return": weights[0],            # the same sum of the shaped rewards
                "episodic_length": episode_length,
                "goal_reached": int(reached_goal),
            })
            episode_file.flush()
            progress_bar.set_postfix({
                "return": f"{original_rewards_to_go[0]:.2f}",
                "goal%": f"{goal_rate:.0%}",
                "best%": f"{best_goal_rate:.0%}",
            })

            if args.fixed_layout:
                observation, _ = env.reset(seed=args.seed)
            else:
                observation, _ = env.reset()
            has_picked_key = False
            has_opened_door = False
            episode_observations, episode_actions, episode_rewards, episode_penalties = [], [], [], []

        # ---- one gradient step after every EPISODES_PER_UPDATE episodes ----
        if episodes_in_batch == EPISODES_PER_UPDATE:
            observations_tensor = torch.tensor(np.array(batch_observations), dtype=torch.float32, device=device)    # (batch_steps, observation_dim)
            actions_tensor = torch.tensor(batch_actions, dtype=torch.int64, device=device)                          # (batch_steps,)
            weights_tensor = torch.tensor(np.array(batch_weights), dtype=torch.float32, device=device)              # (batch_steps,)

            log_probabilities = torch.log_softmax(policy_net(observations_tensor), dim=1)                           # (batch_steps, num_actions): log pi(. | s_t)
            log_probabilities_taken = log_probabilities.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)           # (batch_steps,): log pi(a_t | s_t)

            # Policy gradient:  grad J  ~  1/N * sum over the N episodes and their steps of  grad log pi(a_t | s_t) * weight_t
            # The optimizer minimises, so the loss is minus that sum.  The weights are plain numbers: no gradient flows through them.
            policy_loss = -(log_probabilities_taken * weights_tensor).sum() / EPISODES_PER_UPDATE

            optimizer.zero_grad()
            policy_loss.backward()
            # as for the DQN agents: a gradient whose norm is above MAX_GRADIENT_NORM is rescaled to that norm (same direction)
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), MAX_GRADIENT_NORM)
            optimizer.step()

            last_policy_loss = float(policy_loss.item())
            # entropy of pi(. | s_t), averaged over the batch: ln(num_actions) for a uniform policy, 0 for a deterministic one
            last_entropy = float(-(log_probabilities.exp() * log_probabilities).sum(dim=1).mean().item())
            last_mean_weight = float(weights_tensor.mean().item())

            batch_observations, batch_actions, batch_weights = [], [], []
            episodes_in_batch = 0

        # ---- periodic metrics ----
        if global_step % LOG_INTERVAL == 0:
            metric_writer.writerow({
                "global_step": global_step,
                "policy_loss": last_policy_loss,
                "entropy": last_entropy,
                "mean_weight": last_mean_weight,
                "stuck_rate": float(np.mean(recent_stuck)) if recent_stuck else 0.0,
                "mean_penalty": float(np.mean(recent_penalty)) if recent_penalty else 0.0,
            })
            metric_file.flush()

    # ---- save ----
    torch.save(policy_net.state_dict(), run_dir / "policy_net.pt")
    np.save(run_dir / "state_action_counts.npy", state_action_counts)
    np.save(run_dir / "state_action_counts_last_half.npy", state_action_counts_last_half)
    np.save(run_dir / "state_action_counts_last_quarter.npy", state_action_counts_last_quarter)
    episode_file.close()
    metric_file.close()
    env.close()
    print(f"Done. Results: {run_dir}")
