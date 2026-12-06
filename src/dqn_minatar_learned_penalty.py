"""MinAtar Double DQN with the learned penalty of the MiniGrid agents: a second network rates the change an action
makes to the 10x10 observation and filters the Q-values, a = argmax_a [Q(s, a) - penalty(s, s'_a)].  It is trained by
a policy gradient on the original reward with the Q-network as critic.  s'_a of every action comes from a copy of the
game (exact: the games are small Python objects).  --agent ddqn_baseline is the same Double DQN alone."""

import argparse
import copy
import csv
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minatar import Environment
from tqdm import tqdm


# ============================================================================
# CONFIGURATION
# ============================================================================
# Every hyperparameter is decided in this section; the command line only names the game, the agent, the seed and the
# number of steps.  The DQN values are those of the MinAtar paper (Young & Tian, 2019), with Adam as optimizer.

# Double DQN
LEARNING_RATE = 0.00025
GAMMA = 0.99
BUFFER_SIZE = 100_000               # replay buffer capacity, in transitions
BATCH_SIZE = 32
LEARNING_STARTS = 5000              # steps collected before the first update of either network
TRAIN_FREQUENCY = 1                 # one gradient step every env step
TARGET_NETWORK_FREQUENCY = 1000     # copy q_net -> target_net every this many env steps
EXPLORATION_FRACTION = 0.1          # epsilon falls linearly from 1.0 to END_EPSILON over this fraction of training
END_EPSILON = 0.1
MAX_EPISODE_STEPS = 10_000          # an episode is cut here (MinAtar games have no step limit of their own, except Freeway)

# Learned penalty (--agent ddqn_learned_penalty).  A second network, the penalty network, reads the change s - s'_a
# that action a makes to the observation and gives a number in (0, 1), rounded to the penalty of that action: 1 (held
# back) or 0.  The agent takes a = argmax_a [Q(s, a) - penalty(s, s'_a) * spread(s)], where spread(s) = max_a Q - min_a Q
# (the Q-values have no fixed range, so "1" is measured in units of the Q-value spread of the state: a held-back
# action falls to or below the lowest Q-value).  The Q-network learns from the original reward only; the penalty
# network is trained by a policy gradient on the original reward with the TARGET Q-network as critic (written out in
# train()).  Both networks have a target copy refreshed every TARGET_NETWORK_FREQUENCY steps: the target Q-network
# gives the TD targets and the critic of the penalty step, the target penalty network is the one the agent acts with.
PENALTY_INITIAL_LOGIT = -2.0        # logit of every transition before training: sigmoid(-2) = 0.12, so every penalty starts at 0
PENALTY_LR = 1e-3                   # Adam learning rate of the penalty network

MAX_GRADIENT_NORM = 10.0            # gradients are clipped to this norm before every optimizer step
LOG_INTERVAL = 1000                 # steps between two rows of metrics.csv
MINATAR_ACTION_NAMES = ["noop", "left", "up", "right", "down", "fire"]     # the 6 MinAtar actions, in every game


def parse_args():
    parser = argparse.ArgumentParser(description="MinAtar Double DQN with a learned penalty on the Q-values")
    parser.add_argument("--game", choices=["breakout", "freeway", "asterix", "seaquest", "space_invaders"], default="breakout")
    parser.add_argument("--agent", choices=["ddqn_baseline", "ddqn_learned_penalty"], default="ddqn_learned_penalty")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    args.exp_name = args.agent          # label of the run in folder names and plots
    args.env_id = f"minatar_{args.game}"
    return args


# ============================================================================
# ENVIRONMENT
# ============================================================================

def make_env(game, seed):
    """The MinAtar game without sticky actions, so that a copy of it predicts the next observation exactly."""
    env = Environment(game, sticky_action_prob=0.0)
    env.seed(seed)      # the game's own randomness (e.g. where enemies appear) is repeatable for a given seed
    return env


def observation_of(env):
    """The current observation as (channels, 10, 10) uint8 (MinAtar gives (10, 10, channels) booleans)."""
    return env.state().transpose(2, 0, 1).astype(np.uint8)


def next_observations_of_all_actions(env, num_actions):
    """The observation each action would produce from the current game state, (num_actions, channels, 10, 10) uint8:
    the counterpart of the MiniGrid transition table (s'_a of every action a), taken from copies of the game."""
    next_observations = []
    for action in range(num_actions):
        # the copy includes the game's random number generator, so it takes the same random choices as the real step
        env_copy = copy.deepcopy(env)
        env_copy.act(action)
        next_observations.append(observation_of(env_copy))
    return np.stack(next_observations)


# ============================================================================
# NETWORKS: the Q-network and the penalty network
# ============================================================================

class QNetwork(nn.Module):
    """The MinAtar-paper network: (batch, channels, 10, 10) -> (batch, num_actions) Q-values."""

    def __init__(self, num_channels, num_actions):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(num_channels, 16, 3, 1), nn.ReLU(), nn.Flatten(),     # (channels, 10, 10) -> (16, 8, 8) -> (1024,)
            nn.Linear(16 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, observations):
        return self.network(observations.float())


class TransitionPenaltyNetwork(nn.Module):
    """Rates a transition from the change s - s' of the observation: (batch, channels, 10, 10) in {-1, 0, 1} -> (batch,) in (0, 1)."""

    def __init__(self, num_channels):
        super().__init__()
        # the Q-network's layers with ONE output: the network never sees an action and never chooses one, it only
        # rates the change a transition made; the input is all zeros exactly when the action changed nothing
        self.network = nn.Sequential(
            nn.Conv2d(num_channels, 16, 3, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(16 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )
        # Output layer: zero weights and the bias PENALTY_INITIAL_LOGIT, so every transition starts at sigmoid(-2) = 0.12
        # (below 0.5: every penalty starts at 0)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, PENALTY_INITIAL_LOGIT)

    def forward(self, observation_changes):
        return torch.sigmoid(self.network(observation_changes.float()).squeeze(1))     # (batch, 1) -> (batch,)


def penalties_of_all_actions(penalty_net, observations, next_observations):
    """penalty(s, s'_a), 0 or 1, of every action a of every observation of the batch, (batch, num_actions), and the
    network's outputs in (0, 1) they were rounded from.  Carries the gradient of the penalty network.
    observations: (batch, channels, 10, 10); next_observations: (batch, num_actions, channels, 10, 10), both uint8 tensors."""
    batch_size, num_actions = next_observations.shape[:2]
    observation_changes = observations.float().unsqueeze(1) - next_observations.float()         # (batch, num_actions, channels, 10, 10): s - s'_a
    ratings = penalty_net(observation_changes.flatten(0, 1)).reshape(batch_size, num_actions)   # (batch, num_actions)
    # The penalty is the output rounded: 1 above 0.5 (the action is held back), else 0, so that the small differences
    # the network makes between ordinary actions cannot flip the argmax.  Rounding has a zero gradient everywhere;
    # straight-through estimator: the VALUE of `penalties` is the rounded number (the bracket is exactly 0), its
    # GRADIENT is that of `ratings`, so the network stays trainable.
    penalties = torch.round(ratings) + (ratings - ratings.detach())
    return penalties, ratings


def filtered_q_values(q_values, penalties):
    """Q(s, a) - penalty(s, s'_a) * spread(s): a held-back action falls to or below the lowest Q-value of the state.
    If every action is held back, all fall by the same amount and the argmax is unchanged."""
    spread = (q_values.max(dim=1).values - q_values.min(dim=1).values).detach().unsqueeze(1)     # (batch, 1), a plain number
    return q_values - penalties * spread


# ============================================================================
# REPLAY BUFFER
# ============================================================================

class ReplayBuffer:
    """Circular buffer of transitions (s, a, r, s', terminated) and, for the learned penalty, the observations all
    actions would have produced in s; sampled uniformly at random."""

    def __init__(self, capacity, observation_shape, num_actions, store_all_next_observations, device):
        self.capacity = capacity
        self.device = device
        self.position = 0       # where the next transition is written
        self.size = 0           # number of transitions stored so far (at most capacity)
        self.observations = np.zeros((capacity, *observation_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, *observation_shape), dtype=np.uint8)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        # s'_a for every action a (next_observations_of_all_actions)
        self.all_next_observations = np.zeros((capacity, num_actions, *observation_shape), dtype=np.uint8) if store_all_next_observations else None

    def add(self, observation, action, reward, next_observation, terminated, all_next_observations=None):
        self.observations[self.position] = observation
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_observations[self.position] = next_observation
        self.terminated[self.position] = terminated
        if self.all_next_observations is not None:
            self.all_next_observations[self.position] = all_next_observations
        self.position = (self.position + 1) % self.capacity      # wrap around: the oldest transition is overwritten
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """A random batch as tensors, each with batch_size as first dimension; all_next_observations is None for the baseline."""
        buffer_indices = np.random.randint(self.size, size=batch_size)      # uniform in 0 .. size - 1, with replacement
        all_next = torch.as_tensor(self.all_next_observations[buffer_indices], device=self.device) if self.all_next_observations is not None else None
        return (
            torch.as_tensor(self.observations[buffer_indices], device=self.device),
            torch.as_tensor(self.actions[buffer_indices], device=self.device),
            torch.as_tensor(self.rewards[buffer_indices], device=self.device),
            torch.as_tensor(self.next_observations[buffer_indices], device=self.device),
            torch.as_tensor(self.terminated[buffer_indices], device=self.device),
            all_next,
        )


# ============================================================================
# TRAINING
# ============================================================================

def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = make_env(args.game, args.seed)
    num_actions = env.num_actions()
    env.reset()
    observation = observation_of(env)
    observation_shape = observation.shape           # (channels, 10, 10)
    num_channels = observation_shape[0]
    print(f"[{args.exp_name}] {args.env_id}: observation {observation_shape}, actions {MINATAR_ACTION_NAMES}, "
          f"the game itself uses {[MINATAR_ACTION_NAMES[action] for action in env.minimal_action_set()]}  device={device}")

    # ---- run folder and loggers ----
    run_dir = Path(args.results_dir) / f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # the command-line settings and the fixed hyperparameters
    config = dict(
        vars(args),
        learning_rate=LEARNING_RATE, gamma=GAMMA, buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE, learning_starts=LEARNING_STARTS,
        train_frequency=TRAIN_FREQUENCY, target_network_frequency=TARGET_NETWORK_FREQUENCY,
        exploration_fraction=EXPLORATION_FRACTION, end_epsilon=END_EPSILON, max_episode_steps=MAX_EPISODE_STEPS,
        penalty_initial_logit=PENALTY_INITIAL_LOGIT, penalty_lr=PENALTY_LR,
    )
    with open(run_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)

    episode_file = open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8")
    metric_file = open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8")
    episode_writer = csv.DictWriter(episode_file, fieldnames=["global_step", "episodic_return", "episodic_length", "epsilon"])
    metric_writer = csv.DictWriter(metric_file, fieldnames=[
        "global_step", "epsilon", "td_loss", "q_value", "max_q",
        # learned penalty only (the meaning of each column is given where it is written, at the end of the loop)
        "penalty_no_change", "penalty_taken", "penalty_noop_like", "penalty_distinct", "noop_like_share",
        "penalty_flag_share", "penalty_changed_action_share", "penalty_loss",
    ])
    episode_writer.writeheader()
    metric_writer.writeheader()

    # ---- networks ----
    learned_penalty = args.agent == "ddqn_learned_penalty"
    q_net = QNetwork(num_channels, num_actions).to(device)
    target_net = QNetwork(num_channels, num_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(BUFFER_SIZE, observation_shape, num_actions, store_all_next_observations=learned_penalty, device=device)

    # ---- learned penalty: the penalty network and its target copy ----
    if learned_penalty:
        # penalty_net is trained; penalty_target_net is the copy the agent acts with, refreshed together with target_net,
        # so that the behaviour of the agent (and so the data the Q-network learns from) changes only at the refreshes
        penalty_net = TransitionPenaltyNetwork(num_channels).to(device)
        penalty_target_net = TransitionPenaltyNetwork(num_channels).to(device)
        penalty_target_net.load_state_dict(penalty_net.state_dict())
        penalty_optimizer = torch.optim.Adam(penalty_net.parameters(), lr=PENALTY_LR)
        # The penalty network trains from the first rewarded episode (until then the critic has seen nothing to judge
        # a step by) to the end of the epsilon decay: it learns from the random actions of that phase, and stays as it
        # is afterwards.
        reward_seen_once = False
        last_penalty_loss = float("nan")                # loss of the last policy-gradient step, for metrics.csv
        recent_rating_taken = deque(maxlen=1000)        # the network's output (0 to 1) for the transitions the agent made
        recent_rating_noop_like = deque(maxlen=1000)    # its output for the actions whose outcome equals that of NOOP (true no-ops in that state)
        recent_rating_distinct = deque(maxlen=1000)     # its output for the actions whose outcome differs from NOOP's
        recent_noop_like_share = deque(maxlen=1000)     # share of the actions whose outcome equals NOOP's, per greedy choice
        recent_flag_share = deque(maxlen=1000)          # share of the actions held back (penalty 1), per greedy choice
        recent_argmax_changed = deque(maxlen=1000)      # 1 / 0 per greedy choice: the penalties changed the argmax of the Q-values

    # ---- counters ----
    episode_return = 0.0
    episode_length = 0
    last_td_loss = float("nan")
    last_mean_q = 0.0
    last_max_q = 0.0
    decay_steps = EXPLORATION_FRACTION * args.total_timesteps      # epsilon reaches END_EPSILON after this many steps

    progress_bar = tqdm(range(args.total_timesteps), desc=args.exp_name)
    for global_step in progress_bar:

        # ---- s'_a of every action, from copies of the game ----
        if learned_penalty:
            all_next_observations = next_observations_of_all_actions(env, num_actions)      # (num_actions, channels, 10, 10)

        # ---- choose an action (epsilon-greedy) ----
        # epsilon falls on a straight line from 1.0 to END_EPSILON over decay_steps, then stays at END_EPSILON
        epsilon = max(END_EPSILON, 1.0 - (1.0 - END_EPSILON) * global_step / decay_steps)
        if random.random() < epsilon:
            action = random.randrange(num_actions)
        else:
            with torch.no_grad():
                observation_tensor = torch.as_tensor(observation, device=device).unsqueeze(0)       # (1, channels, 10, 10)
                q_values = q_net(observation_tensor)                                                 # (1, num_actions)
                if learned_penalty:
                    # a = argmax_a [ Q(s, a) - penalty(s, s'_a) * spread ]: the Q-values are learned from the original
                    # reward, the penalty of every action comes from the change its outcome s'_a makes to the observation
                    # the penalties are read from the target copy of the penalty network
                    penalties, ratings = penalties_of_all_actions(penalty_target_net, observation_tensor,
                                                                  torch.as_tensor(all_next_observations, device=device).unsqueeze(0))   # (1, num_actions) both
                    recent_argmax_changed.append(float(torch.argmax(filtered_q_values(q_values, penalties)).item() != torch.argmax(q_values).item()))
                    recent_flag_share.append(float(penalties.mean().item()))
                    # which actions lead to the same observation as NOOP (action 0): the true no-ops of this state
                    noop_like = (all_next_observations == all_next_observations[0]).reshape(num_actions, -1).all(axis=1)
                    recent_noop_like_share.append(float(noop_like.mean()))
                    rated = ratings[0].cpu().numpy()
                    recent_rating_noop_like.append(float(rated[noop_like].mean()))
                    if (~noop_like).any():
                        recent_rating_distinct.append(float(rated[~noop_like].mean()))
                    q_values = filtered_q_values(q_values, penalties)
                action = int(torch.argmax(q_values, dim=1).item())

        # ---- act ----
        env_reward, terminated = env.act(action)
        next_observation = observation_of(env)
        episode_length += 1
        truncated = episode_length >= MAX_EPISODE_STEPS and not terminated

        # ---- rate the transition the agent made ----
        if learned_penalty:
            with torch.no_grad():
                observation_change = torch.as_tensor(observation.astype(np.float32) - next_observation.astype(np.float32), device=device).unsqueeze(0)
                recent_rating_taken.append(float(penalty_net(observation_change).item()))

        # ---- store the transition ----
        # `terminated` is stored, not `terminated or truncated`: an episode cut by the step limit still bootstraps from s'.
        replay_buffer.add(observation, action, float(env_reward), next_observation, float(terminated),
                          all_next_observations if learned_penalty else None)
        observation = next_observation
        episode_return += float(env_reward)     # the original reward: the only reward there is for these agents

        # ---- end of episode ----
        if terminated or truncated:
            episode_writer.writerow({"global_step": global_step, "episodic_return": episode_return, "episodic_length": episode_length, "epsilon": epsilon})
            episode_file.flush()
            progress_bar.set_postfix({"return": f"{episode_return:.0f}", "length": episode_length, "eps": f"{epsilon:.2f}"})
            if learned_penalty and episode_return > 0:
                reward_seen_once = True
            env.reset()
            observation = observation_of(env)
            episode_return = 0.0
            episode_length = 0

        # ---- one gradient step on a replay batch: the Q-network (TD) and, while it trains, the penalty network (policy gradient) ----
        if global_step >= LEARNING_STARTS and global_step % TRAIN_FREQUENCY == 0:
            (batch_observations, batch_actions, batch_rewards, batch_next_observations,
             batch_terminated, batch_all_next_observations) = replay_buffer.sample(BATCH_SIZE)

            # Double DQN: y = r + gamma * Q_target(s', argmax_a Q_online(s', a)) * (1 - terminated); no gradient through the target
            with torch.no_grad():
                best_next_actions = q_net(batch_next_observations).argmax(dim=1, keepdim=True)                  # (batch, 1)
                next_q_values = target_net(batch_next_observations).gather(1, best_next_actions).squeeze(1)     # (batch,)
                td_target = batch_rewards + GAMMA * next_q_values * (1.0 - batch_terminated)
            # Q(s, a) of the actions that were taken: (batch, num_actions) -> (batch,)
            q_values_taken = q_net(batch_observations).gather(1, batch_actions.unsqueeze(1)).squeeze(1)
            td_loss = F.mse_loss(q_values_taken, td_target)
            optimizer.zero_grad()
            td_loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), MAX_GRADIENT_NORM)
            optimizer.step()
            last_td_loss = float(td_loss.item())
            last_mean_q = float(q_values_taken.mean().item())
            last_max_q = float(q_values_taken.max().item())

            if learned_penalty and reward_seen_once and global_step < decay_steps:
                # The penalty network is trained like a policy whose probabilities are the softmax of the numbers the
                # agent takes the argmax of, Q(s, a) - penalty(s, s'_a) * spread.  The Q-values are plain numbers in it
                # (stop-gradient): the only way to raise the probability of a good action is to lower its penalty, or
                # to raise the penalties of the other actions.  They come from the TARGET network, so that the critic
                # of the penalty network stands still between two refreshes, as the TD targets do.
                with torch.no_grad():
                    q_values = target_net(batch_observations)                                               # (batch, num_actions)
                    state_values = q_values.max(dim=1).values                                               # (batch,): V(s) = max_a Q(s, a)
                    next_state_values = target_net(batch_next_observations).max(dim=1).values               # (batch,): V(s')
                    # Advantage of the action taken: the one-step TD error of the original reward, r + gamma V(s') - V(s):
                    # about 0 for a step that did what the critic expected, negative for a step that did worse.
                    # Nothing follows a terminal step.
                    advantages = batch_rewards + GAMMA * next_state_values * (1.0 - batch_terminated) - state_values
                penalties, _ = penalties_of_all_actions(penalty_net, batch_observations, batch_all_next_observations)   # (batch, num_actions), with gradient
                log_policy = torch.log_softmax(filtered_q_values(q_values, penalties), dim=1)               # (batch, num_actions): log pi(. | s)
                log_policy_taken = log_policy.gather(1, batch_actions.unsqueeze(1)).squeeze(1)              # (batch,): log pi(a | s)
                # Policy gradient: raise log pi(a | s) in proportion to the advantage of a.  The optimizer minimises, hence the minus sign.
                penalty_loss = -(advantages * log_policy_taken).mean()
                penalty_optimizer.zero_grad()
                penalty_loss.backward()
                torch.nn.utils.clip_grad_norm_(penalty_net.parameters(), MAX_GRADIENT_NORM)
                penalty_optimizer.step()
                last_penalty_loss = float(penalty_loss.item())

        # ---- refresh the target networks ----
        if global_step % TARGET_NETWORK_FREQUENCY == 0:
            target_net.load_state_dict(q_net.state_dict())
            if learned_penalty:
                penalty_target_net.load_state_dict(penalty_net.state_dict())

        # ---- periodic metrics ----
        if global_step % LOG_INTERVAL == 0:
            metric_row = {"global_step": global_step, "epsilon": epsilon, "td_loss": last_td_loss, "q_value": last_mean_q, "max_q": last_max_q}
            if learned_penalty:
                with torch.no_grad():
                    # the network's output (0 to 1; the penalty is 1 above 0.5) for a transition that changes nothing (zero input)
                    metric_row["penalty_no_change"] = float(penalty_net(torch.zeros(1, *observation_shape, device=device)).item())
                # "" leaves the CSV cell empty while nothing of that kind has been seen
                metric_row["penalty_taken"] = float(np.mean(recent_rating_taken)) if recent_rating_taken else ""            # mean output for the transitions made
                metric_row["penalty_noop_like"] = float(np.mean(recent_rating_noop_like)) if recent_rating_noop_like else ""   # mean output for the actions with NOOP's outcome
                metric_row["penalty_distinct"] = float(np.mean(recent_rating_distinct)) if recent_rating_distinct else ""      # mean output for the other actions
                metric_row["noop_like_share"] = float(np.mean(recent_noop_like_share)) if recent_noop_like_share else ""       # share of actions with NOOP's outcome
                metric_row["penalty_flag_share"] = float(np.mean(recent_flag_share)) if recent_flag_share else ""              # share of actions held back
                metric_row["penalty_changed_action_share"] = float(np.mean(recent_argmax_changed)) if recent_argmax_changed else ""
                metric_row["penalty_loss"] = last_penalty_loss         # nan until the first step of the penalty network
            metric_writer.writerow(metric_row)
            metric_file.flush()

    # ---- save ----
    torch.save(q_net.state_dict(), run_dir / "q_net.pt")
    if learned_penalty:
        torch.save(penalty_net.state_dict(), run_dir / "penalty_net.pt")
    episode_file.close()
    metric_file.close()
    print(f"Done. Results: {run_dir}")


if __name__ == "__main__":
    train(parse_args())
