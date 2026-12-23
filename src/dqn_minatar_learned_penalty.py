"""MinAtar Double DQN with the learned penalty of the MiniGrid agents: a critic (a baseline agent in its own game,
original reward) runs beside an actor, a penalty network gives every transition and its action a score, the penalty
is -1 times that score, and the actor learns the reward plus that penalty.  After a warm-up without penalty the penalty
network (which maximises the critic's value of the actions the actor takes, with its scores held in [0, 1] and at 1
for transitions that changed nothing) and the actor train in turns.
--agent ddqn_baseline is the same Double DQN alone."""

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
EXPLORATION_FRACTION = 0.1          # epsilon falls from 1.0 to END_EPSILON over this fraction of training
END_EPSILON = 0.1
# epsilon = END + (1 - END) * (1 - progress) ** EXPLORATION_POWER: 0.5 is a square root, which stays above the straight
# line all the way (epsilon is still 0.7 of the way down at half the decay), as on MiniGrid
EXPLORATION_POWER = 0.5
MAX_EPISODE_STEPS = 10_000          # an episode is cut here (MinAtar games have no step limit of their own, except Freeway)

# Learned penalty (--agent ddqn_learned_penalty), the design of the MiniGrid agent (src/dqn_common.py).  Two agents run
# side by side, each in its own copy of the game, and a penalty network sits between them:
#   critic   a complete baseline agent: its own game, its own epsilon-greedy actions, its own replay buffer, the
#            ORIGINAL reward.  It never sees a penalty or a transition of the actor, and trains at every step.
#   penalty  a network that reads a transition as the stacked channels [s, s', s - s', s' - s] together with the
#            action a that made it (a one-hot vector) and gives it a score.  The score is the penalty size itself
#            (penalties_of_all_actions): the penalty of the action is PENALTY times it.  No sigmoid limits the
#            score (since 2026-12-22, as on MiniGrid); a term of the penalty network's loss keeps it between 0
#            and 1 instead (PENALTY_BOUND_WEIGHT, below).  The actions of a state are not tied to each
#            other: all of them can be free, or all of them penalised.  Its Adam learning rate is LEARNING_RATE,
#            as for the Q-networks.
#   actor    the agent that is evaluated: a Double DQN agent on the shaped reward.  Its own game, actions and replay
#            buffer; the buffer stores the shaped reward r + penalty(s, s').  Its TD target bootstraps from its own
#            target network, never from the critic, and no weights are ever copied from the critic.  Whenever its
#            penalties change (the start of each of its turns) its buffer is EMPTIED, so it only ever learns from
#            transitions that carry the current penalties.
# Schedule, in shares of the total timesteps:
#   0 .. PENALTY_START_FRACTION    warm-up: no penalty yet (the actor learns the original reward, as the critic does)
#   .. PENALTY_END_FRACTION        the penalty network and the actor train in turns of PENALTY_TURN_STEPS steps each,
#                                  the penalty network first: gradient steps on the states of batches of the ACTOR's
#                                  buffer, which maximise the critic's value of the action the actor takes under the
#                                  new penalties (written out in train()); the actor still acts but does not train.
#   .. 1                           the actor's turn goes on to the end
PENALTY = -1.0                      # the reward added to a fully penalised transition (a MinAtar point is worth +1)
PENALTY_START_FRACTION = 0.25
PENALTY_END_FRACTION = 0.75
PENALTY_TURN_STEPS = 10_000         # 10,000 gradient steps per turn (TRAIN_FREQUENCY 1)
# Score of every transition before training: the bias of the penalty network's output layer, whose weights start at
# zero.  Every penalty starts at -0.12: small, and the same for every action.  (The value the sigmoid gave the old
# start score of -2: sigmoid(-2) = 0.12.)
PENALTY_INITIAL_SCORE = 0.12
# The loss of the penalty network has two more terms besides the critic's value of the actor's action:
#   bound     the square of how far a score lies outside [0, 1] (0 for a score inside).  It replaces the sigmoid:
#             the penalty, PENALTY times the score, is kept between -1 and 0 by the loss and not by the network.
#   revision  the squared difference to 1 of the scores of a batch of stored (state, action) pairs whose action
#             changed nothing (s'_a = s), so that the network keeps the full penalty on them.
# Each is multiplied by its weight and added to the loss.
PENALTY_BOUND_WEIGHT = 1.0
PENALTY_REVISION_WEIGHT = 1.0
# The revision term draws from the last this many pairs with s'_a = s met in the actor's game.  They are kept apart
# from the actor's replay buffer, which is emptied at every actor turn.
UNCHANGED_PAIRS_KEPT = 10_000

MAX_GRADIENT_NORM = 10.0            # gradients are clipped to this norm before every optimizer step
LOG_INTERVAL = 1000                 # steps between two rows of metrics.csv
# Learned penalty: the state and the scores and penalties of all its actions are saved for at most this many steps of
# ONE episode of the actor, the first episode that starts in the second half of training (penalty_snapshot.npz,
# plot_penalty_snapshot.py)
SNAPSHOT_STEPS = 30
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


def transition_inputs(observations, next_observations):
    """The input of the penalty network for transitions s -> s': the channels of s, s', s - s' and s' - s stacked,
    (..., channels, 10, 10) and (..., channels, 10, 10) tensors -> (..., 4 * channels, 10, 10)."""
    observations = observations.float()
    next_observations = next_observations.float()
    return torch.cat([observations, next_observations, observations - next_observations, next_observations - observations], dim=-3)


class TransitionPenaltyNetwork(nn.Module):
    """Gives a transition [s, s', s - s', s' - s] (transition_inputs) and the action that made it a score:
    (batch, 4 * channels, 10, 10) and (batch, num_actions) -> (batch,), any real number."""

    def __init__(self, num_channels, num_actions):
        super().__init__()
        # The Q-network's layers with ONE output: the network rates one (transition, action) pair at a time, it does
        # not choose an action.  The convolution reads the transition; the one-hot action is joined to its output.
        # Layer normalisation after each hidden layer, as in the MiniGrid penalty network (src/dqn_common.py): for
        # each input on its own, the values of the layer are shifted and scaled to mean 0 and standard deviation 1
        # (then a learned scale and shift per value).  It keeps the scores smaller.
        self.convolution = nn.Sequential(nn.Conv2d(4 * num_channels, 16, 3, 1), nn.LayerNorm([16, 8, 8]), nn.ReLU(), nn.Flatten())   # (4 * channels, 10, 10) -> (16, 8, 8) -> (1024,)
        self.score_layers = nn.Sequential(
            nn.Linear(16 * 8 * 8 + num_actions, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 1),
        )
        # Output layer: zero weights and the bias PENALTY_INITIAL_SCORE, so every transition starts with the same
        # score whatever its input, and every penalty size at 0.12: the network starts without holding any action
        # back more than another.  No sigmoid follows: the score is the penalty size.
        nn.init.zeros_(self.score_layers[-1].weight)
        nn.init.constant_(self.score_layers[-1].bias, PENALTY_INITIAL_SCORE)

    def forward(self, transition_stacks, one_hot_actions):
        transition_features = self.convolution(transition_stacks.float())                      # (batch, 1024)
        score_inputs = torch.cat([transition_features, one_hot_actions], dim=1)                # (batch, 1024 + num_actions)
        return self.score_layers(score_inputs).squeeze(1)                                      # (batch, 1) -> (batch,): the score


def scores_of_all_actions(penalty_net, observations, next_observations):
    """The penalty network's score of (s, a, s'_a) for every action a of every observation of the batch: (batch, num_actions),
    any real numbers.  observations: (batch, channels, 10, 10); next_observations: (batch, num_actions, channels, 10, 10), both uint8 tensors."""
    batch_size, num_actions = next_observations.shape[:2]
    observations = observations.unsqueeze(1).expand(-1, num_actions, -1, -1, -1)                   # (batch, num_actions, channels, 10, 10): s, repeated per action
    # The network takes one (channels, 10, 10) stack per row, hence the flatten to (batch * num_actions, ...) and back.
    # Flattened row number batch_row * num_actions + a holds action a, so the one-hot actions are the identity
    # matrix (row a = one-hot vector of action a) repeated once per state: (batch * num_actions, num_actions)
    one_hot_actions = torch.eye(num_actions, device=observations.device).repeat(batch_size, 1)
    scores = penalty_net(transition_inputs(observations.flatten(0, 1), next_observations.flatten(0, 1)), one_hot_actions)
    return scores.reshape(batch_size, num_actions)


def penalties_of_all_actions(penalty_net, observations, next_observations):
    """penalty(s, a, s'_a) of every action a of every observation of the batch: (batch, num_actions).
    Each one is PENALTY times the score of its own action: between -1 and 0 as far as the bound term of the loss holds
    the scores in [0, 1] (nothing clamps them here).
    observations: (batch, channels, 10, 10); next_observations: (batch, num_actions, channels, 10, 10), both uint8 tensors.
    Carries the gradient of the penalty network."""
    # The score of each action is its penalty size.  The sizes of a state are not tied to each other and need not
    # add up to anything: all of them can be near 0, or all near 1.
    # (s'_a of every action is known here, from the copy of the game, so no action is left out.)
    penalty_sizes = scores_of_all_actions(penalty_net, observations, next_observations)             # (batch, num_actions)
    return PENALTY * penalty_sizes


# ============================================================================
# REPLAY BUFFER
# ============================================================================

class ReplayBuffer:
    """Circular buffer of transitions (s, a, r, s', terminated) and, for the learned penalty, the observations all
    actions would have produced in s; sampled uniformly at random.  r is the reward the agent learns from (with its
    penalty, if any)."""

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

    def clear(self):
        """Forgets every stored transition."""
        self.position = 0
        self.size = 0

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

def td_update(q_net, target_net, optimizer, observations, actions, rewards, next_observations, terminated):
    """One Double DQN step of q_net on a batch.  Returns the loss, and the mean and the maximum of Q(s, a) of the
    actions taken.  Used for the baseline's Q-network, and for the critic and the actor of the learned-penalty agent
    (which differ only in the rewards they are given)."""
    # y = r + gamma * Q_target(s', argmax_a Q_online(s', a)) * (1 - terminated); no gradient flows through the target
    with torch.no_grad():
        best_next_actions = q_net(next_observations).argmax(dim=1, keepdim=True)                  # (batch, 1)
        next_q_values = target_net(next_observations).gather(1, best_next_actions).squeeze(1)     # (batch,)
        td_target = rewards + GAMMA * next_q_values * (1.0 - terminated)
    # Q(s, a) of the actions that were taken: (batch, num_actions) -> (batch,)
    q_values_taken = q_net(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
    td_loss = F.mse_loss(q_values_taken, td_target)
    optimizer.zero_grad()
    td_loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), MAX_GRADIENT_NORM)
    optimizer.step()
    return float(td_loss.item()), float(q_values_taken.mean().item()), float(q_values_taken.max().item())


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
        exploration_fraction=EXPLORATION_FRACTION, end_epsilon=END_EPSILON, exploration_power=EXPLORATION_POWER, max_episode_steps=MAX_EPISODE_STEPS,
        penalty=PENALTY, penalty_start_fraction=PENALTY_START_FRACTION, penalty_end_fraction=PENALTY_END_FRACTION,
        penalty_turn_steps=PENALTY_TURN_STEPS, penalty_initial_score=PENALTY_INITIAL_SCORE,
        penalty_bound_weight=PENALTY_BOUND_WEIGHT, penalty_revision_weight=PENALTY_REVISION_WEIGHT, unchanged_pairs_kept=UNCHANGED_PAIRS_KEPT,
    )
    with open(run_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)

    episode_file = open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8")
    metric_file = open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8")
    # episodic_return is the original reward; shaped_episodic_return adds the learned penalties (equal for the baseline)
    episode_writer = csv.DictWriter(episode_file, fieldnames=["global_step", "episodic_return", "shaped_episodic_return", "episodic_length", "epsilon"])
    # Both files describe the agent that is evaluated (learned penalty: the actor); the critic's own numbers are the
    # three critic_ columns
    metric_writer = csv.DictWriter(metric_file, fieldnames=[
        "global_step", "epsilon", "td_loss", "q_value", "max_q",
        # learned penalty only (the meaning of each column is given where it is written, at the end of the loop)
        "penalty_no_change", "penalty_taken", "penalty_greedy", "penalty_noop_like", "penalty_distinct", "noop_like_share",
        "penalty_loss", "critic_td_loss", "critic_q_value", "critic_episodic_return",
    ])
    episode_writer.writeheader()
    metric_writer.writeheader()

    # ---- networks ----
    # q_net is trained and chooses the actions; target_net is its periodically refreshed copy for the TD targets.
    # (For the learned penalty q_net, target_net and replay_buffer are the ACTOR's; the critic is created below.)
    learned_penalty = args.agent == "ddqn_learned_penalty"
    q_net = QNetwork(num_channels, num_actions).to(device)
    target_net = QNetwork(num_channels, num_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(BUFFER_SIZE, observation_shape, num_actions, store_all_next_observations=learned_penalty, device=device)

    # ---- learned penalty: the critic (a second, baseline agent) and the penalty network ----
    if learned_penalty:
        # The critic is a baseline agent of its own: its own game, Q-network (own random weights) and replay buffer.
        # Nothing of the actor reaches it, so a wrong penalty cannot damage it.
        critic_env = make_env(args.game, args.seed + 1)     # another seed than the actor's game: its own random events
        critic_env.reset()
        critic_observation = observation_of(critic_env)
        critic_net = QNetwork(num_channels, num_actions).to(device)
        critic_target_net = QNetwork(num_channels, num_actions).to(device)
        critic_target_net.load_state_dict(critic_net.state_dict())
        critic_optimizer = torch.optim.Adam(critic_net.parameters(), lr=LEARNING_RATE)
        # the critic's own transitions with the original reward (it needs no s'_a of the other actions)
        critic_buffer = ReplayBuffer(BUFFER_SIZE, observation_shape, num_actions, store_all_next_observations=False, device=device)
        critic_episode_return = 0.0
        critic_episode_length = 0
        recent_critic_returns = deque(maxlen=100)       # return of the critic's recent episodes, for metrics.csv
        # penalty_net is trained in its turns; penalty_target_net holds the penalties the actor learns in its turn
        # (a snapshot of penalty_net taken when that turn starts; the two are equal throughout the actor's turn)
        penalty_net = TransitionPenaltyNetwork(num_channels, num_actions).to(device)
        penalty_target_net = TransitionPenaltyNetwork(num_channels, num_actions).to(device)
        penalty_target_net.load_state_dict(penalty_net.state_dict())
        penalty_optimizer = torch.optim.Adam(penalty_net.parameters(), lr=LEARNING_RATE)       # the Q-networks' learning rate
        # The (state, action) pairs of the actor's game whose action changed nothing (s'_a = s), for the revision term
        # of the penalty network's loss: the last UNCHANGED_PAIRS_KEPT of them
        unchanged_observations = np.zeros((UNCHANGED_PAIRS_KEPT, *observation_shape), dtype=np.uint8)   # the observation of s
        unchanged_actions = np.zeros(UNCHANGED_PAIRS_KEPT, dtype=np.int64)                              # the action a
        num_unchanged_pairs = 0                         # pairs met so far; pair number n is written at row n % UNCHANGED_PAIRS_KEPT
        penalty_start_step = PENALTY_START_FRACTION * args.total_timesteps      # the warm-up (no penalty) ends here
        penalty_end_step = PENALTY_END_FRACTION * args.total_timesteps          # the turns end here; the actor trains on
        previous_phase = "warm-up"                      # phase of the previous step (see the loop)
        print(f"[{args.exp_name}] learned penalty: no penalty until step {penalty_start_step:.0f}, then turns of "
              f"{PENALTY_TURN_STEPS} steps until step {penalty_end_step:.0f}; the penalty of an action is {PENALTY} times its "
              f"own score, with no sigmoid (every score starts at {PENALTY_INITIAL_SCORE}; a loss term of weight {PENALTY_BOUND_WEIGHT} "
              f"keeps the scores in [0, 1], another of weight {PENALTY_REVISION_WEIGHT} keeps the pairs that changed nothing at score 1)")
        last_penalty_loss = float("nan")                # loss of the last policy-gradient step, for metrics.csv
        last_critic_td_loss = float("nan")              # TD loss and mean Q(s, a) of the critic's last step
        last_critic_mean_q = 0.0
        recent_rating_no_change = deque(maxlen=1000)    # the penalty size (0 to 1) of the transitions the agent made that changed nothing
        recent_rating_taken = deque(maxlen=1000)        # of all the transitions the agent made
        recent_rating_greedy = deque(maxlen=1000)       # of the transitions made by a greedy choice
        recent_rating_noop_like = deque(maxlen=1000)    # of the actions whose outcome equals that of NOOP (true no-ops in that state)
        recent_rating_distinct = deque(maxlen=1000)     # of the actions whose outcome differs from NOOP's
        recent_noop_like_share = deque(maxlen=1000)     # share of the actions whose outcome equals NOOP's, per greedy choice
        # Snapshot of the penalties for plot_penalty_snapshot.py: one list entry per recorded step (see SNAPSHOT_STEPS)
        snapshot_observations = []                      # the observation of the state s, (channels, 10, 10) each
        snapshot_raw_scores = []                        # the scores of all actions of the state, (num_actions,) each
        snapshot_penalty_sizes = []                     # the penalty sizes: the same scores (kept from when a sigmoid came between)
        snapshot_actions = []                           # the action the actor took
        snapshot_greedy = []                            # whether that action was the greedy one (False: a random action)
        snapshot_started = False                        # True from the first step of the recorded episode
        snapshot_finished = False                       # True once SNAPSHOT_STEPS steps are recorded or that episode has ended

    # ---- counters ----
    episode_return = 0.0                    # sum of the original reward
    shaped_episode_return = 0.0             # sum of original reward + penalty (learned penalty)
    episode_length = 0
    last_td_loss = float("nan")
    last_mean_q = 0.0
    last_max_q = 0.0
    decay_steps = EXPLORATION_FRACTION * args.total_timesteps      # epsilon reaches END_EPSILON after this many steps

    progress_bar = tqdm(range(args.total_timesteps), desc=args.exp_name)
    for global_step in progress_bar:

        # ---- learned penalty: which networks train at this step (the critic trains at every step) ----
        if learned_penalty:
            if global_step < penalty_start_step:
                phase = "warm-up"           # no penalty yet: the actor learns the original reward
            elif global_step >= penalty_end_step:
                phase = "actor"             # after the turns the actor trains on to the end
            else:
                # turns of PENALTY_TURN_STEPS steps, counted from the end of the warm-up: 0, 2, 4, ... are the
                # penalty network's, 1, 3, 5, ... the actor's
                turn_number = int((global_step - penalty_start_step) // PENALTY_TURN_STEPS)
                phase = "penalty" if turn_number % 2 == 0 else "actor"
            if phase == "actor" and previous_phase != "actor":
                # An actor turn starts: from here on the actor's reward carries the penalties the penalty network has
                # just been trained to give.  The actor keeps its own weights; nothing is copied from the critic.
                penalty_target_net.load_state_dict(penalty_net.state_dict())
                # Every transition in the actor's buffer was stored with the previous penalties: all are dropped, so
                # that the buffer only ever holds transitions with the current ones.
                replay_buffer.clear()
            if phase != "warm-up" and previous_phase == "warm-up":
                progress_bar.write(f"[{args.exp_name}] step {global_step}: warm-up over, the penalty network's first turn starts; "
                                   f"{num_unchanged_pairs} (state, action) pairs that changed nothing met so far")
            previous_phase = phase

            # s'_a of every action, from copies of the actor's game: stored with the transition for the penalty network's steps
            all_next_observations = next_observations_of_all_actions(env, num_actions)      # (num_actions, channels, 10, 10)
            # Every action that would change nothing here (s'_a = s) is kept for the revision term, whether or not the
            # actor takes it
            for possible_action in range(num_actions):
                if np.array_equal(all_next_observations[possible_action], observation):
                    row = num_unchanged_pairs % UNCHANGED_PAIRS_KEPT        # once full, the oldest pair is overwritten
                    unchanged_observations[row] = observation
                    unchanged_actions[row] = possible_action
                    num_unchanged_pairs += 1

        # ---- choose an action (epsilon-greedy) ----
        # epsilon falls from 1.0 to END_EPSILON as (1 - progress) ** EXPLORATION_POWER over decay_steps, then stays there
        decay_progress = min(global_step / decay_steps, 1.0)
        epsilon = END_EPSILON + (1.0 - END_EPSILON) * (1.0 - decay_progress) ** EXPLORATION_POWER
        action_is_greedy = random.random() >= epsilon
        if not action_is_greedy:
            action = random.randrange(num_actions)
        else:
            with torch.no_grad():
                observation_tensor = torch.as_tensor(observation, device=device).unsqueeze(0)       # (1, channels, 10, 10)
                q_values = q_net(observation_tensor)                                                 # (1, num_actions)
                # every agent takes argmax_a Q(s, a); the actor's Q-values already contain the learned penalties
                action = int(torch.argmax(q_values, dim=1).item())
                if learned_penalty:
                    # diagnostics: the penalty size (0 to 1) of every action of this state
                    ratings = penalties_of_all_actions(penalty_net, observation_tensor, torch.as_tensor(all_next_observations, device=device).unsqueeze(0)) / PENALTY   # (1, num_actions)
                    # which actions lead to the same observation as NOOP (action 0): the true no-ops of this state
                    noop_like = (all_next_observations == all_next_observations[0]).reshape(num_actions, -1).all(axis=1)
                    recent_noop_like_share.append(float(noop_like.mean()))
                    rated = ratings[0].cpu().numpy()
                    recent_rating_noop_like.append(float(rated[noop_like].mean()))
                    if (~noop_like).any():
                        recent_rating_distinct.append(float(rated[~noop_like].mean()))

        # ---- act ----
        env_reward, terminated = env.act(action)
        next_observation = observation_of(env)
        episode_length += 1
        truncated = episode_length >= MAX_EPISODE_STEPS and not terminated

        # ---- penalty of the transition the agent made, and the training network's rating of it for the metrics ----
        penalty = 0.0
        if learned_penalty:
            with torch.no_grad():
                observation_tensor = torch.as_tensor(observation, device=device).unsqueeze(0)                    # (1, channels, 10, 10)
                # s'_a of every action.  Only the penalty of the action taken goes into the reward; those of the other
                # actions are for the snapshot below
                all_next_tensor = torch.as_tensor(all_next_observations, device=device).unsqueeze(0)             # (1, num_actions, channels, 10, 10)
                # The penalty of this transition, stored with it: that of the snapshot taken when the actor's turn
                # started (it stays the same through the penalty turn that follows); none in the warm-up
                if phase != "warm-up":
                    penalty = float(penalties_of_all_actions(penalty_target_net, observation_tensor, all_next_tensor)[0, action].item())
                # the penalty size (0 to 1) the network in training gives this transition, for the metrics
                rating = float(penalties_of_all_actions(penalty_net, observation_tensor, all_next_tensor)[0, action].item() / PENALTY)
                # ---- snapshot from the middle of training: the scores behind the penalties of one episode ----
                # episode_length was just raised, so it is 1 here on the first step of an episode
                if not snapshot_started and episode_length == 1 and global_step >= args.total_timesteps // 2:
                    snapshot_started = True
                if snapshot_started and not snapshot_finished:
                    snapshot_observations.append(observation.copy())        # `observation` is still s here
                    # penalty_target_net: the network whose penalties the actor's reward carries at this step
                    snapshot_raw_scores.append(scores_of_all_actions(penalty_target_net, observation_tensor, all_next_tensor)[0].cpu().numpy())
                    snapshot_penalty_sizes.append((penalties_of_all_actions(penalty_target_net, observation_tensor, all_next_tensor)[0] / PENALTY).cpu().numpy())
                    snapshot_actions.append(action)
                    snapshot_greedy.append(action_is_greedy)
                    snapshot_finished = len(snapshot_actions) == SNAPSHOT_STEPS or terminated or truncated
                    if snapshot_finished:
                        # Written now and not at the end of training, so that a run that is stopped later still has it;
                        # one row per recorded step.
                        # env.env.channels: the game's own {channel name: channel number}, e.g. {"paddle": 0, "ball": 1, ...}
                        channel_names = sorted(env.env.channels, key=env.env.channels.get)
                        # known: all True, because the game copies give s'_a of every action (the MiniGrid file has False entries)
                        np.savez_compressed(run_dir / "penalty_snapshot.npz", observations=np.array(snapshot_observations), channel_names=np.array(channel_names),
                                            raw_scores=np.array(snapshot_raw_scores), penalty_sizes=np.array(snapshot_penalty_sizes),
                                            known=np.ones((len(snapshot_actions), num_actions), dtype=bool), actions=np.array(snapshot_actions),
                                            greedy=np.array(snapshot_greedy), action_names=np.array(MINATAR_ACTION_NAMES))
            recent_rating_taken.append(rating)
            if action_is_greedy:
                recent_rating_greedy.append(rating)
            if np.array_equal(observation, next_observation):
                recent_rating_no_change.append(rating)

        # ---- store the transition ----
        # `terminated` is stored, not `terminated or truncated`: an episode cut by the step limit still bootstraps from s'.
        # The reward the agent learns from is stored, r + penalty (the penalty is 0 for the baseline).
        replay_buffer.add(observation, action, float(env_reward) + penalty, next_observation, float(terminated),
                          all_next_observations if learned_penalty else None)
        observation = next_observation
        episode_return += float(env_reward)
        shaped_episode_return += float(env_reward) + penalty

        # ---- end of episode ----
        if terminated or truncated:
            episode_writer.writerow({"global_step": global_step, "episodic_return": episode_return, "shaped_episodic_return": shaped_episode_return,
                                     "episodic_length": episode_length, "epsilon": epsilon})
            episode_file.flush()
            progress_bar.set_postfix({"return": f"{episode_return:.0f}", "length": episode_length, "eps": f"{epsilon:.2f}"})
            env.reset()
            observation = observation_of(env)
            episode_return = 0.0
            shaped_episode_return = 0.0
            episode_length = 0

        # ---- learned penalty: the critic's own step, in its own game, exactly as a baseline agent ----
        if learned_penalty:
            if random.random() < epsilon:           # the same epsilon schedule as the actor's
                critic_action = random.randrange(num_actions)
            else:
                with torch.no_grad():
                    critic_observation_tensor = torch.as_tensor(critic_observation, device=device).unsqueeze(0)     # (1, channels, 10, 10)
                    critic_action = int(torch.argmax(critic_net(critic_observation_tensor), dim=1).item())
            critic_reward, critic_terminated = critic_env.act(critic_action)
            critic_next_observation = observation_of(critic_env)
            critic_buffer.add(critic_observation, critic_action, float(critic_reward), critic_next_observation, float(critic_terminated))
            critic_observation = critic_next_observation
            critic_episode_return += float(critic_reward)
            critic_episode_length += 1
            if critic_terminated or critic_episode_length >= MAX_EPISODE_STEPS:
                recent_critic_returns.append(critic_episode_return)
                critic_env.reset()
                critic_observation = observation_of(critic_env)
                critic_episode_return = 0.0
                critic_episode_length = 0

        # ---- one gradient step on a replay batch ----
        if global_step >= LEARNING_STARTS and global_step % TRAIN_FREQUENCY == 0:
            if learned_penalty:
                # ---- critic: a TD step on the ORIGINAL reward, on a batch of ITS OWN buffer, in every phase ----
                (critic_batch_observations, critic_batch_actions, critic_batch_rewards, critic_batch_next_observations,
                 critic_batch_terminated, _) = critic_buffer.sample(BATCH_SIZE)
                last_critic_td_loss, last_critic_mean_q, _ = td_update(
                    critic_net, critic_target_net, critic_optimizer, critic_batch_observations, critic_batch_actions,
                    critic_batch_rewards, critic_batch_next_observations, critic_batch_terminated)

            # The actor's buffer is emptied whenever its penalties change: no step until it holds one batch again.
            # (The baseline's buffer is never emptied.)
            if not learned_penalty or replay_buffer.size >= BATCH_SIZE:
                # a batch of the evaluated agent's own transitions; batch_rewards holds the penalty, if any
                (batch_observations, batch_actions, batch_rewards, batch_next_observations,
                 batch_terminated, batch_all_next_observations) = replay_buffer.sample(BATCH_SIZE)

                if not learned_penalty or phase != "penalty":
                    # ---- baseline, and the actor outside the penalty network's turns: a TD step ----
                    # y = stored reward + gamma * Q_target(s', argmax_a Q(s', a)).  For the actor the stored reward is
                    # r + penalty(s, s'), and Q, Q_target are its own networks: the critic takes no part in its target.
                    last_td_loss, last_mean_q, last_max_q = td_update(
                        q_net, target_net, optimizer, batch_observations, batch_actions, batch_rewards, batch_next_observations, batch_terminated)
                else:
                    # ---- penalty network: a gradient step on the states of a batch of the actor's buffer, in its turns ----
                    with torch.no_grad():
                        # The critic's value of every action, on the original reward: the critic knows nothing of
                        # penalties.  (Its target copy, which stands still between two refreshes.)
                        critic_q_values = critic_target_net(batch_observations)                                # (batch, num_actions): Q_critic(s, a)
                        actor_q_values = q_net(batch_observations)                                             # (batch, num_actions): the frozen actor
                        old_penalties = penalties_of_all_actions(penalty_target_net, batch_observations, batch_all_next_observations)   # (batch, num_actions): what the frozen actor learned
                    # The scores being trained (with gradient): the penalty size of every action of every state
                    new_scores = scores_of_all_actions(penalty_net, batch_observations, batch_all_next_observations)   # (batch, num_actions)
                    # Their penalties (what penalties_of_all_actions returns).  Each is PENALTY times its own score, so
                    # the network can change the penalty of one action of a state without changing those of the others.
                    new_penalties = PENALTY * new_scores                                                       # (batch, num_actions)
                    # The actor's Q-values under the NEW penalties.  The actor was trained on rewards that held the old
                    # penalty, so its Q(s, a) already contains old penalty(s, s'_a) for the first step: that one is
                    # taken out and the new one put in, otherwise the penalty of the step would be counted twice.
                    # When a turn starts old = new, and these are exactly the actor's Q-values.
                    shaped_q_values = actor_q_values - old_penalties + new_penalties                           # (batch, num_actions)
                    # The actor takes the argmax of these values.  The argmax has no gradient, so its soft version
                    # stands in for it: the softmax, the probability of each action being the one the actor takes.
                    # It does not change when the same amount is added to every action of a state, so the loss below
                    # only sets the DIFFERENCES between the penalties of a state, never their common level.
                    actor_policy = torch.softmax(shaped_q_values, dim=1)                                       # (batch, num_actions): pi(a | s)
                    # What the penalty network maximises: the critic's value of the action the actor takes
                    critic_value_of_actor = (actor_policy * critic_q_values).sum(dim=1)                        # (batch,): sum_a pi(a | s) Q_critic(s, a)

                    # Bound term: how far each score lies outside [0, 1], squared.  relu(-score) is the distance below
                    # 0, relu(score - 1) the distance above 1; both are 0 for a score inside, which then gets no
                    # gradient from this term.
                    distance_outside = torch.relu(-new_scores) + torch.relu(new_scores - 1.0)                  # (batch, num_actions)
                    bound_loss = distance_outside.square().mean()

                    # Revision term: a batch of the stored pairs whose action changed nothing (s'_a = s) is pulled to
                    # score 1, the full penalty.  0 while no such pair has been met.
                    revision_loss = torch.zeros((), device=device)
                    if num_unchanged_pairs > 0:
                        pair_rows = np.random.randint(min(num_unchanged_pairs, UNCHANGED_PAIRS_KEPT), size=BATCH_SIZE)      # (batch,): rows in use
                        revision_observations = torch.as_tensor(unchanged_observations[pair_rows], device=device)           # (batch, channels, 10, 10)
                        revision_one_hot_actions = F.one_hot(torch.as_tensor(unchanged_actions[pair_rows], device=device), num_actions).float()   # (batch, num_actions)
                        # s' = s, so the same observations are given as s and as s'
                        revision_scores = penalty_net(transition_inputs(revision_observations, revision_observations), revision_one_hot_actions)   # (batch,)
                        revision_loss = (revision_scores - 1.0).square().mean()

                    # the optimizer minimises, hence the minus sign in front of the critic's value
                    penalty_loss = -critic_value_of_actor.mean() + PENALTY_BOUND_WEIGHT * bound_loss + PENALTY_REVISION_WEIGHT * revision_loss
                    penalty_optimizer.zero_grad()
                    penalty_loss.backward()
                    torch.nn.utils.clip_grad_norm_(penalty_net.parameters(), MAX_GRADIENT_NORM)
                    penalty_optimizer.step()
                    last_penalty_loss = float(penalty_loss.item())

        # ---- refresh the target networks ----
        if global_step % TARGET_NETWORK_FREQUENCY == 0:
            target_net.load_state_dict(q_net.state_dict())
            if learned_penalty:
                critic_target_net.load_state_dict(critic_net.state_dict())

        # ---- periodic metrics ----
        if global_step % LOG_INTERVAL == 0:
            metric_row = {"global_step": global_step, "epsilon": epsilon, "td_loss": last_td_loss, "q_value": last_mean_q, "max_q": last_max_q}
            if learned_penalty:
                # the mean penalty size (0 to 1; the penalty is PENALTY times it) the network gives recent transitions of
                # each kind; "" leaves the CSV cell empty while nothing of that kind has been seen
                metric_row["penalty_no_change"] = float(np.mean(recent_rating_no_change)) if recent_rating_no_change else ""   # transitions made that changed nothing
                metric_row["penalty_taken"] = float(np.mean(recent_rating_taken)) if recent_rating_taken else ""            # all transitions made
                metric_row["penalty_greedy"] = float(np.mean(recent_rating_greedy)) if recent_rating_greedy else ""         # transitions made by a greedy choice
                metric_row["penalty_noop_like"] = float(np.mean(recent_rating_noop_like)) if recent_rating_noop_like else ""   # mean penalty size of the actions with NOOP's outcome
                metric_row["penalty_distinct"] = float(np.mean(recent_rating_distinct)) if recent_rating_distinct else ""      # mean penalty size of the other actions
                metric_row["noop_like_share"] = float(np.mean(recent_noop_like_share)) if recent_noop_like_share else ""       # share of actions with NOOP's outcome
                metric_row["penalty_loss"] = last_penalty_loss         # nan until the first step of the penalty network
                metric_row["critic_td_loss"] = last_critic_td_loss
                metric_row["critic_q_value"] = last_critic_mean_q
                metric_row["critic_episodic_return"] = float(np.mean(recent_critic_returns)) if recent_critic_returns else ""   # the critic's own last 100 episodes
            metric_writer.writerow(metric_row)
            metric_file.flush()

    # ---- save ----
    torch.save(q_net.state_dict(), run_dir / "q_net.pt")
    if learned_penalty:
        torch.save(critic_net.state_dict(), run_dir / "critic_net.pt")
        torch.save(penalty_net.state_dict(), run_dir / "penalty_net.pt")
        print(f"[{args.exp_name}] (state, action) pairs that changed nothing met in the actor's game: {num_unchanged_pairs}")
    episode_file.close()
    metric_file.close()
    print(f"Done. Results: {run_dir}")


if __name__ == "__main__":
    train(parse_args())
