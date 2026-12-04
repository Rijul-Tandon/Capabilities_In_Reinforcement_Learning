"""The DQN / Double DQN trainer shared by all MiniGrid agents: configuration, environment, Q-network, replay buffer
and training loop.  The entry scripts (dqn_vanilla.py, ddqn_*.py) choose the TD target and the penalty type and
call train().  The learned penalty (ddqn_learned_penalty.py) is a second network that filters the Q-values."""

import argparse
import csv
import json
import random
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401  (importing it registers the MiniGrid environments with gymnasium)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


# ============================================================================
# CONFIGURATION
# ============================================================================
# Every hyperparameter of the DQN agents is decided in this section and nowhere else: the constants are the same in
# every run, and parse_args sets the three settings that depend on the grid size.  The policy-gradient agents use the
# environment, HIDDEN_SIZE, LOG_INTERVAL, MAX_GRADIENT_NORM, PENALTY and parse_args from here; their own two settings
# are in the configuration section of pg_common.py.

# Q-learning
LEARNING_RATE = 0.00171
GAMMA = 0.95                        # discount factor
HIDDEN_SIZE = 256                   # units in each of the two hidden layers
BUFFER_SIZE = 30000                 # replay buffer capacity, in transitions
BATCH_SIZE = 128
LEARNING_STARTS = 2000              # steps collected before the first update
TRAIN_FREQUENCY = 10                # one gradient step every this many env steps
TARGET_NETWORK_FREQUENCY = 264      # copy q_net -> target_net every this many env steps

# Exploration (epsilon-greedy): epsilon decays linearly from START_EPSILON to the end epsilon of the grid size (parse_args)
START_EPSILON = 1.0

# Manual penalty of the reward-shaped agents.  This line is the only place that decides its size.
#   ddqn_reward_shaping.py: PENALTY is added to the reward whenever the observation does not change (s - s' = 0)
#   pg_reward_shaping.py:   the same rule for the policy-gradient agent (pg_common.py)
PENALTY = -1.0

# Learned penalty (ddqn_learned_penalty.py).  A second MLP, the penalty network, reads the change s - s' that a
# transition makes to the observation and gives a number in (0, 1), which is rounded to the penalty of that
# transition: 1 (the action is held back) or 0.  The agent takes
#     a = argmax_a [ Q(s, a) - penalty(s, s'_a) ]
# where s'_a is the state that action a led to the last time the agent took it in s (TransitionTable).  The Q-network
# learns from the original reward only, as the baseline does; the penalty network is trained by a policy gradient on
# the original reward, with the Q-network as critic and its Q-values held fixed (the step is written out in train()).
PENALTY_INITIAL_LOGIT = -2.0        # logit of every transition before training: sigmoid(-2) = 0.12, so every penalty starts at 0
PENALTY_LR = 1e-3                   # Adam learning rate of the penalty network
TURN_EPISODES = 10                  # after the first goal, while epsilon decays, the two networks are trained in turns of this many episodes each

LOG_INTERVAL = 1000                 # steps between two rows of metrics.csv
MAX_GRADIENT_NORM = 10.0            # gradients are clipped to this norm before every optimizer step
MINIGRID_ACTION_NAMES = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]   # MiniGrid action indices 0..6


def parse_args(default_exp_name):
    """The settings of one run: the command-line arguments, plus the settings that follow from the grid size."""
    parser = argparse.ArgumentParser()

    # Experiment
    parser.add_argument("--exp-name", type=str, default=default_exp_name)   # agent label in run-folder names and plot legends
    parser.add_argument("--env-id", type=str, default="MiniGrid-Empty-Random-6x6-v0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=None)   # only for short test runs; otherwise set by the grid size below
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--load-model", type=str, default="")   # saved network of the same kind of agent to start from (q_net.pt, or policy_net.pt for pg_*.py); empty = train from scratch

    # Environment
    parser.add_argument("--fixed-layout", action="store_true")   # reset with the same seed every episode, so the map never changes
    parser.add_argument("--max-steps", type=int, default=-1)     # step limit of an episode; -1 keeps MiniGrid's own limit
    parser.add_argument("--action-set", choices=["task", "full"], default="task")   # task: only the actions the task needs; full: all 7

    args = parser.parse_args()

    # Settings that depend on the grid size named in --env-id (larger grids train longer and keep exploring more)
    if "10x10" in args.env_id:
        grid_total_timesteps = 1_000_000
        args.exploration_fraction = 0.80        # epsilon decays over this fraction of training
        args.end_epsilon = 0.1                  # epsilon stays at this value after the decay
    elif "8x8" in args.env_id:
        grid_total_timesteps = 500_000
        args.exploration_fraction = 0.50
        args.end_epsilon = 0.01
    else:                                       # 6x6, and environments without one of the sizes above in their name
        grid_total_timesteps = 200_000
        args.exploration_fraction = 0.50
        args.end_epsilon = 0.01
    if args.total_timesteps is None:
        args.total_timesteps = grid_total_timesteps
    return args


# ============================================================================
# ENVIRONMENT
# ============================================================================

# Grid sizes that MiniGrid does not register itself
if "MiniGrid-Empty-Random-8x8-v0" not in gym.envs.registry.keys():
    gym.register(id="MiniGrid-Empty-Random-8x8-v0", entry_point="minigrid.envs.empty:EmptyEnv",
                 kwargs={"size": 8, "agent_start_pos": None})
if "MiniGrid-Empty-Random-10x10-v0" not in gym.envs.registry.keys():
    gym.register(id="MiniGrid-Empty-Random-10x10-v0", entry_point="minigrid.envs.empty:EmptyEnv",
                 kwargs={"size": 10, "agent_start_pos": None})
if "MiniGrid-DoorKey-10x10-v0" not in gym.envs.registry.keys():
    gym.register(id="MiniGrid-DoorKey-10x10-v0", entry_point="minigrid.envs.doorkey:DoorKeyEnv", kwargs={"size": 10})


def minigrid_action_map(env_id, action_set):
    """MiniGrid action indices the agent may use, or None for all 7."""
    if action_set == "full":
        return None
    # "task": only the actions the environment needs, so the agent does not spend exploration on useless ones
    # (e.g. "drop" when there is nothing to drop).  The numbers are positions in MINIGRID_ACTION_NAMES.
    if "Empty" in env_id:
        return [0, 1, 2]                # left, right, forward
    if "DoorKey" in env_id:
        return [0, 1, 2, 3, 5]          # + pickup (key) and toggle (door)
    return None


def action_names(env_id, action_set, num_actions):
    """Names of the agent's actions, in the order of the Q-network outputs."""
    action_map = minigrid_action_map(env_id, action_set)
    if action_map is None:
        return MINIGRID_ACTION_NAMES[:num_actions]
    return [MINIGRID_ACTION_NAMES[minigrid_action] for minigrid_action in action_map]


class MiniGridActionSubsetWrapper(gym.ActionWrapper):
    """Restricts the action space: agent action i is executed as MiniGrid action allowed_actions[i]."""

    def __init__(self, env, allowed_actions):
        super().__init__(env)
        self.allowed_actions = list(allowed_actions)
        self.action_space = gym.spaces.Discrete(len(self.allowed_actions))

    def action(self, action):
        return self.allowed_actions[int(action)]


class MarkovianStepPenaltyWrapper(gym.RewardWrapper):
    """Reward +1 for reaching the goal and -0.01 for every other step."""

    def reward(self, reward):
        # MiniGrid's own goal reward shrinks with the number of steps taken (so it is positive only at the goal);
        # the reward returned here depends only on (s, a, s').
        if reward > 0:
            return 1.0
        return -0.01


class FlatImageAndDirectionWrapper(gym.ObservationWrapper):
    """Turns the (width, height, 3) grid image into one flat vector in [0, 1] and appends the agent's direction."""

    def __init__(self, env):
        super().__init__(env)
        flat_image_size = int(np.prod(env.observation_space.shape))      # width * height * 3
        # + 4 for the one-hot direction
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(flat_image_size + 4,), dtype=np.float32)

    def observation(self, observation):
        image = observation.astype(np.float32)
        # the three channels of a cell, each divided by its largest value
        image[:, :, 0] /= 10.0      # object type
        image[:, :, 1] /= 5.0       # colour
        image[:, :, 2] /= 3.0       # state (door open / closed / locked)
        direction_one_hot = np.zeros(4, dtype=np.float32)      # the direction is 0..3
        direction_one_hot[self.env.unwrapped.agent_dir] = 1.0
        return np.concatenate([image.flatten(), direction_one_hot])


def make_env(env_id, seed, action_set, max_steps=-1):
    """The MiniGrid environment with all wrappers.  max_steps <= 0 keeps MiniGrid's own episode step limit."""
    if max_steps is not None and max_steps > 0:
        env = gym.make(env_id, max_steps=max_steps)
    else:
        env = gym.make(env_id)
    env = MarkovianStepPenaltyWrapper(env)
    action_map = minigrid_action_map(env_id, action_set)
    if action_map is not None:
        env = MiniGridActionSubsetWrapper(env, action_map)
    env = FullyObsWrapper(env)      # the whole grid instead of the agent's 7x7 view, so the problem is an MDP
    env = ImgObsWrapper(env)        # keep only the grid image of the observation dictionary
    env = FlatImageAndDirectionWrapper(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env.action_space.seed(seed)     # makes the random exploration actions repeatable for a given seed
    return env


def update_key_door_flags(env, has_picked_key, has_opened_door):
    """(has_picked_key, has_opened_door) for the environment's current state."""
    # Both flags are sticky within an episode: they are only ever switched on here, so once the key has been
    # carried or the door has been open they stay True.
    carried_object = env.unwrapped.carrying
    if carried_object is not None and carried_object.type == "key":
        has_picked_key = True
    if not has_opened_door:
        for x in range(env.unwrapped.width):
            for y in range(env.unwrapped.height):
                cell = env.unwrapped.grid.get(x, y)
                if cell is not None and cell.type == "door" and cell.is_open:
                    has_opened_door = True
    return has_picked_key, has_opened_door


# ============================================================================
# Q-NETWORK
# ============================================================================

class QNetwork(nn.Module):
    """MLP that maps an observation to one Q-value per action: (batch, observation_dim) -> (batch, num_actions)."""

    def __init__(self, observation_dim, num_actions, hidden_size):
        super().__init__()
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
# LEARNED PENALTY (ddqn_learned_penalty.py): the penalty network and the transition table
# ============================================================================

class TransitionPenaltyNetwork(nn.Module):
    """MLP that rates a transition from the change s - s' of the observation: (batch, observation_dim) -> (batch,) in (0, 1).
    The penalty of the transition is this number rounded: 1 above 0.5, else 0 (penalties_of_all_actions)."""

    def __init__(self, observation_dim, hidden_size):
        super().__init__()
        # the same two hidden layers as the Q-network, and ONE output: the network never sees an action and never
        # chooses one, it only rates the change a transition made
        self.network = nn.Sequential(
            nn.Linear(observation_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        # Output layer (position 4 of the Sequential): zero weights and the bias PENALTY_INITIAL_LOGIT.  Every
        # transition then starts at sigmoid(PENALTY_INITIAL_LOGIT) = 0.12, below 0.5, so every penalty starts at 0.
        nn.init.zeros_(self.network[4].weight)
        nn.init.constant_(self.network[4].bias, PENALTY_INITIAL_LOGIT)

    def forward(self, observation_changes):
        return torch.sigmoid(self.network(observation_changes.float()).squeeze(1))     # (batch, 1) -> (batch,): in (0, 1)


class TransitionTable:
    """The agent's memory of what every action did in every state it visited: (observation of s, a) -> observation of s'."""

    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.next_observation_of = {}       # (bytes of the observation of s, a) -> observation of s'

    def add(self, observation, action, next_observation):
        # MiniGrid is deterministic, so the state an action led to is the state it will lead to again
        self.next_observation_of[(observation.tobytes(), int(action))] = next_observation

    def next_observations(self, observations):
        """s'_a of every action a of every observation of the batch (batch, observation_dim):
        the observations of s'_a, (batch, num_actions, observation_dim), and whether s'_a is known, (batch, num_actions)."""
        batch_size, observation_dim = observations.shape
        next_observations = np.zeros((batch_size, self.num_actions, observation_dim), dtype=np.float32)
        known = np.zeros((batch_size, self.num_actions), dtype=bool)
        for row, observation in enumerate(observations):
            observation_bytes = observation.tobytes()
            for action in range(self.num_actions):
                next_observation = self.next_observation_of.get((observation_bytes, action))
                if next_observation is not None:        # the agent has taken this action in this state before
                    next_observations[row, action] = next_observation
                    known[row, action] = True
        return next_observations, known

    def save(self, path):
        observations, actions, next_observations = [], [], []
        for (observation_bytes, action), next_observation in self.next_observation_of.items():
            observations.append(np.frombuffer(observation_bytes, dtype=np.float32))
            actions.append(action)
            next_observations.append(next_observation)
        np.savez_compressed(path, observations=np.array(observations), actions=np.array(actions), next_observations=np.array(next_observations))

    @staticmethod
    def load(path, num_actions):
        table = TransitionTable(num_actions)
        saved = np.load(path)
        for observation, action, next_observation in zip(saved["observations"], saved["actions"], saved["next_observations"]):
            table.add(observation, action, next_observation)
        return table


def penalties_of_all_actions(penalty_net, transition_table, observations, device):
    """penalty(s, s'_a), 0 or 1, of every action a of every observation of the batch: (batch, observation_dim) numpy -> (batch, num_actions) tensor.
    Carries the gradient of the penalty network.  An action never taken in s has no s'_a: its penalty is 0."""
    next_observations, known = transition_table.next_observations(observations)       # (batch, num_actions, observation_dim), (batch, num_actions)
    observation_changes = observations[:, None, :] - next_observations                 # (batch, num_actions, observation_dim): s - s'_a
    observation_changes = torch.tensor(observation_changes, device=device).reshape(-1, observations.shape[1])   # (batch * num_actions, observation_dim)
    ratings = penalty_net(observation_changes).reshape(known.shape)                   # (batch, num_actions): the network's output in (0, 1)
    # The penalty is the output rounded: 1 above 0.5 (the action is held back), else 0.  A penalty of 1 outweighs any
    # difference between Q-values (they lie in [-0.2, 1]); a difference between two outputs below 0.5 changes nothing,
    # so the small differences the network makes between ordinary moves cannot flip the argmax.  Rounding has a zero
    # gradient everywhere; straight-through estimator: the VALUE of `penalties` is the rounded number (the bracket is
    # exactly 0), its GRADIENT is that of `ratings`, so the network stays trainable.
    penalties = torch.round(ratings) + (ratings - ratings.detach())
    # 0 for an unknown s'_a: the most hopeful guess, so that an action the agent has never tried in s is not held back
    return penalties * torch.tensor(known, device=device)


# ============================================================================
# REPLAY BUFFER
# ============================================================================

class ReplayBuffer:
    """Circular buffer of transitions (s, a, r, s', terminated), sampled uniformly at random."""

    def __init__(self, capacity, observation_shape, device):
        self.capacity = capacity
        self.device = device
        self.position = 0       # where the next transition is written
        self.size = 0           # number of transitions stored so far (at most capacity)
        self.observations = np.zeros((capacity, *observation_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, *observation_shape), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)

    def add(self, observation, action, reward, next_observation, terminated):
        self.observations[self.position] = observation
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_observations[self.position] = next_observation
        self.terminated[self.position] = terminated
        self.position = (self.position + 1) % self.capacity      # wrap around: the oldest transition is overwritten
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """A random batch as tensors, each with batch_size as first dimension."""
        buffer_indices = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.observations[buffer_indices], device=self.device),
            torch.tensor(self.actions[buffer_indices], device=self.device),
            torch.tensor(self.rewards[buffer_indices], device=self.device),
            torch.tensor(self.next_observations[buffer_indices], device=self.device),
            torch.tensor(self.terminated[buffer_indices], device=self.device),
        )


# ============================================================================
# TRAINING
# ============================================================================

def train(args, double_dqn, penalty_type):
    """Trains one agent and writes its logs and trained networks to <results_dir>/<env_id>__<exp_name>__<seed>__<timestamp>/.
    penalty_type: "none", "stuck" (the manual penalty in the reward) or "learned" (the penalty network as a filter on the Q-values)."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True       # cuDNN uses only deterministic algorithms, for repeatable GPU runs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- run folder and loggers ----
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.results_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # the settings of parse_args, the fixed hyperparameters, and the two choices made by the entry script
    config = dict(
        vars(args),
        learning_rate=LEARNING_RATE, gamma=GAMMA, hidden_size=HIDDEN_SIZE, buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE,
        learning_starts=LEARNING_STARTS, train_frequency=TRAIN_FREQUENCY, target_network_frequency=TARGET_NETWORK_FREQUENCY,
        start_epsilon=START_EPSILON, penalty=PENALTY,
        penalty_initial_logit=PENALTY_INITIAL_LOGIT, penalty_lr=PENALTY_LR, turn_episodes=TURN_EPISODES,
        double_dqn=double_dqn, penalty_type=penalty_type,
    )
    with open(run_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)

    tensorboard = SummaryWriter(f"runs/{run_name}")
    tensorboard.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in config.items()))

    episode_file = open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8")
    metric_file = open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8")
    # episodic_return is the original environment reward; shaped_episodic_return is the reward the agent learns from
    # (original reward + penalty).  The two are equal for an agent without a penalty in the reward.
    episode_writer = csv.DictWriter(episode_file, fieldnames=["global_step", "episodic_return", "shaped_episodic_return",
                                                              "episodic_length", "goal_reached", "epsilon"])
    metric_writer = csv.DictWriter(metric_file, fieldnames=[
        "global_step", "epsilon", "td_loss", "q_value", "max_q", "stuck_rate", "mean_penalty",
        "penalty_stuck", "penalty_move", "penalty_changed_action_share", "penalty_loss",   # learned penalty only
    ])
    episode_writer.writeheader()
    metric_writer.writeheader()

    # ---- environment ----
    env = make_env(args.env_id, args.seed, args.action_set, args.max_steps)
    observation, _ = env.reset(seed=args.seed)
    observation_shape = env.observation_space.shape
    observation_dim = int(np.prod(observation_shape))
    num_actions = env.action_space.n
    print(f"[{args.exp_name}] env={args.env_id}")
    print(f"[{args.exp_name}] State Space Size: {observation_dim} features")
    print(f"[{args.exp_name}] Action Space Size: {num_actions} actions {action_names(args.env_id, args.action_set, num_actions)}")
    print(f"[{args.exp_name}] device={device}")

    # ---- networks ----
    # q_net is trained and chooses the actions; target_net is a periodically refreshed copy that provides the TD targets.
    q_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE).to(device)
    target_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE).to(device)
    learning_starts = LEARNING_STARTS
    start_epsilon = START_EPSILON
    if args.load_model:
        # Continue from a trained network: no random warm-up, and exploration restarts at 0.3 instead of 1.0
        # so that the agent explores the new task without discarding what it already knows.
        print(f"[{args.exp_name}] Loading pre-trained model from {args.load_model}")
        q_net.load_state_dict(torch.load(args.load_model, map_location=device))
        learning_starts = 0
        start_epsilon = 0.3
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(BUFFER_SIZE, observation_shape, device)

    # ---- learned penalty: the penalty network, the transition table and the turns ----
    learned_penalty = penalty_type == "learned"
    penalty_turn = False            # True while the penalty network is trained and the Q-network is frozen; always False for the other agents
    if learned_penalty:
        penalty_net = TransitionPenaltyNetwork(observation_dim, HIDDEN_SIZE).to(device)
        penalty_optimizer = torch.optim.Adam(penalty_net.parameters(), lr=PENALTY_LR)
        transition_table = TransitionTable(num_actions)
        print(f"[{args.exp_name}] learned penalty: MLP with {observation_dim} inputs (s - s' as observations of {observation_dim} values), "
              f"two hidden layers of {HIDDEN_SIZE} units and 1 output in (0, 1), rounded to the penalty 0 or 1 of the transition")
        # Turns.  The Q-network trains alone until the agent has reached the goal once: until then every original
        # reward is negative and nothing tells good actions from bad ones.  From then on the two networks take turns
        # of TURN_EPISODES episodes each (penalty network first): in a Q-network turn the penalty network is frozen,
        # in a penalty turn the Q-network is frozen, so that argmax_a [Q(s, a) - penalty(s, s'_a)] changes for one
        # reason at a time.  The turns last while epsilon decays: the penalty network learns from the random actions
        # of that phase (a greedy step only repeats what the Q-network believes, and its gradient then slowly flags
        # every alternative).  Once epsilon has reached its end value the penalty network is frozen and the
        # Q-network trains at every step again.
        goal_reached_once = False
        episodes_in_turn = 0
        last_penalty_loss = float("nan")            # loss of the last policy-gradient step of the penalty network, for metrics.csv
        recent_rating_moved = deque(maxlen=1000)    # the network's output (0 to 1) for recent transitions that changed the observation
        recent_argmax_changed = deque(maxlen=1000)  # 1 / 0 per greedy choice: the penalties changed the argmax of the Q-values
        # s_t, a_t, the original reward r_t and s_{t+1} of the episode in progress, for the policy-gradient step at its end
        episode_observations, episode_actions, episode_rewards, episode_next_observations = [], [], [], []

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
    episode_return = 0.0                    # sum of the original environment reward
    shaped_episode_return = 0.0             # sum of original reward + penalty
    episode_length = 0
    has_picked_key = False
    has_opened_door = False
    last_td_loss = np.nan
    last_mean_q = 0.0
    last_max_q = 0.0

    decay_steps = args.exploration_fraction * args.total_timesteps      # epsilon reaches args.end_epsilon after this many steps

    progress_bar = tqdm(range(args.total_timesteps), desc=args.exp_name)
    for global_step in progress_bar:

        # ---- choose an action (epsilon-greedy) ----
        # epsilon falls on a straight line from start_epsilon to end_epsilon over decay_steps, then stays at end_epsilon
        epsilon = max((args.end_epsilon - start_epsilon) / decay_steps * global_step + start_epsilon, args.end_epsilon)
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                observation_tensor = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                q_values = q_net(observation_tensor)                                                            # (1, num_actions)
                if learned_penalty:
                    # a = argmax_a [ Q(s, a) - penalty(s, s'_a) ]: the Q-values are learned from the original reward,
                    # the penalty of every action comes from the change its last outcome s'_a made to the observation
                    penalties = penalties_of_all_actions(penalty_net, transition_table, observation[None], device)   # (1, num_actions)
                    recent_argmax_changed.append(float(torch.argmax(q_values - penalties).item() != torch.argmax(q_values).item()))
                    q_values = q_values - penalties
                action = int(torch.argmax(q_values, dim=1).item())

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
        observation_unchanged = bool(np.array_equal(observation, next_observation))     # e.g. the agent walked into a wall

        # ---- penalty of this transition (zero or negative), added to the reward the agent learns from ----
        if learned_penalty:
            # The learned penalty filters the action choice above; the reward the Q-network learns from stays the
            # original one.  The transition is remembered, so that the penalty of this action can be read next time.
            penalty = 0.0
            transition_table.add(observation, action, next_observation)
            if not observation_unchanged:
                with torch.no_grad():
                    recent_rating_moved.append(float(penalty_net(torch.tensor(observation - next_observation, device=device).unsqueeze(0)).item()))
            episode_observations.append(observation)
            episode_actions.append(action)
            episode_rewards.append(float(env_reward))
            episode_next_observations.append(next_observation)
        elif penalty_type == "stuck" and observation_unchanged:
            penalty = PENALTY                   # r + PENALTY whenever the observation does not change
        else:
            penalty = 0.0                       # "none", or a "stuck" agent that moved: the environment reward r alone
        recent_stuck.append(float(observation_unchanged))
        recent_penalty.append(float(penalty))

        # ---- store the transition ----
        # `terminated` is stored, not `terminated or truncated`: when an episode is cut by the step limit, s' is an
        # ordinary state, so the TD target must still bootstrap from it.
        replay_buffer.add(observation, action, float(env_reward + penalty), next_observation, float(terminated))
        episode_return += float(env_reward)                     # the original environment reward, never the shaped one
        shaped_episode_return += float(env_reward + penalty)
        episode_length += 1
        observation = next_observation

        # ---- end of episode ----
        if terminated or truncated:
            # The reward is positive only on the step that reaches the goal.  (The episode return cannot be used:
            # with -0.01 per step it is negative for a goal reached after more than 100 steps.)
            reached_goal = env_reward > 0
            recent_goals.append(float(reached_goal))
            goal_rate = float(np.mean(recent_goals))
            best_goal_rate = max(best_goal_rate, goal_rate)

            # ---- learned penalty: one policy-gradient step of the penalty network on this episode (penalty turns only) ----
            if learned_penalty and penalty_turn:
                # The penalty network is trained like a policy whose probabilities are the softmax of the numbers the
                # agent takes the argmax of, Q(s, a) - penalty(s, s'_a).  The Q-values are plain numbers in it
                # (stop-gradient): the only way to raise the probability of a good action is to lower its penalty, or
                # to raise the penalties of the other actions.
                observations_array = np.array(episode_observations)                                             # (T, observation_dim)
                actions_tensor = torch.tensor(episode_actions, device=device)                                   # (T,)
                with torch.no_grad():       # the Q-network judges the steps; this step does not train it
                    q_values = q_net(torch.tensor(observations_array, device=device))                           # (T, num_actions)
                    state_values = q_values.max(dim=1).values                                                   # (T,): V(s_t) = max_a Q(s_t, a)
                    next_state_values = q_net(torch.tensor(np.array(episode_next_observations), device=device)).max(dim=1).values   # (T,): V(s_{t+1})
                    if terminated:
                        next_state_values[-1] = 0.0     # nothing follows the step onto the goal (an episode cut by the step limit goes on, as for the TD target)
                    # Advantage of a_t: the one-step TD error of the original reward, r_t + gamma V(s_{t+1}) - V(s_t), with
                    # the Q-network as critic.  It is about 0 for a step that did what the Q-network expected and negative
                    # for a step that did worse.  A step that changes nothing has s_{t+1} = s_t, so its advantage is
                    # -0.01 - (1 - gamma) V(s_t): negative in every state worth more than -0.2.
                    advantages = torch.tensor(episode_rewards, device=device) + GAMMA * next_state_values - state_values   # (T,)
                penalties = penalties_of_all_actions(penalty_net, transition_table, observations_array, device)   # (T, num_actions), with gradient
                log_policy = torch.log_softmax(q_values - penalties, dim=1)                                     # (T, num_actions): log pi(. | s_t)
                log_policy_taken = log_policy.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)                 # (T,): log pi(a_t | s_t)
                # Policy gradient: raise log pi(a_t | s_t) in proportion to the advantage of a_t.  The optimizer
                # minimises, hence the minus sign; the mean over the steps lets long and short episodes count the same.
                penalty_loss = -(advantages * log_policy_taken).mean()
                penalty_optimizer.zero_grad()
                penalty_loss.backward()
                torch.nn.utils.clip_grad_norm_(penalty_net.parameters(), MAX_GRADIENT_NORM)
                penalty_optimizer.step()
                last_penalty_loss = float(penalty_loss.item())

            if learned_penalty:
                # whose turn comes next
                if not goal_reached_once and reached_goal:
                    goal_reached_once = True
                    penalty_turn = True
                    episodes_in_turn = 0
                    progress_bar.write(f"[{args.exp_name}] first goal at step {global_step}: the penalty network takes its first turn")
                elif goal_reached_once and global_step >= decay_steps:
                    penalty_turn = False        # exploration is over: the penalty network stays as it is, the Q-network trains every step
                elif goal_reached_once:
                    episodes_in_turn += 1
                    if episodes_in_turn == TURN_EPISODES:
                        penalty_turn = not penalty_turn
                        episodes_in_turn = 0
                episode_observations, episode_actions, episode_rewards, episode_next_observations = [], [], [], []

            episode_writer.writerow({
                "global_step": global_step,
                "episodic_return": episode_return,
                "shaped_episodic_return": shaped_episode_return,
                "episodic_length": episode_length,
                "goal_reached": int(reached_goal),
                "epsilon": epsilon,
            })
            episode_file.flush()
            tensorboard.add_scalar("charts/episodic_return", episode_return, global_step)
            tensorboard.add_scalar("charts/episodic_length", episode_length, global_step)
            tensorboard.add_scalar("charts/goal_rate", goal_rate, global_step)
            progress_bar.set_postfix({
                "return": f"{episode_return:.2f}",
                "goal%": f"{goal_rate:.0%}",
                "best%": f"{best_goal_rate:.0%}",
                "eps": f"{epsilon:.2f}",
            })

            if args.fixed_layout:
                observation, _ = env.reset(seed=args.seed)
            else:
                observation, _ = env.reset()
            has_picked_key = False
            has_opened_door = False
            episode_return = 0.0
            shaped_episode_return = 0.0
            episode_length = 0

        # ---- one gradient step on a replay batch (not in a turn of the penalty network) ----
        if global_step > learning_starts and global_step % TRAIN_FREQUENCY == 0 and not penalty_turn:
            (batch_observations, batch_actions, batch_rewards, batch_next_observations,
             batch_terminated) = replay_buffer.sample(BATCH_SIZE)

            # TD target y = r + gamma * Q(s', a*) * (1 - terminated); no gradient flows through the target
            with torch.no_grad():
                if double_dqn:
                    # Double DQN: y = r + gamma * Q_target(s', argmax_a Q_online(s', a))
                    # the online network selects a*, the target network evaluates it
                    best_next_actions = q_net(batch_next_observations).argmax(dim=1, keepdim=True)                  # (batch, 1)
                    next_q_values = target_net(batch_next_observations).gather(1, best_next_actions).squeeze(1)     # (batch,)
                else:
                    # DQN: y = r + gamma * max_a Q_target(s', a)
                    # the target network both selects and evaluates a*, which overestimates Q
                    next_q_values = target_net(batch_next_observations).max(dim=1).values                          # (batch,)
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

        # ---- refresh the target network ----
        if global_step % TARGET_NETWORK_FREQUENCY == 0:
            target_net.load_state_dict(q_net.state_dict())

        # ---- periodic metrics ----
        if global_step % LOG_INTERVAL == 0:
            metric_row = {
                "global_step": global_step,
                "epsilon": epsilon,
                "td_loss": last_td_loss,
                "q_value": last_mean_q,
                "max_q": last_max_q,
                "stuck_rate": float(np.mean(recent_stuck)) if recent_stuck else 0.0,
                "mean_penalty": float(np.mean(recent_penalty)) if recent_penalty else 0.0,
            }
            if learned_penalty:
                # The network's output (0 to 1; the penalty is 1 above 0.5) for a transition that changes nothing,
                # which is the same for all of them (s - s' = 0), and its mean output for recent moving transitions
                with torch.no_grad():
                    metric_row["penalty_stuck"] = float(penalty_net(torch.zeros(1, observation_dim, device=device)).item())
                # "" leaves the CSV cell empty while nothing of that kind has been seen
                metric_row["penalty_move"] = float(np.mean(recent_rating_moved)) if recent_rating_moved else ""
                metric_row["penalty_changed_action_share"] = float(np.mean(recent_argmax_changed)) if recent_argmax_changed else ""
                metric_row["penalty_loss"] = last_penalty_loss         # nan until the first step of the penalty network
            metric_writer.writerow(metric_row)
            metric_file.flush()
            tensorboard.add_scalar("losses/td_loss", last_td_loss, global_step)
            tensorboard.add_scalar("losses/q_values", last_mean_q, global_step)
            tensorboard.add_scalar("losses/max_q", last_max_q, global_step)
            tensorboard.add_scalar("charts/epsilon", epsilon, global_step)

    # ---- save ----
    torch.save(q_net.state_dict(), run_dir / "q_net.pt")
    if learned_penalty:
        torch.save(penalty_net.state_dict(), run_dir / "penalty_net.pt")
        transition_table.save(run_dir / "transition_table.npz")      # so that the plots can rebuild argmax_a [Q(s, a) - penalty(s, s'_a)]
        print(f"[{args.exp_name}] learned penalty: the agent made {len(transition_table.next_observation_of)} different (state, action) pairs")
    np.save(run_dir / "state_action_counts.npy", state_action_counts)
    np.save(run_dir / "state_action_counts_last_half.npy", state_action_counts_last_half)
    np.save(run_dir / "state_action_counts_last_quarter.npy", state_action_counts_last_quarter)
    episode_file.close()
    metric_file.close()
    tensorboard.close()
    env.close()
    print(f"Done. Results: {run_dir}")
