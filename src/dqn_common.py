"""The DQN / Double DQN trainer shared by all MiniGrid agents: configuration, environment, Q-network, replay buffer
and training loop.  The entry scripts (dqn_vanilla.py, ddqn_*.py) choose the TD target and the penalty type and
call train()."""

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
# Every hyperparameter of the MiniGrid agents is decided in this section and nowhere else: the constants are the
# same in every run, and parse_args sets the three settings that depend on the grid size.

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

# Penalty of the two shaped agents.  This line is the only place that decides its size.
#   ddqn_reward_shaping.py:  PENALTY is added to the reward whenever the observation does not change
#   ddqn_learned_penalty.py and ddqn_learned_penalty_transition.py: PENALTY * flag is added to the reward, with a
#                            learned flag that is 0 or 1
PENALTY = -1.0

# Learned penalty (learned_penalty.py).  A small MLP has one output (a logit) per action.  Each logit goes through a
# sigmoid, which gives a number in (0, 1), and that number is rounded to the flag 0 or 1.  The penalty of an action is
# PENALTY * flag, so it is either 0 or PENALTY.  The MLP starts from Xavier-uniform weights: about half of the flags
# start at 1.  The two learned-penalty agents differ only in the input of the MLP:
#   ddqn_learned_penalty.py:            the state s, as the observation vector the Q-network reads
#   ddqn_learned_penalty_transition.py: the whole transition [s, s', s - s'], three such vectors
PENALTY_HIDDEN_SIZE = 32            # units in each of the two hidden layers of the penalty MLP
PENALTY_LR = 1e-4                   # Adam learning rate of the penalty MLP
PENALTY_META_TEMPERATURE = 0.1      # tau of the softmax that turns the agent's Q-values into action probabilities
                                    # in the objective the MLP is trained on (learned_penalty.py, step 3)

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
    parser.add_argument("--load-model", type=str, default="")   # path of a q_net.pt to start from (transfer); empty = train from scratch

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
    """Trains one agent and writes its logs and trained networks to <results_dir>/<env_id>__<exp_name>__<seed>__<timestamp>/."""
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
        penalty_hidden_size=PENALTY_HIDDEN_SIZE, penalty_lr=PENALTY_LR,
        penalty_meta_temperature=PENALTY_META_TEMPERATURE,
        double_dqn=double_dqn, penalty_type=penalty_type,
    )
    with open(run_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)

    tensorboard = SummaryWriter(f"runs/{run_name}")
    tensorboard.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in config.items()))

    episode_file = open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8")
    metric_file = open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8")
    # episodic_return is the original environment reward; shaped_episodic_return is the reward the agent learns from
    # (original reward + penalty).  The two are equal for an agent without a penalty.
    episode_writer = csv.DictWriter(episode_file, fieldnames=["global_step", "episodic_return", "shaped_episodic_return",
                                                              "episodic_length", "goal_reached", "epsilon"])
    metric_writer = csv.DictWriter(metric_file, fieldnames=[
        "global_step", "epsilon", "td_loss", "q_value", "max_q", "stuck_rate", "mean_penalty",
        "penalised_share_stuck", "penalised_share_move", "head_loss", "true_q_loss",   # learned penalty only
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

    # ---- learned penalty: a small MLP with one output per action, and the rule that trains it ----
    # True for both learned-penalty agents: "learned" (the MLP reads s) and "learned_transition" (it reads s, s', s - s').
    # They share all the code below and differ only in the input of the MLP.
    learned_penalty = penalty_type in ("learned", "learned_transition")
    if learned_penalty:
        # imported here, not at the top of the file, because learned_penalty imports this module
        from learned_penalty import DiscreteStateSpace, MetaGradientPenaltyTrainer, PenaltyNetwork
        penalty_net = PenaltyNetwork(observation_dim, num_actions, with_next_state=(penalty_type == "learned_transition")).to(device)
        penalty_trainer = MetaGradientPenaltyTrainer(penalty_net, observation_dim, num_actions, device)
        input_description = "s, s' and s - s'" if penalty_net.with_next_state else "s"
        print(f"[{args.exp_name}] learned penalty: MLP with {penalty_net.hidden_layer_1.in_features} inputs "
              f"({input_description} as observations of {observation_dim} values), "
              f"two hidden layers of {PENALTY_HIDDEN_SIZE} units and {num_actions} outputs (one per action)")
        recent_flag_stuck = deque(maxlen=1000)      # flag (1 = penalised, 0 = not) of steps where the observation did not change
        recent_flag_moved = deque(maxlen=1000)      # flag of all other steps

        # History for the plots.  Every transition (s, a, s') the agent makes gets a row number (a slot) the first time
        # it is made; s and s' are state indices of state_space.  The network itself does not use any of this.
        state_space = DiscreteStateSpace(env, args.env_id)
        max_transitions = state_space.size * num_actions        # with a fixed layout an action leads from s to one s'
        slot_of_transition = {}                                                             # (s, a, s') -> slot
        transitions = np.full((max_transitions, 3), -1, dtype=np.int64)                     # s, a, s' of every slot
        transition_observations = np.zeros((max_transitions, observation_dim), dtype=np.float32)   # observation of s of every slot
        transition_next_observations = np.zeros((max_transitions, observation_dim), dtype=np.float32)   # observation of s' of every slot
        transition_visits = np.zeros(max_transitions, dtype=np.int64)                       # how often every slot was made
        # one entry per snapshot (every LOG_INTERVAL steps): the sigmoid output and the flag of every slot, and the visits
        history_steps, history_probabilities, history_flags, history_visits = [], [], [], []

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
                q_values = q_net(torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0))    # (1, num_actions)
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
        if learned_penalty:
            state_index = state_space.index(agent_x, agent_y, agent_direction, has_picked_key, has_opened_door)

        # ---- act ----
        next_observation, env_reward, terminated, truncated, _ = env.step(action)
        observation_unchanged = bool(np.array_equal(observation, next_observation))     # e.g. the agent walked into a wall

        # ---- penalty of this transition (zero or negative), added to the reward the agent learns from ----
        if learned_penalty:
            # r + PENALTY * flag: the penalty MLP reads the observation of s (and, for "learned_transition", of s'),
            # and the head of the action taken gives sigmoid(logit) in (0, 1), rounded to the flag 0 or 1 (learned_penalty.py).
            with torch.no_grad():
                _, flags = penalty_net.probabilities_and_flags(torch.tensor(observation, device=device).unsqueeze(0),
                                                               torch.tensor(next_observation, device=device).unsqueeze(0))   # (1, num_actions)
            penalty_flag = float(flags[0, action].item())       # 0.0 or 1.0
            penalty = PENALTY * penalty_flag                    # PENALTY (flag 1) or 0 (flag 0)
            if observation_unchanged:
                recent_flag_stuck.append(penalty_flag)
            else:
                recent_flag_moved.append(penalty_flag)

            # bookkeeping for the plots: the slot of the transition (s, a, s'), registered the first time it is made
            next_has_key, next_door_open = update_key_door_flags(env, has_picked_key, has_opened_door)
            next_x, next_y = env.unwrapped.agent_pos
            next_direction = env.unwrapped.agent_dir
            next_state_index = state_space.index(next_x, next_y, next_direction, next_has_key, next_door_open)
            transition = (state_index, action, next_state_index)
            if transition not in slot_of_transition:
                new_slot = len(slot_of_transition)
                slot_of_transition[transition] = new_slot
                transitions[new_slot] = transition
                transition_observations[new_slot] = observation
                transition_next_observations[new_slot] = next_observation
            transition_visits[slot_of_transition[transition]] += 1
        elif penalty_type == "stuck" and observation_unchanged:
            penalty = PENALTY                   # r + PENALTY whenever the observation does not change
        else:
            penalty = 0.0                       # "none", or a "stuck" agent that moved: the environment reward r alone
        recent_stuck.append(float(observation_unchanged))
        recent_penalty.append(float(penalty))

        # ---- store the transition ----
        # `terminated` is stored, not `terminated or truncated`: when an episode is cut by the step limit, s' is an
        # ordinary state, so the TD target must still bootstrap from it.
        if learned_penalty:
            # The buffer keeps the TRUE reward; the MLP's current penalty is subtracted when the batch is sampled.
            replay_buffer.add(observation, action, float(env_reward), next_observation, float(terminated))
        else:
            replay_buffer.add(observation, action, float(env_reward + penalty), next_observation, float(terminated))
        episode_return += float(env_reward)                     # the original environment reward, never the shaped one
        # For the learned penalty this uses the MLP as it was when the step was taken; training later asks the MLP
        # again, as it is then.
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

        # ---- one gradient step on a replay batch ----
        if global_step > learning_starts and global_step % TRAIN_FREQUENCY == 0:
            (batch_observations, batch_actions, batch_rewards, batch_next_observations,
             batch_terminated) = replay_buffer.sample(BATCH_SIZE)

            if learned_penalty:
                # First one meta-gradient step of the penalty MLP on the true rewards of this batch,
                # then the batch is shaped with the MLP as it is now: r - rho, with rho = 0 or |PENALTY|.
                penalty_trainer.update(q_net, target_net, batch_observations, batch_actions, batch_rewards,
                                       batch_next_observations, batch_terminated, double_dqn)
                with torch.no_grad():
                    batch_rewards = batch_rewards - penalty_trainer.penalties(batch_observations, batch_actions, batch_next_observations)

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
                # The mean of 0 / 1 flags is the share of the recent stuck (moving) steps that were penalised.
                # "" leaves the CSV cell empty while no step of that kind has been seen.
                metric_row["penalised_share_stuck"] = float(np.mean(recent_flag_stuck)) if recent_flag_stuck else ""
                metric_row["penalised_share_move"] = float(np.mean(recent_flag_moved)) if recent_flag_moved else ""
                metric_row["head_loss"] = penalty_trainer.last_head_loss
                metric_row["true_q_loss"] = penalty_trainer.last_true_q_loss
            metric_writer.writerow(metric_row)
            metric_file.flush()
            tensorboard.add_scalar("losses/td_loss", last_td_loss, global_step)
            tensorboard.add_scalar("losses/q_values", last_mean_q, global_step)
            tensorboard.add_scalar("losses/max_q", last_max_q, global_step)
            tensorboard.add_scalar("charts/epsilon", epsilon, global_step)

        # ---- learned penalty: a snapshot for the plots, every LOG_INTERVAL steps and after the last step ----
        if learned_penalty and (global_step % LOG_INTERVAL == 0 or global_step == args.total_timesteps - 1):
            # Slots are handed out in order, so the transitions made so far are the first num_transitions slots;
            # the slots after them stay 0 and are cut off when the history is saved.
            num_transitions = len(slot_of_transition)
            snapshot_probabilities = np.zeros(max_transitions, dtype=np.float32)
            snapshot_flags = np.zeros(max_transitions, dtype=np.float32)
            if num_transitions > 0:
                slot_observations = torch.tensor(transition_observations[:num_transitions], device=device)
                slot_next_observations = torch.tensor(transition_next_observations[:num_transitions], device=device)
                slot_actions = torch.tensor(transitions[:num_transitions, 1], device=device).unsqueeze(1)       # (num_transitions, 1)
                with torch.no_grad():
                    probabilities, flags = penalty_net.probabilities_and_flags(slot_observations, slot_next_observations)   # (num_transitions, num_actions)
                # of the num_actions heads, keep the one of the action of each slot
                snapshot_probabilities[:num_transitions] = probabilities.gather(1, slot_actions).squeeze(1).cpu().numpy()
                snapshot_flags[:num_transitions] = flags.gather(1, slot_actions).squeeze(1).cpu().numpy()
            history_steps.append(global_step)
            history_probabilities.append(snapshot_probabilities)
            history_flags.append(snapshot_flags)
            history_visits.append(transition_visits.copy())

    # ---- save ----
    torch.save(q_net.state_dict(), run_dir / "q_net.pt")
    if learned_penalty:
        torch.save(penalty_net.state_dict(), run_dir / "penalty_net.pt")
        num_transitions = len(slot_of_transition)
        np.savez_compressed(
            run_dir / "penalty_history.npz",
            steps=np.array(history_steps),                                                  # (num_snapshots,)
            probabilities=np.stack(history_probabilities)[:, :num_transitions],             # (num_snapshots, num_transitions): sigmoid(logit)
            scores=np.stack(history_flags)[:, :num_transitions],                            # same shape: the flag, 0 or 1; penalty = PENALTY * score
            visits=np.stack(history_visits)[:, :num_transitions],                           # same shape; 0 = not made yet
            transitions=transitions[:num_transitions],                                      # (num_transitions, 3): s, a, s'
        )
        print(f"[{args.exp_name}] learned penalty: the agent made {num_transitions} different transitions (s, a, s')")
    np.save(run_dir / "state_action_counts.npy", state_action_counts)
    np.save(run_dir / "state_action_counts_last_half.npy", state_action_counts_last_half)
    np.save(run_dir / "state_action_counts_last_quarter.npy", state_action_counts_last_quarter)
    episode_file.close()
    metric_file.close()
    tensorboard.close()
    env.close()
    print(f"Done. Results: {run_dir}")
