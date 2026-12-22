"""The DQN / Double DQN trainer shared by all MiniGrid agents: configuration, environment, Q-network, replay buffer
and training loop.  The entry scripts (dqn_vanilla.py, ddqn_*.py) choose the TD target and the penalty type and
call train().  The learned penalty (ddqn_learned_penalty.py) is a second network whose penalty enters the reward the
Q-network learns from, as the manual penalty does."""

import argparse
import csv
import json
import random
import re
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401  (importing it registers the MiniGrid environments with gymnasium)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.envs.babyai.core.roomgrid_level import RoomGridLevel
from minigrid.envs.babyai.unlock import UnlockPickup
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


# ============================================================================
# CONFIGURATION
# ============================================================================
# Every hyperparameter of the DQN agents is decided in this section and nowhere else: the constants are the same in
# every run, and parse_args sets the four settings that depend on the grid size.

# Reward of the environment (MarkovianStepPenaltyWrapper)
GOAL_REWARD = 1.0                   # the step that reaches the goal
# Every other step.  0, as in the original MiniGrid, which has no step penalty (it was -0.01 until 2026-12-17).
# A shorter path is still worth more through the discount: a goal reached after d steps is worth GAMMA ** (d - 1).
STEP_REWARD = 0.0

# Q-learning
# Adam step size.  0.00171 killed the network on DoorKey 8x8 and 10x10: all 256 ReLU units of the first layer went
# inactive for every state, so Q became one constant and never recovered.  0.0003 keeps 26 to 135 units alive.
# (Both found with the two hidden layers of 256 units that the Q-network had until 2026-12-19.)
LEARNING_RATE = 0.0003
GAMMA = 0.95                        # discount factor
# Layer sizes of QNetwork and TransitionPenaltyNetwork.  The first layer squeezes the observation (112 values on
# 6x6, 7,504 on 50x50, most of them the same in every state of a layout) into LATENT_SIZE values, a compact
# representation of the state; the hidden layer after it has HIDDEN_SIZE units.  Grids with a side above 10 get one
# more hidden layer (parse_args).
LATENT_SIZE = 64
HIDDEN_SIZE = 256
BUFFER_SIZE = 30000                 # replay buffer capacity, in transitions
BATCH_SIZE = 128
LEARNING_STARTS = 2000              # steps collected before the first update
TRAIN_FREQUENCY = 10                # one gradient step every this many env steps
TARGET_NETWORK_FREQUENCY = 264      # copy q_net -> target_net (and critic_net -> critic_target_net) every this many env steps

# Exploration (epsilon-greedy): epsilon decays from START_EPSILON to the end epsilon of the grid size over the decay
# steps of the grid size (parse_args), as  end + (start - end) * (1 - step / decay_steps) ** EXPLORATION_POWER.
# Power 1 would be the straight line; 0.5 is a square root, which stays above the straight line all the way (epsilon
# is still 0.7 of the way down at half the decay and 0.3 at 90 %), so the agent keeps taking many random actions for
# most of the decay.  Every environment uses it: the goals are found by exploration, not by the half-trained Q-values.
START_EPSILON = 1.0
EXPLORATION_POWER = 0.5

# Penalty in the reward.  PENALTY is the reward added to a fully penalised transition: by the manual rule of the
# reward-shaped agent (ddqn_reward_shaping.py: the observation did not change, s - s' = 0), or by the penalty network
# of the learned-penalty agent, which gives each action its own part of it, between 0 and 1 (below).  This line is the only place that decides its size.
PENALTY = -1.0

# Learned penalty (ddqn_learned_penalty.py).  Two agents run side by side, each in its own copy of the environment,
# and a penalty network sits between them:
#   critic   a complete baseline agent: its own environment, its own epsilon-greedy actions, its own replay buffer,
#            the ORIGINAL reward.  It never sees a penalty or a transition of the actor, and trains at every step.
#   penalty  an MLP that reads a transition s -> s' as [z, z', z - z', z' - z] (z, z': the latents its first layer
#            makes of s and s') together with the action a that made it (a one-hot vector) and gives it a score.
#            The score is the penalty size itself (penalties_of_all_actions): the penalty of the action is PENALTY
#            times it.  No sigmoid limits the score (since 2026-12-22); a term of the penalty network's loss
#            keeps it between 0 and 1 instead (PENALTY_BOUND_WEIGHT, below).  The actions of a state are not tied
#            to each other: all of them can be free, or all of them penalised.  Its Adam learning rate is
#            LEARNING_RATE, as for the Q-networks.  Unlike the Q-networks it has layer normalisation after every
#            layer (TransitionPenaltyNetwork).  (A mask that drew one action per step, from a softmax over the
#            sizes of the state, was tried on 2026-12-18 and taken out: the actor became slower than the
#            baseline.  A second hidden layer with a skip connection was tried on 2026-12-20 and taken out the next
#            day: the actor and the scores stayed the same.)
#   actor    the agent that is evaluated: exactly the reward-shaped agent, with the penalty network's value in place
#            of the fixed rule.  Its own environment, actions and replay buffer; the buffer stores the shaped reward
#            r + penalty(s, s').  Its TD target bootstraps from its own target network, never from the critic, and no
#            weights are ever copied from the critic.  Whenever its penalties change (the start of each of its turns)
#            its buffer is EMPTIED, so it only ever learns from transitions that carry the current penalties.
# Schedule, in shares of the total timesteps:
#   0 .. PENALTY_START_FRACTION    warm-up: no penalty yet (the actor learns the original reward, as the critic does),
#                                  so that the penalty network's first feedback comes from a critic that already tells
#                                  actions apart
#   at PENALTY_START_FRACTION      pre-training of the penalty network, once: PENALTY_PRETRAIN_UPDATES supervised
#                                  gradient steps on the transitions of the warm-up (below)
#   .. PENALTY_END_FRACTION        the penalty network and the actor train in turns of PENALTY_TURN_STEPS steps each,
#                                  the penalty network first.  In its turn the penalty network takes gradient steps
#                                  on the states of batches of the ACTOR's buffer: it maximises the critic's value of
#                                  the action the actor takes under the new penalties (written out in train()); the
#                                  actor still acts but does not train.
#                                  One turn is all the data the actor has when its next turn starts: its buffer
#                                  holds at most the steps since its penalties last changed.
#   .. 1                           the actor's turn goes on to the end
# Transfer learning (--load-model): actor, critic and penalty network start from those of the source run, and the
# actor's reward carries the source run's penalties already in the warm-up, unchanged; the penalty network is not
# pre-trained again, and is trained on the new environment from the first turn on, as above.
PENALTY_START_FRACTION = 0.25
PENALTY_END_FRACTION = 0.75
PENALTY_TURN_STEPS = 5000           # 500 gradient steps per turn (TRAIN_FREQUENCY 10)
# Score of every transition before training: the bias of the penalty network's output layer, whose weights start at
# zero.  Every penalty starts at -0.12: small, and the same for every action.  (The value the sigmoid gave the old
# start score of -2: sigmoid(-2) = 0.12.)
PENALTY_INITIAL_SCORE = 0.12
# Supervised pre-training of the penalty network, once, when the warm-up ends and before its first turn.  Its data
# are the (state, action) pairs the two agents made in the warm-up (the transition table), its labels the rule of
# the reward-shaped agent: score 1 where the action changed nothing (s - s' = 0), 0 where it changed the
# state; its loss is the squared difference between score and label.  The penalty network then starts its turns
# from that rule instead of from equal penalties, and the turns change it from there.  This is the number of
# gradient steps, on batches of BATCH_SIZE pairs.
PENALTY_PRETRAIN_UPDATES = 200
# The loss of the penalty network in its turns has two more terms besides the critic's value of the actor's action:
#   bound     the square of how far a score lies outside [0, 1] (0 for a score inside).  It replaces the sigmoid:
#             the penalty, PENALTY times the score, is kept between -1 and 0 by the loss and not by the network.
#   revision  the squared difference to 1 of the scores of a batch of stored transitions that changed nothing
#             (s' = s), drawn from all such transitions the two agents have made so far.  Without it the rule of
#             the pre-training fades as the turns go on.
# Each is multiplied by its weight and added to the loss.
PENALTY_BOUND_WEIGHT = 1.0
PENALTY_REVISION_WEIGHT = 1.0

# Hindsight experience replay (--her; Andrychowicz et al. 2017).  An episode that never reaches the goal still shows
# how to reach every cell the agent did walk to.  Each transition is stored once, as it happened.  When a batch is
# drawn, this share of its transitions is given another goal: the cell the agent stood in at a random later step of
# the same episode (the paper's "future" rule, with 4 hindsight goals for every real one: 4 / 5).  The goal is a cell
# of the observation image, so the goal is redrawn in that cell in s and s', and the reward is the one of an
# environment whose goal lies there (ReplayBuffer.sample).  The agent always acts on the real goal.
# The Q-network is then the paper's universal value function approximator Q(s, g, a) (Schaul et al. 2015): the goal g
# is part of its input, as the goal cell of the image, and the hindsight goals show it many different g.
# Only a buffer that holds the ORIGINAL reward gets hindsight goals: the baseline agent's (ddqn_baseline_her.py), and
# the buffer of the learned-penalty agent's critic, which is a baseline agent.  Never a buffer whose reward carries a
# penalty (the reward-shaped agent's, the learned-penalty actor's).
HER_SHARE = 0.8

LOG_INTERVAL = 1000                 # steps between two rows of metrics.csv
# Learned penalty: a picture of the state and the scores and penalties of all its actions are saved for at most this
# many steps of ONE episode of the actor, the first episode that starts in the second half of training
# (penalty_snapshot.npz, plot_penalty_snapshot.py)
SNAPSHOT_STEPS = 30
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
    # Transfer learning: q_net.pt in the folder of a finished run of the same kind of agent, on an environment with
    # the same grid size and action set.  The run starts from that network (the learned-penalty agent also from the
    # critic and the penalty network in the same folder).  Empty = train from scratch.
    parser.add_argument("--load-model", type=str, default="")

    # Environment
    parser.add_argument("--fixed-layout", action="store_true")   # reset with the same seed every episode, so the map never changes
    parser.add_argument("--max-steps", type=int, default=-1)     # step limit of an episode; -1 keeps MiniGrid's own limit
    # task: only the actions the task needs; full: all 7; doorkey: DoorKey's 5 actions in any environment (transfer learning)
    parser.add_argument("--action-set", choices=["task", "full", "doorkey"], default="task")

    # Hindsight experience replay (HER_SHARE above): part of every replay batch is given a goal the agent did reach
    parser.add_argument("--her", action="store_true")
    # only for the search over this value (run_her_share_search.yml); every other run uses HER_SHARE
    parser.add_argument("--her-share", type=float, default=HER_SHARE)

    args = parser.parse_args()

    # Settings that depend on the size of the grid of --env-id (larger grids train longer and keep exploring more).
    # grid_side: cells along one side of the whole grid (grid_side_length, in the ENVIRONMENT section below), e.g.
    # 30 for MiniGrid-DoorKey-30x30-v0 and 22 for the 3 x 3 rooms of BabyAI-Maze9Rooms-S8-v0.
    grid_side = grid_side_length(args.env_id)
    if grid_side > 10:
        grid_total_timesteps = 2_000_000
        args.exploration_fraction = 0.80        # epsilon decays over this fraction of training
        args.end_epsilon = 0.1                  # epsilon stays at this value after the decay
        args.extra_hidden_layer = True          # every Q-network gets one more hidden layer (QNetwork)
    elif grid_side > 8:                         # 10x10
        grid_total_timesteps = 1_000_000
        args.exploration_fraction = 0.80
        args.end_epsilon = 0.1
        args.extra_hidden_layer = False
    elif grid_side > 6:                         # 8x8
        grid_total_timesteps = 500_000
        args.exploration_fraction = 0.50
        args.end_epsilon = 0.01
        args.extra_hidden_layer = False
    else:                                       # 6x6 and smaller, and environments without a size in their id
        grid_total_timesteps = 2000_00
        args.exploration_fraction = 0.50
        args.end_epsilon = 0.01
        args.extra_hidden_layer = False
    if args.total_timesteps is None:
        args.total_timesteps = grid_total_timesteps
    return args


# ============================================================================
# ENVIRONMENT
# ============================================================================

# Environments of a chosen size.  The size is part of the id:
#   MiniGrid-Empty-Random-NxN-v0, MiniGrid-DoorKey-NxN-v0    the whole grid is N x N cells (walls included)
#   BabyAI-PutNextLocal-SN-v0     one room of N x N cells with 8 objects: put one object next to another
#   BabyAI-UnlockPickup-SN-v0     two rooms of N x N cells: unlock the door with the key, pick up the box behind it
#   BabyAI-Maze4Rooms-SN-v0       2 x 2 rooms of N x N cells, closed doors: go to the one object in the maze
#   BabyAI-Maze9Rooms-SN-v0       3 x 3 rooms of N x N cells, closed doors: go to the one object in the maze
# (PutNextLocal, UnlockPickup and the two mazes are the MiniGrid tasks of the "No Prior Mask" paper, Zhong et al. 2024.)
# A BabyAI task is named in a sentence the agent never sees; with --fixed-layout the task is the same in every episode.

def size_in_env_id(env_id):
    """The size N written in an environment id, e.g. 30 for MiniGrid-DoorKey-30x30-v0 and 8 for BabyAI-Maze9Rooms-S8-v0;
    None for an id without a size."""
    size_match = re.search(r"-S?(\d+)(x\d+)?-v\d+$", env_id)      # "-30x30-v0" or "-S8-v0" at the end of the id
    return int(size_match.group(1)) if size_match else None


def grid_side_length(env_id):
    """Number of cells along one side of the WHOLE grid of env_id (rooms next to each other share a wall)."""
    size = size_in_env_id(env_id)
    if size is None:
        return 6                    # an id without a size: handled like the smallest grid, as before
    if "UnlockPickup" in env_id or "Maze4Rooms" in env_id:
        return 2 * size - 1         # two rooms side by side
    if "Maze9Rooms" in env_id:
        return 3 * size - 2         # three rooms side by side
    return size


class UnlockPickupOfSize(UnlockPickup):
    """BabyAI UnlockPickup with a chosen room size (the original fixes the room size at 6)."""

    def __init__(self, room_size, **kwargs):
        self.distractors = False        # no objects besides the key and the box
        # the parent of UnlockPickup directly, because UnlockPickup.__init__ does not let the room size through
        RoomGridLevel.__init__(self, num_rows=1, num_cols=2, room_size=room_size, **kwargs)


def register_env(env_id):
    """Registers env_id with Gymnasium, unless MiniGrid already provides it or it is not one of the ids listed above."""
    if env_id in gym.envs.registry.keys():
        return
    size = size_in_env_id(env_id)
    if env_id.startswith("MiniGrid-Empty-Random-"):
        gym.register(id=env_id, entry_point="minigrid.envs.empty:EmptyEnv", kwargs={"size": size, "agent_start_pos": None})
    elif env_id.startswith("MiniGrid-DoorKey-"):
        gym.register(id=env_id, entry_point="minigrid.envs.doorkey:DoorKeyEnv", kwargs={"size": size})
    elif env_id.startswith("BabyAI-PutNextLocal-S"):
        gym.register(id=env_id, entry_point="minigrid.envs.babyai:PutNextLocal", kwargs={"room_size": size, "num_objs": 8})
    elif env_id.startswith("BabyAI-UnlockPickup-S"):
        gym.register(id=env_id, entry_point=UnlockPickupOfSize, kwargs={"room_size": size})
    elif env_id.startswith("BabyAI-Maze4Rooms-S"):
        # GoTo with one object ("num_dists": 1) is BabyAI's GoToObjMaze
        gym.register(id=env_id, entry_point="minigrid.envs.babyai:GoTo",
                     kwargs={"room_size": size, "num_rows": 2, "num_cols": 2, "num_dists": 1, "doors_open": False})
    elif env_id.startswith("BabyAI-Maze9Rooms-S"):
        gym.register(id=env_id, entry_point="minigrid.envs.babyai:GoTo",
                     kwargs={"room_size": size, "num_rows": 3, "num_cols": 3, "num_dists": 1, "doors_open": False})


def minigrid_action_map(env_id, action_set):
    """MiniGrid action indices the agent may use, or None for all 7."""
    if action_set == "full":
        return None
    if action_set == "doorkey":
        # DoorKey's task actions in any environment, so that a network trained on Empty fits DoorKey and the other
        # way round (run_transfer_learning.yml); in Empty, pickup and toggle are then two useless actions
        return [0, 1, 2, 3, 5]
    # "task": only the actions the environment needs, so the agent does not spend exploration on useless ones
    # (e.g. "drop" when there is nothing to drop).  The numbers are positions in MINIGRID_ACTION_NAMES.
    if "Empty" in env_id:
        return [0, 1, 2]                # left, right, forward
    if "DoorKey" in env_id:
        return [0, 1, 2, 3, 5]          # + pickup (key) and toggle (door)
    if "PutNextLocal" in env_id:
        return [0, 1, 2, 3, 4]          # + pickup and drop (an object is carried next to another one)
    if "UnlockPickup" in env_id:
        return [0, 1, 2, 3, 4, 5]       # + pickup, toggle, and drop: the key must be put down before the box can be picked up
    if "Maze4Rooms" in env_id or "Maze9Rooms" in env_id:
        return [0, 1, 2, 5]             # + toggle (the doors between the rooms are closed)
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
    """Reward GOAL_REWARD (+1) for reaching the goal and STEP_REWARD (0: no step penalty) for every other step."""

    def reward(self, reward):
        # MiniGrid's own goal reward shrinks with the number of steps taken (so it is positive only at the goal);
        # the reward returned here depends only on (s, a, s').
        if reward > 0:
            return GOAL_REWARD
        return STEP_REWARD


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
    register_env(env_id)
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

    def __init__(self, observation_dim, num_actions, hidden_size, extra_hidden_layer):
        super().__init__()
        # First layer: only LATENT_SIZE units (configuration section).  Most values of an observation are the same in
        # every state of a layout (walls, empty cells), so the layer has to keep what tells the states apart: its
        # output is the compact representation of the state, the latent.
        self.state_encoder = nn.Sequential(nn.Linear(observation_dim, LATENT_SIZE), nn.ReLU())
        self.hidden_layer = nn.Sequential(nn.Linear(LATENT_SIZE, hidden_size), nn.ReLU())
        # Large grids only (extra_hidden_layer, decided in parse_args): one more hidden layer.  Layer normalisation
        # shifts and scales its hidden_size values to mean 0 and standard deviation 1 for each input on its own, so
        # they cannot all fall below 0, where the ReLU gives 0 and passes no gradient.  (Until 2026-12-21 its output
        # was added to its input, a skip connection; no network has one any more.)
        self.extra_layer = None
        # if extra_hidden_layer:
        #     self.extra_layer = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.LayerNorm(hidden_size), nn.ReLU())
        self.output_layer = nn.Linear(hidden_size, num_actions)

    def forward(self, observations):
        latent = self.state_encoder(observations.float())           # (batch, LATENT_SIZE)
        hidden = self.hidden_layer(latent)                          # (batch, hidden_size)
        if self.extra_layer is not None:
            hidden = self.extra_layer(hidden)                       # (batch, hidden_size)
        return self.output_layer(hidden)                            # (batch, num_actions)


# ============================================================================
# LEARNED PENALTY (ddqn_learned_penalty.py): the penalty network and the transition table
# ============================================================================

class TransitionPenaltyNetwork(nn.Module):
    """MLP that gives a transition s -> s' and the action that made it a score: observations of s and of s',
    (..., observation_dim) each, and one-hot actions (..., num_actions) -> (...,), any real number.  The scores of the
    actions of one state are turned into penalties by penalties_of_all_actions."""

    def __init__(self, observation_dim, num_actions, hidden_size):
        super().__init__()
        # A latent and one hidden layer, with layer normalisation after each, and ONE output: the network rates one
        # (transition, action) pair at a time, it does not choose an action.
        # First layer: the compact representation of ONE state.  s and s' both go through this same layer.
        self.state_encoder = nn.Sequential(
            nn.Linear(observation_dim, LATENT_SIZE),
            # Layer normalisation: for each input on its own, the values of this layer are shifted and scaled to mean 0
            # and standard deviation 1 (then a learned scale and shift per unit).  The hidden values can then not grow
            # during training, which keeps the scores smaller.
            nn.LayerNorm(LATENT_SIZE),
            nn.ReLU(),
        )
        # reads the transition as [z, z', z - z', z' - z] (z, z': the latents of s, s') and the one-hot action
        self.hidden_layer = nn.Sequential(nn.Linear(4 * LATENT_SIZE + num_actions, hidden_size), nn.LayerNorm(hidden_size), nn.ReLU())
        # Output layer: zero weights and the bias PENALTY_INITIAL_SCORE, so every transition starts with the same
        # score whatever its input, and every penalty size at 0.12: the network starts without holding any action
        # back more than another.  No sigmoid follows: the score is the penalty size.
        self.output_layer = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.constant_(self.output_layer.bias, PENALTY_INITIAL_SCORE)

    def forward(self, observations, next_observations, one_hot_actions):
        latents = self.state_encoder(observations.float())               # (..., LATENT_SIZE): z, the latent of s
        next_latents = self.state_encoder(next_observations.float())     # (..., LATENT_SIZE): z', the latent of s'
        # Both differences, so that the ReLU of the next layer can see a change in either direction.  A step that
        # changed nothing has s = s', so z = z' and both differences are exactly 0.
        hidden_inputs = torch.cat([latents, next_latents, latents - next_latents, next_latents - latents, one_hot_actions], dim=-1)   # (..., 4 * LATENT_SIZE + num_actions)
        hidden = self.hidden_layer(hidden_inputs)                        # (..., hidden_size)
        return self.output_layer(hidden).squeeze(-1)                     # (..., 1) -> (...,): the score


class TransitionTable:
    """A memory of what every action did in every state visited so far: (observation of s, a) -> observation of s'."""

    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.next_observation_of = {}       # (bytes of the observation of s, a) -> observation of s'
        # The pairs whose action changed nothing (s' = s), each once, for the revision term of the penalty network's loss
        self.unchanged_observations = []    # observation of s
        self.unchanged_actions = []         # the action a

    def add(self, observation, action, next_observation):
        key = (observation.tobytes(), int(action))
        if key not in self.next_observation_of and np.array_equal(observation, next_observation):
            self.unchanged_observations.append(observation)
            self.unchanged_actions.append(int(action))
        # MiniGrid is deterministic, so the state an action led to is the state it will lead to again
        self.next_observation_of[key] = next_observation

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
                if next_observation is not None:        # this action has been taken in this state before
                    next_observations[row, action] = next_observation
                    known[row, action] = True
        return next_observations, known

    def all_pairs(self):
        """Every (state, action) pair of the table as three arrays, one row per pair: the observations of s,
        (pairs, observation_dim), the actions, (pairs,), and the observations of s', (pairs, observation_dim)."""
        observations, actions, next_observations = [], [], []
        for (observation_bytes, action), next_observation in self.next_observation_of.items():
            observations.append(np.frombuffer(observation_bytes, dtype=np.float32))
            actions.append(action)
            next_observations.append(next_observation)
        return np.array(observations), np.array(actions), np.array(next_observations)

    def save(self, path):
        observations, actions, next_observations = self.all_pairs()
        np.savez_compressed(path, observations=observations, actions=actions, next_observations=next_observations)

    @staticmethod
    def load(path, num_actions):
        table = TransitionTable(num_actions)
        saved = np.load(path)
        for observation, action, next_observation in zip(saved["observations"], saved["actions"], saved["next_observations"]):
            table.add(observation, action, next_observation)
        return table


def scores_of_all_actions(penalty_net, observations, next_observations_of_actions):
    """The penalty network's score of (s, a, s'_a) for every action a of every state of the batch: (batch, num_actions),
    any real numbers.  observations: (batch, observation_dim); next_observations_of_actions: (batch, num_actions, observation_dim)."""
    batch_size, num_actions = next_observations_of_actions.shape[:2]
    observations_per_action = observations.unsqueeze(1).expand(-1, num_actions, -1)                 # (batch, num_actions, observation_dim): s, repeated per action
    # Row a of the identity matrix is the one-hot vector of action a; every state has the same actions, so the matrix
    # is repeated per state: (batch, num_actions, num_actions)
    one_hot_actions = torch.eye(num_actions, device=observations.device).unsqueeze(0).expand(batch_size, -1, -1)
    return penalty_net(observations_per_action, next_observations_of_actions, one_hot_actions)


def penalties_of_all_actions(penalty_net, observations, next_observations_of_actions, known):
    """penalty(s, a, s'_a) of every action a of every state of the batch: (batch, num_actions).
    Each one is PENALTY times the score of its own action: between -1 and 0 as far as the bound term of the loss holds
    the scores in [0, 1] (nothing clamps them here).
    observations: (batch, observation_dim); next_observations_of_actions: (batch, num_actions, observation_dim);
    known: (batch, num_actions) bool, False where the action was never taken in the state (penalty 0).
    Carries the gradient of the penalty network."""
    # The score of each action is its penalty size.  The sizes of a state are not tied to each other and need not
    # add up to anything: all of them can be near 0, or all near 1.
    penalty_sizes = scores_of_all_actions(penalty_net, observations, next_observations_of_actions)  # (batch, num_actions)
    # An action never taken in the state has no s'_a to score.  It gets no penalty, the most hopeful guess, so that
    # it is not held back.
    penalty_sizes = penalty_sizes * known.float()                                                   # 0 where s'_a is unknown
    return PENALTY * penalty_sizes


# ============================================================================
# REPLAY BUFFER
# ============================================================================

# A grid cell as the three numbers it has in the observation (FlatImageAndDirectionWrapper: object type / 10, colour / 5, state / 3)
EMPTY_CELL = np.array([OBJECT_TO_IDX["empty"] / 10.0, 0.0, 0.0], dtype=np.float32)
GOAL_CELL = np.array([OBJECT_TO_IDX["goal"] / 10.0, COLOR_TO_IDX["green"] / 5.0, 0.0], dtype=np.float32)


class ReplayBuffer:
    """Circular buffer of transitions (s, a, r, s', terminated), sampled uniformly at random.  r is the reward the agent
    learns from (with its penalty, if any).  sample() can give part of a batch a hindsight goal (--her)."""

    def __init__(self, capacity, observation_shape, device, grid_width, grid_height):
        self.capacity = capacity
        self.device = device
        self.position = 0       # where the next transition is written
        self.size = 0           # number of transitions stored so far (at most capacity)
        self.observations = np.zeros((capacity, *observation_shape), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, *observation_shape), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        # ---- only read for hindsight goals ----
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.next_agent_cells = np.zeros((capacity, 2), dtype=np.int64)     # (x, y) of the agent in s'
        # Transitions are numbered 0, 1, 2, ... in the order they are added; number n lies in slot n % capacity
        self.transitions_added = 0
        self.transition_numbers = np.zeros(capacity, dtype=np.int64)        # the number of the transition in each slot
        # the number of the LAST transition of the episode the slot's transition belongs to; -1 while that episode is still running
        self.episode_last_numbers = np.full(capacity, -1, dtype=np.int64)
        self.episode_first_number = 0                                       # number of the first transition of the running episode
        self.last_hindsight_share = 0.0     # share of the last batch that was given a hindsight goal
        self.last_hindsight_reached = 0.0   # share of the last batch that reached its hindsight goal (reward GOAL_REWARD)

    def add(self, observation, action, reward, next_observation, terminated, next_agent_cell):
        self.observations[self.position] = observation
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_observations[self.position] = next_observation
        self.terminated[self.position] = terminated
        self.next_agent_cells[self.position] = next_agent_cell
        self.transition_numbers[self.position] = self.transitions_added
        self.episode_last_numbers[self.position] = -1
        self.transitions_added += 1
        self.position = (self.position + 1) % self.capacity      # wrap around: the oldest transition is overwritten
        self.size = min(self.size + 1, self.capacity)

    def end_episode(self):
        """Called after the last transition of an episode was added: its transitions now know where their episode ends."""
        last_number = self.transitions_added - 1
        # an episode longer than the buffer: only its newest `capacity` transitions are still stored
        first_number = max(self.episode_first_number, self.transitions_added - self.capacity)
        numbers_of_episode = np.arange(first_number, last_number + 1)
        self.episode_last_numbers[numbers_of_episode % self.capacity] = last_number
        self.episode_first_number = self.transitions_added      # the next transition starts a new episode

    def clear(self):
        """Forgets every stored transition."""
        self.position = 0
        self.size = 0
        self.transitions_added = 0
        self.episode_first_number = 0       # what follows of the running episode is numbered from 0 again

    def sample(self, batch_size, hindsight_share):
        """A random batch as tensors, each with batch_size as first dimension.  hindsight_share (0 = none): this share
        of the batch is given the cell the agent reached at a later step of the same episode as its goal."""
        buffer_indices = np.random.randint(0, self.size, size=batch_size)
        # indexing with an array of indices copies the rows, so the changes below never reach the buffer
        observations = self.observations[buffer_indices]
        actions = self.actions[buffer_indices]
        rewards = self.rewards[buffer_indices]
        next_observations = self.next_observations[buffer_indices]
        terminated = self.terminated[buffer_indices]

        if hindsight_share > 0:
            batch_rows = np.arange(batch_size)
            # ---- the hindsight goal of every transition: the agent's cell after a later step of the same episode ----
            # The later step is any transition from this one itself to the last of its episode, each equally likely.
            # All of them are still in the buffer, because they were added after this one.
            transition_numbers = self.transition_numbers[buffer_indices]                    # (batch,)
            episode_last_numbers = self.episode_last_numbers[buffer_indices]                # (batch,)
            # the episode is still running: the newest transition is its last one so far
            episode_last_numbers[episode_last_numbers < 0] = self.transitions_added - 1
            later_numbers = np.random.randint(transition_numbers, episode_last_numbers + 1)     # (batch,), upper end excluded
            goal_cells = self.next_agent_cells[later_numbers % self.capacity]               # (batch, 2)
            goal_x = goal_cells[:, 0]
            goal_y = goal_cells[:, 1]

            # ---- the grid images of s and s': the first width * height * 3 values of the observation ----
            image_size = self.grid_width * self.grid_height * 3
            images = observations[:, :image_size].reshape(batch_size, self.grid_width, self.grid_height, 3).copy()
            next_images = next_observations[:, :image_size].reshape(batch_size, self.grid_width, self.grid_height, 3).copy()
            object_types = np.rint(images[:, :, :, 0] * 10.0).astype(np.int64)             # (batch, width, height): object type of every cell of s
            next_object_types = np.rint(next_images[:, :, :, 0] * 10.0).astype(np.int64)
            type_at_goal = object_types[batch_rows, goal_x, goal_y]                         # (batch,): what s shows in the goal cell
            next_type_at_goal = next_object_types[batch_rows, goal_x, goal_y]               # (batch,): what s' shows there

            # ---- which transitions get the hindsight goal ----
            # s' shows the agent in the goal cell: this step reached the goal
            reached_goal = next_type_at_goal == OBJECT_TO_IDX["agent"]
            # The goal can only be drawn into a cell that is empty in s, and that is empty or holds the agent in s'.
            # That leaves out the cell of the key or the door (drawing the goal there would erase them), the cell the
            # agent already stands in (it cannot reach a goal it is on), and the real goal's own cell (the transition
            # that reached the real goal keeps it).  Those transitions keep the real goal.
            goal_can_be_drawn = (type_at_goal == OBJECT_TO_IDX["empty"]) & ((next_type_at_goal == OBJECT_TO_IDX["empty"]) | reached_goal)
            gets_hindsight_goal = (np.random.random(batch_size) < hindsight_share) & goal_can_be_drawn    # (batch,)
            reached_goal = reached_goal & gets_hindsight_goal

            # ---- redraw the goal in s and s' ----
            # the real goal's cell becomes an empty cell: (batch, width, height) masks, True only in rows that get a hindsight goal
            images[(object_types == OBJECT_TO_IDX["goal"]) & gets_hindsight_goal[:, None, None]] = EMPTY_CELL
            next_images[(next_object_types == OBJECT_TO_IDX["goal"]) & gets_hindsight_goal[:, None, None]] = EMPTY_CELL
            images[batch_rows[gets_hindsight_goal], goal_x[gets_hindsight_goal], goal_y[gets_hindsight_goal]] = GOAL_CELL
            # in s' the goal is drawn only where the agent has not reached it: an agent on the goal hides it, as in MiniGrid
            still_ahead = gets_hindsight_goal & ~reached_goal
            next_images[batch_rows[still_ahead], goal_x[still_ahead], goal_y[still_ahead]] = GOAL_CELL
            observations[:, :image_size] = images.reshape(batch_size, image_size)
            next_observations[:, :image_size] = next_images.reshape(batch_size, image_size)

            # ---- the reward and the end of the episode for the hindsight goal ----
            # A transition with a hindsight goal did not reach the real goal, so its stored reward is STEP_REWARD.
            # Where it reaches the hindsight goal the step reward is exchanged for the goal reward, and the episode
            # ends there, as it does at the real goal.
            rewards[reached_goal] += GOAL_REWARD - STEP_REWARD
            terminated[reached_goal] = 1.0
            self.last_hindsight_share = float(gets_hindsight_goal.mean())
            self.last_hindsight_reached = float(reached_goal.mean())

        return (
            torch.tensor(observations, device=self.device),
            torch.tensor(actions, device=self.device),
            torch.tensor(rewards, device=self.device),
            torch.tensor(next_observations, device=self.device),
            torch.tensor(terminated, device=self.device),
        )


# ============================================================================
# TRAINING
# ============================================================================

def td_update(q_net, target_net, optimizer, observations, actions, rewards, next_observations, terminated, double_dqn):
    """One TD step of q_net on a batch.  Returns the loss, and the mean and the maximum of Q(s, a) of the actions taken.
    Used for the one Q-network of the baseline and the reward-shaped agent, and for the critic and the actor of the
    learned-penalty agent (which differ only in the rewards they are given)."""
    # TD target y = r + gamma * Q(s', a*) * (1 - terminated); no gradient flows through the target
    with torch.no_grad():
        if double_dqn:
            # Double DQN: y = r + gamma * Q_target(s', argmax_a Q_online(s', a))
            # the online network selects a*, the target network evaluates it
            best_next_actions = q_net(next_observations).argmax(dim=1, keepdim=True)                  # (batch, 1)
            next_q_values = target_net(next_observations).gather(1, best_next_actions).squeeze(1)     # (batch,)
        else:
            # DQN: y = r + gamma * max_a Q_target(s', a)
            # the target network both selects and evaluates a*, which overestimates Q
            next_q_values = target_net(next_observations).max(dim=1).values                          # (batch,)
        td_target = rewards + GAMMA * next_q_values * (1.0 - terminated)

    # Q(s, a) of the actions that were taken: (batch, num_actions) -> (batch,)
    q_values_taken = q_net(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
    td_loss = F.mse_loss(q_values_taken, td_target)

    optimizer.zero_grad()
    td_loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), MAX_GRADIENT_NORM)
    optimizer.step()
    return float(td_loss.item()), float(q_values_taken.mean().item()), float(q_values_taken.max().item())


def train(args, double_dqn, penalty_type):
    """Trains one agent and writes its logs and trained networks to <results_dir>/<env_id>__<exp_name>__<seed>__<timestamp>/.
    penalty_type: "none", "stuck" (the manual penalty in the reward) or "learned" (critic, penalty network and actor)."""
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
        learning_rate=LEARNING_RATE, gamma=GAMMA, latent_size=LATENT_SIZE, hidden_size=HIDDEN_SIZE, buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE,
        learning_starts=LEARNING_STARTS, train_frequency=TRAIN_FREQUENCY, target_network_frequency=TARGET_NETWORK_FREQUENCY,
        start_epsilon=START_EPSILON, exploration_power=EXPLORATION_POWER, penalty=PENALTY,
        penalty_start_fraction=PENALTY_START_FRACTION, penalty_end_fraction=PENALTY_END_FRACTION, penalty_turn_steps=PENALTY_TURN_STEPS,
        penalty_initial_score=PENALTY_INITIAL_SCORE, penalty_pretrain_updates=PENALTY_PRETRAIN_UPDATES,
        penalty_bound_weight=PENALTY_BOUND_WEIGHT, penalty_revision_weight=PENALTY_REVISION_WEIGHT, goal_reward=GOAL_REWARD, step_reward=STEP_REWARD,
        double_dqn=double_dqn, penalty_type=penalty_type,
    )
    with open(run_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)

    tensorboard = SummaryWriter(f"runs/{run_name}")
    tensorboard.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in config.items()))

    episode_file = open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8")
    metric_file = open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8")
    # episodic_return is the original environment reward; shaped_episodic_return is the reward the agent learns from
    # (original reward + penalty).  The two are equal for the baseline.
    episode_writer = csv.DictWriter(episode_file, fieldnames=["global_step", "episodic_return", "shaped_episodic_return",
                                                              "episodic_length", "goal_reached", "epsilon"])
    # Both files describe the agent that is evaluated (for the learned penalty: the actor); the critic's own numbers
    # are the three critic_ columns
    metric_writer = csv.DictWriter(metric_file, fieldnames=[
        "global_step", "epsilon", "td_loss", "q_value", "max_q", "stuck_rate", "mean_penalty",
        # learned penalty only
        "penalty_stuck", "penalty_move", "penalty_greedy", "penalty_loss", "critic_td_loss", "critic_q_value", "critic_goal_rate",
        # --her only: the share of the last batch that was given a hindsight goal, and the share that reached it
        # (learned penalty: of the critic's last batch)
        "hindsight_share", "hindsight_reached",
    ])
    episode_writer.writeheader()
    metric_writer.writeheader()

    # ---- environment ----
    env = make_env(args.env_id, args.seed, args.action_set, args.max_steps)
    observation, _ = env.reset(seed=args.seed)
    observation_shape = env.observation_space.shape
    observation_dim = int(np.prod(observation_shape))
    num_actions = env.action_space.n
    grid_width = env.unwrapped.width
    grid_height = env.unwrapped.height
    if args.her and "Empty" not in args.env_id and "DoorKey" not in args.env_id:
        # a hindsight goal is a goal cell drawn somewhere else, and only these two tasks are "walk to the goal cell"
        raise ValueError("--her needs an environment whose task is to reach a goal cell (Empty or DoorKey)")
    if args.her and penalty_type == "stuck":
        raise ValueError("--her is for the baseline agent and the critic of the learned-penalty agent, not for the reward-shaped agent")
    # Share of a batch that is given a hindsight goal (0 = none), for the two buffers that hold the original reward.
    # The actor's buffer of the learned-penalty agent never gets one: its reward carries the penalty.
    replay_hindsight_share = args.her_share if (args.her and penalty_type == "none") else 0.0      # replay_buffer of the baseline agent
    critic_hindsight_share = args.her_share if (args.her and penalty_type == "learned") else 0.0   # critic_buffer of the learned-penalty agent
    print(f"[{args.exp_name}] env={args.env_id}")
    print(f"[{args.exp_name}] State Space Size: {observation_dim} features")
    print(f"[{args.exp_name}] Action Space Size: {num_actions} actions {action_names(args.env_id, args.action_set, num_actions)}")
    print(f"[{args.exp_name}] device={device}")

    # ---- networks ----
    # q_net is trained and chooses the actions; target_net is a periodically refreshed copy that provides the TD targets.
    # (For the learned penalty q_net, target_net and replay_buffer are the ACTOR's; the critic is created below.)
    q_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE, args.extra_hidden_layer).to(device)
    target_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE, args.extra_hidden_layer).to(device)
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
    replay_buffer = ReplayBuffer(BUFFER_SIZE, observation_shape, device, grid_width, grid_height)

    # ---- learned penalty: the critic (a second, baseline agent), the penalty network and the transition table ----
    learned_penalty = penalty_type == "learned"
    if learned_penalty:
        # The critic is a baseline agent of its own: its own environment, Q-network (own random weights) and replay
        # buffer.  Nothing of the actor reaches it, so a wrong penalty cannot damage it.
        critic_env = make_env(args.env_id, args.seed, args.action_set, args.max_steps)
        critic_env.action_space.seed(args.seed + 1)     # another seed than the actor's, or its random actions would repeat the actor's one for one
        critic_observation, _ = critic_env.reset(seed=args.seed)        # the same first map as the actor's
        critic_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE, args.extra_hidden_layer).to(device)
        critic_target_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE, args.extra_hidden_layer).to(device)
        critic_target_net.load_state_dict(critic_net.state_dict())
        critic_optimizer = torch.optim.Adam(critic_net.parameters(), lr=LEARNING_RATE)
        critic_buffer = ReplayBuffer(BUFFER_SIZE, observation_shape, device, grid_width, grid_height)      # the critic's own transitions, original reward
        recent_critic_goals = deque(maxlen=100)     # 1 / 0 per episode of the critic: goal reached
        # penalty_net is trained in its turns; penalty_target_net holds the penalties the actor learns in its turn
        # (a snapshot of penalty_net taken when that turn starts; the two are equal throughout the actor's turn)
        penalty_net = TransitionPenaltyNetwork(observation_dim, num_actions, HIDDEN_SIZE).to(device)
        penalty_target_net = TransitionPenaltyNetwork(observation_dim, num_actions, HIDDEN_SIZE).to(device)
        if args.load_model:
            # Transfer learning: the critic and the penalty network of the source run lie next to its q_net.pt
            source_run_dir = Path(args.load_model).parent
            critic_net.load_state_dict(torch.load(source_run_dir / "critic_net.pt", map_location=device))
            critic_target_net.load_state_dict(critic_net.state_dict())
            penalty_net.load_state_dict(torch.load(source_run_dir / "penalty_net.pt", map_location=device))
        penalty_target_net.load_state_dict(penalty_net.state_dict())
        penalty_optimizer = torch.optim.Adam(penalty_net.parameters(), lr=LEARNING_RATE)       # the Q-networks' learning rate
        transition_table = TransitionTable(num_actions)     # filled by the transitions of both agents
        # Draws the batches of the pre-training and of the revision term.  Its own generator: the random numbers of
        # the two agents are not shifted by it.
        penalty_random = np.random.default_rng(args.seed)
        penalty_start_step = PENALTY_START_FRACTION * args.total_timesteps      # the warm-up (no penalty) ends here
        penalty_end_step = PENALTY_END_FRACTION * args.total_timesteps          # the turns end here; the actor trains on
        previous_phase = "warm-up"                                              # phase of the previous step (see the loop)
        print(f"[{args.exp_name}] learned penalty: MLP that turns s and s' ({observation_dim} values each) into latents z and z' of {LATENT_SIZE} values with one first layer, "
              f"then reads [z, z', z - z', z' - z] and the one-hot action with a hidden layer of {HIDDEN_SIZE} units "
              f"and 1 output, the score; the penalty of an action is {PENALTY} times its own score, with no sigmoid "
              f"(every score starts at {PENALTY_INITIAL_SCORE}; a loss term of weight {PENALTY_BOUND_WEIGHT} keeps the scores in [0, 1]).  "
              f"{'The penalties of the loaded network' if args.load_model else 'No penalty'} until step {penalty_start_step:.0f}, "
              f"{'no pre-training' if args.load_model else f'{PENALTY_PRETRAIN_UPDATES} supervised pre-training steps there (score 1 where the action changed nothing, 0 elsewhere)'}, "
              f"then turns of {PENALTY_TURN_STEPS} steps until step {penalty_end_step:.0f}; in its turns the penalty network also "
              f"revises stored transitions that changed nothing towards score 1 (weight {PENALTY_REVISION_WEIGHT})")
        last_penalty_loss = float("nan")            # loss of the last gradient step of the penalty network, for metrics.csv
        last_critic_td_loss = float("nan")          # TD loss and mean Q(s, a) of the critic's last step
        last_critic_mean_q = 0.0
        recent_rating_stuck = deque(maxlen=1000)    # the penalty size (0 to 1) of recent transitions that changed nothing
        recent_rating_moved = deque(maxlen=1000)    # of recent transitions that changed the observation
        recent_rating_greedy = deque(maxlen=1000)   # of the recent transitions made by a greedy choice
        # Snapshot of the penalties for plot_penalty_snapshot.py: one list entry per recorded step (see SNAPSHOT_STEPS)
        snapshot_frames = []                        # a picture of the grid in the state s, (height, width, 3) each
        # pixels per grid cell in that picture: the whole picture is about 256 pixels wide, a cell at least 4
        snapshot_tile_pixels = max(4, 256 // max(env.unwrapped.width, env.unwrapped.height))
        snapshot_raw_scores = []                    # the scores of all actions of the state, (num_actions,) each
        snapshot_penalty_sizes = []                 # the penalty sizes: the same scores, with 0 for an unknown s'_a
        snapshot_known = []                         # which actions had a known s'_a at that step
        snapshot_actions = []                       # the action the actor took
        snapshot_greedy = []                        # whether that action was the greedy one (False: a random action)
        snapshot_started = False                    # True from the first step of the recorded episode
        snapshot_finished = False                   # True once SNAPSHOT_STEPS steps are recorded or that episode has ended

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
    first_goal_seen = False                                             # only for the "first goal" message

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
                progress_bar.write(f"[{args.exp_name}] step {global_step}: warm-up over, the penalty network's first turn starts")
                if not args.load_model:     # a loaded penalty network was already trained in its source run
                    # ---- supervised pre-training of the penalty network, once, before its first turn ----
                    # Data: every (state, action) pair the two agents made in the warm-up, with the state s' it led to
                    pretrain_observations, pretrain_actions, pretrain_next_observations = transition_table.all_pairs()
                    # Label 1 where the action changed nothing (s' = s), 0 where it changed the state: (pairs,)
                    pretrain_labels = (pretrain_observations == pretrain_next_observations).all(axis=1).astype(np.float32)
                    for _ in range(PENALTY_PRETRAIN_UPDATES):
                        pair_numbers = penalty_random.integers(0, len(pretrain_labels), size=BATCH_SIZE)        # (batch,): rows of the table
                        one_hot_actions = F.one_hot(torch.tensor(pretrain_actions[pair_numbers], device=device), num_actions).float()   # (batch, num_actions)
                        scores = penalty_net(torch.tensor(pretrain_observations[pair_numbers], device=device),
                                             torch.tensor(pretrain_next_observations[pair_numbers], device=device), one_hot_actions)    # (batch,)
                        # Squared difference between the score, which is the penalty size, and the label (0 or 1)
                        pretrain_loss = F.mse_loss(scores, torch.tensor(pretrain_labels[pair_numbers], device=device))
                        penalty_optimizer.zero_grad()
                        pretrain_loss.backward()
                        torch.nn.utils.clip_grad_norm_(penalty_net.parameters(), MAX_GRADIENT_NORM)
                        penalty_optimizer.step()
                    # Kept next to the final penalty_net.pt, so that plot_network_weights.py can show what the turns
                    # changed after the pre-training.
                    torch.save(penalty_net.state_dict(), run_dir / "penalty_net_pretrained.pt")
                    progress_bar.write(f"[{args.exp_name}] penalty network pre-trained on {len(pretrain_labels)} (state, action) pairs, "
                                       f"{int(pretrain_labels.sum())} of them change nothing; loss of the last step {pretrain_loss.item():.4f}")
            previous_phase = phase

        # ---- choose an action (epsilon-greedy) ----
        # epsilon falls from start_epsilon to end_epsilon as (1 - progress) ** EXPLORATION_POWER over decay_steps
        # (0.5: a square root, higher than the straight line all the way), then stays at end_epsilon
        decay_progress = min(global_step / decay_steps, 1.0)
        epsilon = args.end_epsilon + (start_epsilon - args.end_epsilon) * (1.0 - decay_progress) ** EXPLORATION_POWER
        action_is_greedy = random.random() >= epsilon
        if not action_is_greedy:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                observation_tensor = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                q_values = q_net(observation_tensor)                                                            # (1, num_actions)
                # every agent takes argmax_a Q(s, a); the actor's Q-values already contain the learned penalties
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

        # ---- learned penalty: the picture of the state s for the snapshot, taken before the step changes the grid ----
        if learned_penalty and not snapshot_finished:
            # the snapshot starts with the first episode that begins in the second half of training
            # (episode_length is 0 on the first step of an episode)
            if episode_length == 0 and global_step >= args.total_timesteps // 2:
                snapshot_started = True
            if snapshot_started:
                snapshot_frames.append(env.unwrapped.get_frame(highlight=False, tile_size=snapshot_tile_pixels))

        # ---- act ----
        next_observation, env_reward, terminated, truncated, _ = env.step(action)
        observation_unchanged = bool(np.array_equal(observation, next_observation))     # e.g. the agent walked into a wall

        # ---- penalty of this transition (zero or negative), added to the reward the agent learns from ----
        if learned_penalty:
            transition_table.add(observation, action, next_observation)     # so that s'_a of this action is known next time
            with torch.no_grad():
                observation_tensor = torch.tensor(observation, device=device).unsqueeze(0)              # (1, observation_dim)
                # s'_a of every action taken so far in this state (the action just taken is among them).  Only the
                # penalty of the action taken goes into the reward; those of the other actions are for the snapshot below
                next_observations_here, known_here = transition_table.next_observations(observation[None, :])
                next_observations_here = torch.tensor(next_observations_here, device=device)            # (1, num_actions, observation_dim)
                known_here = torch.tensor(known_here, device=device)                                    # (1, num_actions)
                # The penalty of this transition, stored with it: that of the snapshot taken when the actor's turn
                # started (it stays the same through the penalty turn that follows).  None in the warm-up, unless the
                # penalty network was loaded (transfer learning): then penalty_target_net holds the source run's penalties
                penalty = 0.0
                if phase != "warm-up" or args.load_model:
                    penalty = float(penalties_of_all_actions(penalty_target_net, observation_tensor, next_observations_here, known_here)[0, action].item())
                # the penalty size (the score; 0 to 1 while the bound holds) the network in training gives this transition, for the metrics
                rating = float(penalties_of_all_actions(penalty_net, observation_tensor, next_observations_here, known_here)[0, action].item() / PENALTY)
                # ---- snapshot from the middle of training: the scores behind the penalties of this state ----
                # (its picture was stored before the step, above)
                if snapshot_started and not snapshot_finished:
                    # penalty_target_net: the network whose penalties the actor's reward carries at this step
                    snapshot_raw_scores.append(scores_of_all_actions(penalty_target_net, observation_tensor, next_observations_here)[0].cpu().numpy())
                    snapshot_penalty_sizes.append((penalties_of_all_actions(penalty_target_net, observation_tensor, next_observations_here, known_here)[0] / PENALTY).cpu().numpy())
                    snapshot_known.append(known_here[0].cpu().numpy())
                    snapshot_actions.append(action)
                    snapshot_greedy.append(action_is_greedy)
                    snapshot_finished = len(snapshot_actions) == SNAPSHOT_STEPS or terminated or truncated
                    if snapshot_finished:
                        # written now and not at the end of training, so that a run that is stopped later still has it;
                        # one row per recorded step
                        np.savez_compressed(run_dir / "penalty_snapshot.npz", frames=np.array(snapshot_frames),
                                            raw_scores=np.array(snapshot_raw_scores), penalty_sizes=np.array(snapshot_penalty_sizes),
                                            known=np.array(snapshot_known), actions=np.array(snapshot_actions), greedy=np.array(snapshot_greedy),
                                            action_names=np.array(action_names(args.env_id, args.action_set, num_actions)))
            (recent_rating_stuck if observation_unchanged else recent_rating_moved).append(rating)
            if action_is_greedy:
                recent_rating_greedy.append(rating)
        elif penalty_type == "stuck" and observation_unchanged:
            penalty = PENALTY                   # r + PENALTY whenever the observation does not change
        else:
            penalty = 0.0                       # "none", or a "stuck" agent that moved: the environment reward r alone
        recent_stuck.append(float(observation_unchanged))
        recent_penalty.append(float(penalty))

        # ---- store the transition ----
        # `terminated` is stored, not `terminated or truncated`: when an episode is cut by the step limit, s' is an
        # ordinary state, so the TD target must still bootstrap from it.
        # The reward the agent learns from is stored, r + penalty: the learned-penalty actor is the reward-shaped agent
        # with the penalty network's value in place of the fixed rule.
        replay_buffer.add(observation, action, float(env_reward + penalty), next_observation, float(terminated), env.unwrapped.agent_pos)
        episode_return += float(env_reward)                     # the original environment reward, never the shaped one
        shaped_episode_return += float(env_reward + penalty)
        episode_length += 1
        observation = next_observation

        # ---- end of episode ----
        if terminated or truncated:
            replay_buffer.end_episode()
            # The reward is positive only on the step that reaches the goal.
            reached_goal = env_reward > 0
            recent_goals.append(float(reached_goal))
            goal_rate = float(np.mean(recent_goals))
            best_goal_rate = max(best_goal_rate, goal_rate)
            if reached_goal and not first_goal_seen:
                first_goal_seen = True
                progress_bar.write(f"[{args.exp_name}] first goal at step {global_step}")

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

        # ---- learned penalty: the critic's own step, in its own environment, exactly as a baseline agent ----
        if learned_penalty:
            if random.random() < epsilon:           # the same epsilon schedule as the actor's
                critic_action = critic_env.action_space.sample()
            else:
                with torch.no_grad():
                    critic_observation_tensor = torch.tensor(critic_observation, dtype=torch.float32, device=device).unsqueeze(0)
                    critic_action = int(torch.argmax(critic_net(critic_observation_tensor), dim=1).item())
            critic_next_observation, critic_reward, critic_terminated, critic_truncated, _ = critic_env.step(critic_action)
            transition_table.add(critic_observation, critic_action, critic_next_observation)
            critic_buffer.add(critic_observation, critic_action, float(critic_reward), critic_next_observation, float(critic_terminated),
                              critic_env.unwrapped.agent_pos)
            critic_observation = critic_next_observation
            if critic_terminated or critic_truncated:
                critic_buffer.end_episode()
                recent_critic_goals.append(float(critic_reward > 0))
                if args.fixed_layout:
                    critic_observation, _ = critic_env.reset(seed=args.seed)
                else:
                    critic_observation, _ = critic_env.reset()

        # ---- one gradient step on a replay batch ----
        if global_step > learning_starts and global_step % TRAIN_FREQUENCY == 0:
            if learned_penalty:
                # ---- critic: a TD step on the ORIGINAL reward, on a batch of ITS OWN buffer, in every phase ----
                (critic_batch_observations, critic_batch_actions, critic_batch_rewards, critic_batch_next_observations,
                 critic_batch_terminated) = critic_buffer.sample(BATCH_SIZE, critic_hindsight_share)
                last_critic_td_loss, last_critic_mean_q, _ = td_update(
                    critic_net, critic_target_net, critic_optimizer, critic_batch_observations, critic_batch_actions,
                    critic_batch_rewards, critic_batch_next_observations, critic_batch_terminated, double_dqn)

            # The actor's buffer is emptied whenever its penalties change: no step until it holds one batch again.
            # (The buffer of the other agents is never emptied.)
            if not learned_penalty or replay_buffer.size >= BATCH_SIZE:
                # a batch of the evaluated agent's own transitions; batch_rewards holds the penalty, if any.
                # Hindsight goals only for the baseline agent with --her (replay_hindsight_share is 0 for all others).
                (batch_observations, batch_actions, batch_rewards, batch_next_observations,
                 batch_terminated) = replay_buffer.sample(BATCH_SIZE, replay_hindsight_share)

                if not learned_penalty or phase != "penalty":
                    # ---- baseline, reward-shaped agent, and the actor outside the penalty network's turns: a TD step ----
                    # y = stored reward + gamma * Q_target(s', argmax_a Q(s', a)).  For the actor the stored reward is
                    # r + penalty(s, s'), and Q, Q_target are its own networks: the critic takes no part in its target.
                    last_td_loss, last_mean_q, last_max_q = td_update(
                        q_net, target_net, optimizer, batch_observations, batch_actions, batch_rewards,
                        batch_next_observations, batch_terminated, double_dqn)
                else:
                    # ---- penalty network: a gradient step on the states of a batch of the actor's buffer, in its turns ----
                    # s'_a of every action a of every state of the batch, from the transitions the two agents made
                    next_observations_of_actions, known = transition_table.next_observations(batch_observations.cpu().numpy())
                    next_observations_of_actions = torch.tensor(next_observations_of_actions, device=device)   # (batch, num_actions, observation_dim)
                    known = torch.tensor(known, device=device)                                                 # (batch, num_actions): False where a was never taken in s
                    with torch.no_grad():
                        # The critic's value of every action, on the original reward: the critic knows nothing of
                        # penalties.  (Its target copy, which stands still between two refreshes.)
                        critic_q_values = critic_target_net(batch_observations)                                # (batch, num_actions): Q_critic(s, a)
                        actor_q_values = q_net(batch_observations)                                             # (batch, num_actions): the frozen actor
                        # the penalties the frozen actor learned, 0 for an unknown s'_a
                        old_penalties = penalties_of_all_actions(penalty_target_net, batch_observations, next_observations_of_actions, known)
                    # The scores being trained (with gradient): the penalty size of every action of every state
                    new_scores = scores_of_all_actions(penalty_net, batch_observations, next_observations_of_actions)   # (batch, num_actions)
                    # Their penalties, 0 for an unknown s'_a (what penalties_of_all_actions returns).  Each is PENALTY
                    # times its own score, so the network can change the penalty of one action of a state without
                    # changing those of the others.
                    new_penalties = PENALTY * new_scores * known.float()                                       # (batch, num_actions)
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
                    # gradient from this term.  Mean over the actions with a known s'_a (the others are not scored).
                    distance_outside = torch.relu(-new_scores) + torch.relu(new_scores - 1.0)                  # (batch, num_actions)
                    bound_loss = (distance_outside.square() * known.float()).sum() / known.float().sum().clamp(min=1.0)

                    # Revision term: a batch of the stored transitions that changed nothing (s' = s), drawn from all
                    # of them, is pulled back to score 1, the label they had in the pre-training.
                    revision_loss = torch.zeros((), device=device)
                    if transition_table.unchanged_actions:
                        pair_numbers = penalty_random.integers(0, len(transition_table.unchanged_actions), size=BATCH_SIZE)    # (batch,)
                        unchanged_observations = torch.tensor(np.array([transition_table.unchanged_observations[number] for number in pair_numbers]), device=device)   # (batch, observation_dim)
                        unchanged_actions = torch.tensor([transition_table.unchanged_actions[number] for number in pair_numbers], device=device)                     # (batch,)
                        # s' = s, so the same observations are given as s and as s'
                        unchanged_scores = penalty_net(unchanged_observations, unchanged_observations, F.one_hot(unchanged_actions, num_actions).float())            # (batch,)
                        revision_loss = (unchanged_scores - 1.0).square().mean()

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
            metric_row = {
                "global_step": global_step,
                "epsilon": epsilon,
                "td_loss": last_td_loss,
                "q_value": last_mean_q,
                "max_q": last_max_q,
                "stuck_rate": float(np.mean(recent_stuck)) if recent_stuck else 0.0,
                "mean_penalty": float(np.mean(recent_penalty)) if recent_penalty else 0.0,
            }
            if args.her:
                # the buffer that gets the hindsight goals: the critic's for the learned penalty, the agent's own otherwise
                hindsight_buffer = critic_buffer if learned_penalty else replay_buffer
                metric_row["hindsight_share"] = hindsight_buffer.last_hindsight_share
                metric_row["hindsight_reached"] = hindsight_buffer.last_hindsight_reached
            if learned_penalty:
                # The mean penalty size (0 to 1; the penalty is PENALTY times it) the network gives the recent transitions
                # that changed nothing, for the recent moving ones and for those made by a greedy choice; "" leaves the
                # CSV cell empty while nothing of that kind has been seen
                metric_row["penalty_stuck"] = float(np.mean(recent_rating_stuck)) if recent_rating_stuck else ""
                metric_row["penalty_move"] = float(np.mean(recent_rating_moved)) if recent_rating_moved else ""
                metric_row["penalty_greedy"] = float(np.mean(recent_rating_greedy)) if recent_rating_greedy else ""
                metric_row["penalty_loss"] = last_penalty_loss         # nan until the first step of the penalty network
                metric_row["critic_td_loss"] = last_critic_td_loss
                metric_row["critic_q_value"] = last_critic_mean_q
                metric_row["critic_goal_rate"] = float(np.mean(recent_critic_goals)) if recent_critic_goals else ""   # the critic's own last 100 episodes
            metric_writer.writerow(metric_row)
            metric_file.flush()
            tensorboard.add_scalar("losses/td_loss", last_td_loss, global_step)
            tensorboard.add_scalar("losses/q_values", last_mean_q, global_step)
            tensorboard.add_scalar("losses/max_q", last_max_q, global_step)
            tensorboard.add_scalar("charts/epsilon", epsilon, global_step)

    # ---- save ----
    torch.save(q_net.state_dict(), run_dir / "q_net.pt")
    if learned_penalty:
        torch.save(critic_net.state_dict(), run_dir / "critic_net.pt")
        torch.save(penalty_net.state_dict(), run_dir / "penalty_net.pt")
        transition_table.save(run_dir / "transition_table.npz")      # so that the plots can draw the penalty of every transition the two agents made
        print(f"[{args.exp_name}] learned penalty: the two agents made {len(transition_table.next_observation_of)} different (state, action) pairs")
        critic_env.close()
    np.save(run_dir / "state_action_counts.npy", state_action_counts)
    np.save(run_dir / "state_action_counts_last_half.npy", state_action_counts_last_half)
    np.save(run_dir / "state_action_counts_last_quarter.npy", state_action_counts_last_quarter)
    episode_file.close()
    metric_file.close()
    tensorboard.close()
    env.close()
    print(f"Done. Results: {run_dir}")
