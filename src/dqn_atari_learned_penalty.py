"""Atari Double DQN (18 actions) with the learned penalty of the MiniGrid agents: a second network rates the change
an action makes to the state and filters the Q-values, a = argmax_a [Q(s, a) - penalty(s, s'_a)].  It is trained by
a policy gradient on the original reward with the Q-network as critic.  --state-space raw rates the change of the
screen, with s'_a of every action taken from a copy of the emulator; --state-space vqvae rates the change of the
VQ-VAE code, with s'_a from a transition table of codes.  --agent ddqn_baseline is the same Double DQN alone."""

import argparse
import csv
import json
import random
import time
from collections import deque
from pathlib import Path

import ale_py
import cv2
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# the Q-network and the VQ-VAE are those of the hand-rule agent, unchanged
from dqn_atari_vqvae_masked import VQVAE_BATCH_SIZE, VQVAE_LEARNING_RATE, AtariVQVAE, QNetwork

gym.register_envs(ale_py)


# ============================================================================
# CONFIGURATION
# ============================================================================
# Every hyperparameter is decided in this section; the command line only names the game, the agent, the state space,
# the seed and the number of steps.

# Double DQN (the values of dqn_atari_vqvae_masked.py)
LEARNING_RATE = 1e-4
GAMMA = 0.99
BUFFER_SIZE = 10_000                # replay buffer capacity, in transitions
BATCH_SIZE = 32
LEARNING_STARTS = 10_000            # steps collected before the first update of either network
TRAIN_FREQUENCY = 4                 # one gradient step every this many env steps
TARGET_NETWORK_FREQUENCY = 1000     # copy q_net -> target_net every this many env steps
EXPLORATION_FRACTION = 0.1          # epsilon falls linearly from 1.0 to END_EPSILON over this fraction of training
END_EPSILON = 0.01

# Learned penalty (--agent ddqn_learned_penalty).  A second network, the penalty network, reads the change s - s'_a
# that action a makes to the state and gives a number in (0, 1), rounded to the penalty of that action: 1 (held back)
# or 0.  The agent takes a = argmax_a [Q(s, a) - penalty(s, s'_a) * spread(s)], where spread(s) = max_a Q - min_a Q
# (Atari Q-values have no fixed range, so "1" is measured in units of the Q-value spread of the state: a held-back
# action falls to or below the lowest Q-value).  The Q-network learns from the original reward only; the penalty
# network is trained by a policy gradient on the original reward with the TARGET Q-network as critic (written out in
# train()).  Both networks have a target copy refreshed every TARGET_NETWORK_FREQUENCY steps: the target Q-network
# gives the TD targets and the critic of the penalty step, the target penalty network is the one the agent acts with.
PENALTY_INITIAL_LOGIT = -2.0        # logit of every transition before training: sigmoid(-2) = 0.12, so every penalty starts at 0
PENALTY_LR = 1e-3                   # Adam learning rate of the penalty network

# VQ-VAE (--state-space vqvae): the settings of dqn_atari_vqvae_masked.py.  One code per observation.
VQVAE_DATASET_SIZE = 5000           # random-policy observations the VQ-VAE is trained on
VQVAE_EPOCHS = 10
NUM_EMBEDDINGS = 256                # codebook size K = number of discrete states
EMBEDDING_DIM = 8                   # dimension of each codebook vector

FRAME_SKIP = 4                      # one agent step = 4 emulator frames (standard Atari preprocessing)
SCREEN_SIZE = 84                    # frames are resized to 84x84
MAX_GRADIENT_NORM = 10.0            # gradients are clipped to this norm before every optimizer step
LOG_INTERVAL = 1000                 # steps between two rows of metrics.csv


def parse_args():
    parser = argparse.ArgumentParser(description="Atari Double DQN with a learned penalty on the Q-values")
    parser.add_argument("--env-id", default="ALE/DemonAttack-v5")
    parser.add_argument("--agent", choices=["ddqn_baseline", "ddqn_learned_penalty"], default="ddqn_learned_penalty")
    parser.add_argument("--state-space", choices=["raw", "vqvae"], default="raw")   # what the penalty network reads: frames or VQ-VAE codes
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    # label of the run in folder names and plots: ddqn_baseline, ddqn_learned_penalty_raw or ddqn_learned_penalty_vqvae
    args.exp_name = args.agent if args.agent == "ddqn_baseline" else f"{args.agent}_{args.state_space}"
    return args


# ============================================================================
# ENVIRONMENT
# ============================================================================

def make_env(env_id, seed):
    """Standard Atari preprocessing (frame skip 4, grayscale 84x84, 4 stacked frames), all 18 actions, no sticky actions."""
    # frameskip=1 in the game itself, because AtariPreprocessing does the frame skipping; repeat_action_probability=0
    # makes the game deterministic, so that the frame an action WOULD produce (next_frames_of_all_actions) is exact
    env = gym.make(env_id, frameskip=1, full_action_space=True, repeat_action_probability=0.0)
    # scale_obs=False keeps uint8 pixels; the networks divide by 255 themselves
    env = gym.wrappers.AtariPreprocessing(env, frame_skip=FRAME_SKIP, screen_size=SCREEN_SIZE, grayscale_obs=True, scale_obs=False)
    env = gym.wrappers.FrameStackObservation(env, 4)      # observation (4, 84, 84): the newest frame is observation[3]
    env.action_space.seed(seed)     # makes the random actions repeatable for a given seed
    env.reset(seed=seed)
    return env


def next_frames_of_all_actions(env, num_actions):
    """The 84x84 frame that each action would produce from the current emulator state, (num_actions, 84, 84) uint8:
    the Atari counterpart of the MiniGrid transition table (s'_a of every action a)."""
    ale = env.unwrapped.ale
    saved_state = ale.cloneState()
    frames = np.zeros((num_actions, SCREEN_SIZE, SCREEN_SIZE), dtype=np.uint8)
    last_two_screens = np.zeros((2, *ale.getScreenDims()), dtype=np.uint8)      # (2, 210, 160): the last two emulator frames
    for action in range(num_actions):
        ale.restoreState(saved_state)
        # the same steps as AtariPreprocessing: act for FRAME_SKIP frames, take the pixel-wise maximum of the last two
        # screens (Atari draws some sprites on alternate frames only), and resize to 84x84
        for frame in range(FRAME_SKIP):
            ale.act(env.unwrapped._action_set[action])      # action index -> the emulator's action id
            if frame >= FRAME_SKIP - 2:
                ale.getScreenGrayscale(last_two_screens[frame - (FRAME_SKIP - 2)])
        frames[action] = cv2.resize(np.maximum(last_two_screens[0], last_two_screens[1]), (SCREEN_SIZE, SCREEN_SIZE), interpolation=cv2.INTER_AREA)
    ale.restoreState(saved_state)       # the real game continues where it was
    return frames


# ============================================================================
# LEARNED PENALTY: the two penalty networks, the code transition table, and the filtered Q-values
# ============================================================================

class FramePenaltyNetwork(nn.Module):
    """Rates a transition from the change it made to the screen: (batch, 84, 84) frame differences in [-1, 1] -> (batch,) in (0, 1)."""

    def __init__(self):
        super().__init__()
        # the three convolutions of the Q-network on ONE channel (the difference of two frames), then one output: the
        # network never sees an action and never chooses one, it only rates the change a transition made
        self.network = nn.Sequential(
            nn.Conv2d(1, 32, 8, 4), nn.ReLU(),                # (1, 84, 84)  -> (32, 20, 20)
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),               # (32, 20, 20) -> (64, 9, 9)
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),  # (64, 9, 9)   -> (64, 7, 7) -> (3136,)
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )
        # Output layer: zero weights and the bias PENALTY_INITIAL_LOGIT, so every transition starts at sigmoid(-2) = 0.12
        # (below 0.5: every penalty starts at 0)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, PENALTY_INITIAL_LOGIT)

    def forward(self, frame_changes):
        return torch.sigmoid(self.network(frame_changes.unsqueeze(1)).squeeze(1))     # (batch, 84, 84) -> (batch, 1, 84, 84) -> (batch,)


class CodePenaltyNetwork(nn.Module):
    """Rates a transition from the change of the VQ-VAE code, one_hot(code) - one_hot(next code): (batch, K) -> (batch,) in (0, 1)."""

    def __init__(self, num_codes):
        super().__init__()
        # the MLP of the MiniGrid penalty network: the input is all zeros exactly when the code did not change
        self.network = nn.Sequential(
            nn.Linear(num_codes, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, PENALTY_INITIAL_LOGIT)

    def forward(self, code_changes):
        return torch.sigmoid(self.network(code_changes).squeeze(1))      # (batch, K) -> (batch,)


class CodeTransitionTable:
    """The agent's memory of what every action did in every code: (code, a) -> the code it led to the last time."""

    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.next_code_of = {}      # (code, action) -> next code

    def add(self, code, action, next_code):
        # the game is deterministic, but many observations share a code, so this is the LAST outcome, not the only one
        self.next_code_of[(int(code), int(action))] = int(next_code)

    def next_codes(self, codes):
        """s'_a of every action a of every code of the batch (batch,): the next codes (batch, num_actions) and
        whether they are known (batch, num_actions); an action never taken in a code has no entry."""
        next_codes = np.zeros((len(codes), self.num_actions), dtype=np.int64)
        known = np.zeros((len(codes), self.num_actions), dtype=bool)
        for row, code in enumerate(codes):
            for action in range(self.num_actions):
                next_code = self.next_code_of.get((int(code), action))
                if next_code is not None:
                    next_codes[row, action] = next_code
                    known[row, action] = True
        return next_codes, known

    def save(self, path):
        entries = np.array([(code, action, next_code) for (code, action), next_code in self.next_code_of.items()], dtype=np.int64)
        np.savez_compressed(path, entries=entries.reshape(-1, 3))

    @staticmethod
    def load(path, num_actions):
        table = CodeTransitionTable(num_actions)
        for code, action, next_code in np.load(path)["entries"]:
            table.add(code, action, next_code)
        return table


def frame_change_inputs(observations, next_frames):
    """Inputs of FramePenaltyNetwork for every action of every observation: (batch, 4, 84, 84) and (batch, num_actions, 84, 84)
    uint8 tensors -> (batch * num_actions, 84, 84) float in [-1, 1], the frame action a would produce minus the current frame."""
    current_frames = observations[:, 3:4].float()                                   # (batch, 1, 84, 84): the newest frame of s
    frame_changes = (next_frames.float() - current_frames) / 255.0                  # (batch, num_actions, 84, 84)
    return frame_changes.reshape(-1, SCREEN_SIZE, SCREEN_SIZE)


def code_change_inputs(codes, transition_table, device):
    """Inputs of CodePenaltyNetwork for every action of every code of the batch (batch,) numpy:
    (batch * num_actions, K) float, one_hot(code) - one_hot(s'_a); the codes s'_a (batch, num_actions) and whether
    they are known (batch, num_actions)."""
    next_codes, known = transition_table.next_codes(codes)                                          # (batch, num_actions) both
    codes_tensor = torch.as_tensor(codes, device=device).unsqueeze(1).expand(-1, transition_table.num_actions)   # (batch, num_actions): the code of s, repeated per action
    code_changes = F.one_hot(codes_tensor, NUM_EMBEDDINGS).float() - F.one_hot(torch.as_tensor(next_codes, device=device), NUM_EMBEDDINGS).float()
    return code_changes.reshape(-1, NUM_EMBEDDINGS), next_codes, known


def penalties_of_all_actions(penalty_net, penalty_inputs, known, device):
    """penalty(s, s'_a), 0 or 1, of every action a of every state of the batch, (batch, num_actions), and the network's
    outputs in (0, 1) they were rounded from.  Carries the gradient of the penalty network.
    penalty_inputs: (batch * num_actions, ...); known: (batch, num_actions) bool numpy, False where s'_a is unknown (penalty 0)."""
    ratings = penalty_net(penalty_inputs).reshape(known.shape)                      # (batch, num_actions)
    # The penalty is the output rounded: 1 above 0.5 (the action is held back), else 0, so that the small differences
    # the network makes between ordinary actions cannot flip the argmax.  Rounding has a zero gradient everywhere;
    # straight-through estimator: the VALUE of `penalties` is the rounded number (the bracket is exactly 0), its
    # GRADIENT is that of `ratings`, so the network stays trainable.
    penalties = torch.round(ratings) + (ratings - ratings.detach())
    # 0 for an unknown s'_a: the most hopeful guess, so that an action the agent has never tried is not held back
    return penalties * torch.tensor(known, device=device), ratings


def filtered_q_values(q_values, penalties):
    """Q(s, a) - penalty(s, s'_a) * spread(s): a held-back action falls to or below the lowest Q-value of the state.
    If every action is held back, all fall by the same amount and the argmax is unchanged."""
    spread = (q_values.max(dim=1).values - q_values.min(dim=1).values).detach().unsqueeze(1)     # (batch, 1), a plain number
    return q_values - penalties * spread


# ============================================================================
# REPLAY BUFFER
# ============================================================================

class ReplayBuffer:
    """Circular buffer of transitions (s, a, r, s', terminated) and, for the raw state space, the frames all actions
    would have produced in s; sampled uniformly at random."""

    def __init__(self, capacity, observation_shape, num_actions, store_next_frames, device):
        self.capacity = capacity
        self.device = device
        self.position = 0       # where the next transition is written
        self.size = 0           # number of transitions stored so far (at most capacity)
        self.observations = np.zeros((capacity, *observation_shape), dtype=np.uint8)       # frames stay uint8: 4x less memory than float32
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, *observation_shape), dtype=np.uint8)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        # the newest frame of s'_a for every action a (next_frames_of_all_actions); 18 * 84 * 84 bytes per transition
        self.next_frames = np.zeros((capacity, num_actions, SCREEN_SIZE, SCREEN_SIZE), dtype=np.uint8) if store_next_frames else None

    def add(self, observation, action, reward, next_observation, terminated, next_frames=None):
        self.observations[self.position] = np.asarray(observation)
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_observations[self.position] = np.asarray(next_observation)
        self.terminated[self.position] = terminated
        if self.next_frames is not None:
            self.next_frames[self.position] = next_frames
        self.position = (self.position + 1) % self.capacity      # wrap around: the oldest transition is overwritten
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """A random batch as tensors, each with batch_size as first dimension; next_frames is None without the raw state space."""
        buffer_indices = np.random.randint(self.size, size=batch_size)      # uniform in 0 .. size - 1, with replacement
        next_frames = torch.as_tensor(self.next_frames[buffer_indices], device=self.device) if self.next_frames is not None else None
        return (
            torch.as_tensor(self.observations[buffer_indices], device=self.device),
            torch.as_tensor(self.actions[buffer_indices], device=self.device),
            torch.as_tensor(self.rewards[buffer_indices], device=self.device),
            torch.as_tensor(self.next_observations[buffer_indices], device=self.device),
            torch.as_tensor(self.terminated[buffer_indices], device=self.device),
            next_frames,
        )


# ============================================================================
# TRAINING
# ============================================================================

def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = make_env(args.env_id, args.seed)
    num_actions = env.action_space.n
    if num_actions != 18:
        raise RuntimeError(f"Expected the full Atari action space (18 actions), got {num_actions}.")
    print(f"[{args.exp_name}] {args.env_id}: actions={env.unwrapped.get_action_meanings()}  device={device}")

    # ---- run folder and loggers ----
    run_dir = Path(args.results_dir) / f"{args.env_id.replace('/', '_')}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # the command-line settings and the fixed hyperparameters
    config = dict(
        vars(args),
        learning_rate=LEARNING_RATE, gamma=GAMMA, buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE, learning_starts=LEARNING_STARTS,
        train_frequency=TRAIN_FREQUENCY, target_network_frequency=TARGET_NETWORK_FREQUENCY,
        exploration_fraction=EXPLORATION_FRACTION, end_epsilon=END_EPSILON,
        penalty_initial_logit=PENALTY_INITIAL_LOGIT, penalty_lr=PENALTY_LR,
        vqvae_dataset_size=VQVAE_DATASET_SIZE, vqvae_epochs=VQVAE_EPOCHS, num_embeddings=NUM_EMBEDDINGS, embedding_dim=EMBEDDING_DIM,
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

    learned_penalty = args.agent == "ddqn_learned_penalty"
    raw_state_space = learned_penalty and args.state_space == "raw"
    vqvae_state_space = learned_penalty and args.state_space == "vqvae"

    # ---- VQ-VAE (vqvae state space): trained once on random-policy observations, then frozen ----
    if vqvae_state_space:
        vqvae = AtariVQVAE(EMBEDDING_DIM, NUM_EMBEDDINGS).to(device)
        dataset_observations = []
        observation, _ = env.reset(seed=args.seed)
        for _ in range(VQVAE_DATASET_SIZE):
            dataset_observations.append(np.asarray(observation))
            observation, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                observation, _ = env.reset()
        # (dataset_size, 4, 84, 84) uint8; scaled to [0, 1] batch by batch below
        data_loader = torch.utils.data.DataLoader(torch.as_tensor(np.asarray(dataset_observations)), batch_size=VQVAE_BATCH_SIZE, shuffle=True)
        vqvae_optimizer = torch.optim.Adam(vqvae.parameters(), lr=VQVAE_LEARNING_RATE)
        for epoch in range(VQVAE_EPOCHS):
            epoch_losses = []
            for batch_states in data_loader:
                batch_states = batch_states.to(device).float() / 255.0      # (batch, 4, 84, 84) in [0, 1]
                reconstruction, vq_loss, _ = vqvae(batch_states)
                vqvae_loss = F.mse_loss(reconstruction, batch_states) + vq_loss      # reconstruction error + codebook and commitment terms
                vqvae_optimizer.zero_grad()
                vqvae_loss.backward()
                vqvae_optimizer.step()
                epoch_losses.append(vqvae_loss.item())
            print(f"[{args.exp_name}] VQ-VAE epoch {epoch + 1}/{VQVAE_EPOCHS}: loss={np.mean(epoch_losses):.5f}")
        vqvae.eval()
        with torch.no_grad():
            codes_used = len(set(vqvae.codes(torch.as_tensor(np.asarray(dataset_observations), device=device).float() / 255.0).tolist()))
        print(f"[{args.exp_name}] VQ-VAE: {codes_used} of {NUM_EMBEDDINGS} codes are used on the random-policy observations")

        def code_of(observation):
            """The VQ-VAE code of one observation (4, 84, 84) uint8."""
            with torch.no_grad():
                return vqvae.codes(torch.as_tensor(np.asarray(observation), device=device).unsqueeze(0).float() / 255.0).item()

    # ---- networks ----
    q_net = QNetwork(num_actions).to(device)
    target_net = QNetwork(num_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    replay_buffer = ReplayBuffer(BUFFER_SIZE, env.observation_space.shape, num_actions, store_next_frames=raw_state_space, device=device)

    # ---- learned penalty: the penalty network, its target copy and the transition table ----
    if raw_state_space:
        penalty_net = FramePenaltyNetwork().to(device)
        penalty_target_net = FramePenaltyNetwork().to(device)
    if vqvae_state_space:
        penalty_net = CodePenaltyNetwork(NUM_EMBEDDINGS).to(device)
        penalty_target_net = CodePenaltyNetwork(NUM_EMBEDDINGS).to(device)
        transition_table = CodeTransitionTable(num_actions)
    if learned_penalty:
        # penalty_net is trained; penalty_target_net is the copy the agent acts with, refreshed together with target_net,
        # so that the behaviour of the agent (and so the data the Q-network learns from) changes only at the refreshes
        penalty_target_net.load_state_dict(penalty_net.state_dict())
        penalty_optimizer = torch.optim.Adam(penalty_net.parameters(), lr=PENALTY_LR)
        # The penalty network trains from the first rewarded episode (until then the critic has seen nothing to judge
        # a step by) to the end of the epsilon decay: it learns from the random actions of that phase, and stays as it
        # is afterwards.
        reward_seen_once = False
        last_penalty_loss = float("nan")            # loss of the last policy-gradient step, for metrics.csv
        recent_rating_taken = deque(maxlen=1000)    # the network's output (0 to 1) for the transitions the agent made
        recent_rating_noop_like = deque(maxlen=1000)    # its output for the actions whose outcome equals that of NOOP (true no-ops in that state)
        recent_rating_distinct = deque(maxlen=1000)     # its output for the actions whose outcome differs from NOOP's
        recent_noop_like_share = deque(maxlen=1000)     # share of the actions whose outcome equals NOOP's, per greedy choice
        recent_flag_share = deque(maxlen=1000)          # share of the actions held back (penalty 1), per greedy choice
        recent_argmax_changed = deque(maxlen=1000)      # 1 / 0 per greedy choice: the penalties changed the argmax of the Q-values

    # ---- counters ----
    observation, _ = env.reset(seed=args.seed)
    if vqvae_state_space:
        code = code_of(observation)
    episode_return = 0.0
    episode_length = 0
    last_td_loss = float("nan")
    last_mean_q = 0.0
    last_max_q = 0.0
    decay_steps = EXPLORATION_FRACTION * args.total_timesteps      # epsilon reaches END_EPSILON after this many steps

    progress_bar = tqdm(range(args.total_timesteps), desc=args.exp_name)
    for global_step in progress_bar:

        # ---- s'_a of every action: the frame each action would produce now (raw), or the table of codes (vqvae) ----
        if raw_state_space:
            next_frames = next_frames_of_all_actions(env, num_actions)     # (num_actions, 84, 84) uint8

        # ---- choose an action (epsilon-greedy) ----
        # epsilon falls on a straight line from 1.0 to END_EPSILON over decay_steps, then stays at END_EPSILON
        epsilon = max(END_EPSILON, 1.0 - (1.0 - END_EPSILON) * global_step / decay_steps)
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = q_net(torch.as_tensor(np.asarray(observation), device=device).unsqueeze(0))     # (1, num_actions)
                if learned_penalty:
                    # a = argmax_a [ Q(s, a) - penalty(s, s'_a) * spread ]: the Q-values are learned from the original
                    # reward, the penalty of every action comes from the change its outcome s'_a makes to the state
                    if raw_state_space:
                        penalty_inputs = frame_change_inputs(torch.as_tensor(np.asarray(observation), device=device).unsqueeze(0),
                                                             torch.as_tensor(next_frames, device=device).unsqueeze(0))
                        known = np.ones((1, num_actions), dtype=bool)       # the emulator copy gives s'_a of every action
                        noop_like = (next_frames == next_frames[0]).all(axis=(1, 2))        # (num_actions,): same frame as NOOP (action 0)
                    else:
                        penalty_inputs, next_codes, known = code_change_inputs(np.array([code]), transition_table, device)
                        noop_like = known[0] & known[0, 0] & (next_codes[0] == next_codes[0, 0])    # same next code as NOOP (action 0), where both are known
                    # the penalties are read from the target copy of the penalty network
                    penalties, ratings = penalties_of_all_actions(penalty_target_net, penalty_inputs, known, device)   # (1, num_actions) both
                    recent_argmax_changed.append(float(torch.argmax(filtered_q_values(q_values, penalties)).item() != torch.argmax(q_values).item()))
                    recent_flag_share.append(float(penalties.mean().item()))
                    recent_noop_like_share.append(float(noop_like.mean()))
                    rated = ratings[0].cpu().numpy()
                    if noop_like.any():
                        recent_rating_noop_like.append(float(rated[noop_like].mean()))
                    if (~noop_like & known[0]).any():
                        recent_rating_distinct.append(float(rated[~noop_like & known[0]].mean()))
                    q_values = filtered_q_values(q_values, penalties)
                action = int(torch.argmax(q_values, dim=1).item())

        # ---- act ----
        next_observation, env_reward, terminated, truncated, _ = env.step(action)

        # ---- remember what the action did, and rate it ----
        if raw_state_space:
            with torch.no_grad():
                penalty_inputs = frame_change_inputs(torch.as_tensor(np.asarray(observation), device=device).unsqueeze(0),
                                                     torch.as_tensor(next_frames[action], device=device).reshape(1, 1, SCREEN_SIZE, SCREEN_SIZE))
                recent_rating_taken.append(float(penalty_net(penalty_inputs).item()))
        if vqvae_state_space:
            next_code = code_of(next_observation)
            transition_table.add(code, action, next_code)
            with torch.no_grad():
                code_change = F.one_hot(torch.tensor([code, next_code], device=device), NUM_EMBEDDINGS).float()   # (2, K)
                recent_rating_taken.append(float(penalty_net((code_change[0] - code_change[1]).unsqueeze(0)).item()))
            code = next_code

        # ---- store the transition ----
        # `terminated` is stored, not `terminated or truncated`: a time-limit cut still bootstraps from s'.
        replay_buffer.add(observation, action, float(env_reward), next_observation, float(terminated), next_frames if raw_state_space else None)
        observation = next_observation
        episode_return += float(env_reward)     # the original reward: the only reward there is for these agents
        episode_length += 1

        # ---- end of episode ----
        if terminated or truncated:
            episode_writer.writerow({"global_step": global_step, "episodic_return": episode_return, "episodic_length": episode_length, "epsilon": epsilon})
            episode_file.flush()
            progress_bar.set_postfix({"return": f"{episode_return:.0f}", "length": episode_length, "eps": f"{epsilon:.2f}"})
            if learned_penalty and episode_return > 0:
                reward_seen_once = True
            observation, _ = env.reset()
            if vqvae_state_space:
                code = code_of(observation)
            episode_return = 0.0
            episode_length = 0

        # ---- one gradient step on a replay batch: the Q-network (TD) and, while it trains, the penalty network (policy gradient) ----
        if global_step >= LEARNING_STARTS and global_step % TRAIN_FREQUENCY == 0:
            (batch_observations, batch_actions, batch_rewards, batch_next_observations,
             batch_terminated, batch_next_frames) = replay_buffer.sample(BATCH_SIZE)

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
                if raw_state_space:
                    penalty_inputs = frame_change_inputs(batch_observations, batch_next_frames)             # (batch * num_actions, 84, 84)
                    known = np.ones((BATCH_SIZE, num_actions), dtype=bool)
                else:
                    with torch.no_grad():
                        batch_codes = vqvae.codes(batch_observations.float() / 255.0).cpu().numpy()        # (batch,)
                    penalty_inputs, _, known = code_change_inputs(batch_codes, transition_table, device)     # (batch * num_actions, K)
                penalties, _ = penalties_of_all_actions(penalty_net, penalty_inputs, known, device)         # (batch, num_actions), with gradient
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
                    # the network's output (0 to 1; the penalty is 1 above 0.5) for a transition that changes nothing
                    # (the input is all zeros: an unchanged screen, or an unchanged code)
                    no_change_input = torch.zeros(1, SCREEN_SIZE, SCREEN_SIZE, device=device) if raw_state_space else torch.zeros(1, NUM_EMBEDDINGS, device=device)
                    metric_row["penalty_no_change"] = float(penalty_net(no_change_input).item())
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
    if vqvae_state_space:
        torch.save(vqvae.state_dict(), run_dir / "vqvae.pt")
        transition_table.save(run_dir / "transition_table.npz")
        print(f"[{args.exp_name}] learned penalty: the agent made {len(transition_table.next_code_of)} different (code, action) pairs")
    episode_file.close()
    metric_file.close()
    env.close()
    print(f"Done. Results: {run_dir}")


if __name__ == "__main__":
    train(parse_args())
