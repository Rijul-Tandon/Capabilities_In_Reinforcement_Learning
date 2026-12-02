# Capabilities in Reinforcement Learning — MiniGrid DQN Experiments

## Overview

This project investigates how reinforcement learning agents can learn to avoid
wasteful actions by understanding their own **capabilities** in a given state.
We train Deep Q-Network (DQN) agents on MiniGrid grid-world environments and
compare these agent types:

| Agent | Script | Description |
|---|---|---|
| **Random Agent** | `random_agent.py` | Takes uniformly random actions. Establishes the performance floor. |
| **Vanilla DQN** | `dqn_vanilla.py` | Standard DQN using the original TD target (`max_a Q_target`). Prone to Q-value overestimation. |
| **DDQN Baseline** | `ddqn_baseline.py` | Double DQN — decouples action selection from evaluation to reduce overestimation. No reward shaping. |
| **DDQN Reward-Shaped** | `ddqn_reward_shaping.py` | Same Double DQN with a fixed penalty (`-1.0`) when an action causes no observable state change (e.g., walking into a wall). |
| **DDQN Learned Penalty** | `ddqn_learned_penalty.py` | Same Double DQN, but a small neural network trained on the true reward decides for every `(state, action)` pair whether it is penalised (`-1`) or not (`0`). |
| **DDQN Learned Penalty, transition input** | `ddqn_learned_penalty_transition.py` | The same agent, but the penalty network reads the whole transition: the state `s`, the next state `s'` and their difference `s - s'`. |

The penalties are a lightweight proxy for capability-aware learning: if an action
is useless in a state, the agent should learn to avoid it there.

**[TECHNICAL.md](TECHNICAL.md) explains everything in detail**: the reinforcement-learning
background, the environments, how states and actions become vectors, the Double DQN
training loop, the learned penalty, masking, and the GitHub workflows.

---

## Environments

We run experiments on two [MiniGrid](https://minigrid.farama.org/) environments,
each at three grid sizes (6×6, 8×8, 10×10):

| | `MiniGrid-Empty-Random-<size>-v0` | `MiniGrid-DoorKey-<size>-v0` |
|---|---|---|
| Layout | Empty room with walls on the border | A wall divides the room, with a locked door |
| Task | Reach the goal in the bottom-right corner | Pick up the key, open the door, reach the goal |
| Actions used | `left`, `right`, `forward` (3 actions) | `left`, `right`, `forward`, `pickup`, `toggle` (5 actions) |
| Default step limit | 4 × size² (144 / 256 / 400) | 10 × size² (360 / 640 / 1000) |
| Difficulty | Easy — basic navigation | Hard — a sequence of sub-tasks |

The workflows train with `--fixed-layout`: the map and the agent's start cell are the
same in every episode of a run, and differ between seeds.

---

## State Space (Observation) & Normalization

MiniGrid observations go through a pipeline of wrappers before reaching the neural network:

```
Raw MiniGrid Output          FullyObsWrapper              ImgObsWrapper          FlatImageAndDirectionWrapper
─────────────────────   →   ──────────────────   →   ─────────────────────   →   ────────────────────────────
Dictionary:                 Dictionary:              3D numpy array:             1D numpy array:
  "image": 7×7×3 array       "image": W×H×3 array     (W×H×3 categorical)         [img / max_vals, one-hot dir]
  "direction": int            "direction": int                                     (W·H·3 + 4 elements in [0, 1])
  "mission": string           "mission": string
```

**Key details:**
- **FullyObsWrapper** replaces the agent's limited 7×7 forward-facing view with the **entire map**. This converts the POMDP into a standard MDP.
- **Component-wise scaling:** each of the three channels of a cell is divided by its largest value:
  - **Object type** (`[:, :, 0]`): divided by `10.0`
  - **Colour** (`[:, :, 1]`): divided by `5.0`
  - **State** (`[:, :, 2]`): divided by `3.0`
- **Agent direction:** appended as a one-hot vector of length 4.
- **Observation length:** 112 on 6×6, 196 on 8×8, 304 on 10×10.

See [TECHNICAL.md, section 5](TECHNICAL.md#5-states-and-their-vector-representations) for the
meaning of every entry and a worked example.

---

## Action Space

Actions are restricted per environment using `MiniGridActionSubsetWrapper` to prevent the agent from wasting exploration on irrelevant actions:

| Action | Name      | What it does                                                     |
| ------ | --------- | ---------------------------------------------------------------- |
| 0      | `left`    | Rotate the agent **90° left** (does **not** move)                |
| 1      | `right`   | Rotate the agent **90° right** (does **not** move)               |
| 2      | `forward` | Move one cell **in the direction the agent is currently facing** |
| 3      | `pickup`  | Pick up an object in front of the agent                          |
| 4      | `drop`    | Drop the carried object                                          |
| 5      | `toggle`  | Open/close door or activate object in front                      |
| 6      | `done`    | Unused                                                           |

- **Empty:** Only actions 0, 1, 2 (navigation only)
- **DoorKey:** Actions 0, 1, 2, 3, 5 (navigation + interaction)

---

## Markovian Reward Structure

We enforce a strictly Markovian reward structure across all environments:

| Event | Reward | Description |
|---|---|---|
| Reaching the Goal | `+1.0` | Fixed goal reward |
| Every Other Step | `-0.01` | Fixed step reward dependent ONLY on transition $(s, a, s')$ |

This replaces step-count-dependent rewards, ensuring that the reward depends strictly on the current transition $(s, a, s')$.
This is the **original reward**. The shaped agents add their penalty to it only for learning; all agents are compared on the original reward.

---

## DQN Architecture

```
Input (112 / 196 / 304) → Linear(256) → ReLU → Linear(256) → ReLU → Linear(num_actions)
```

Every hyperparameter is decided in the configuration section at the top of `src/dqn_common.py`; this table only
repeats those values.

| Hyperparameter | Value |
|---|---|
| Hidden layers | 2 × 256 neurons |
| Learning rate | 1.71e-3 (Adam optimizer) |
| Replay buffer size | 30,000 transitions |
| Batch size | 128 |
| Discount factor (γ) | 0.95 |
| Target network update | Every 264 steps |
| Learning starts | After 2,000 random steps |
| Train frequency | Every 10 environment steps |
| Start epsilon | 1.0 (100% random) |
| Penalty (reward shaping; learned penalty when its flag is 1) | -1.0 |
| Learned-penalty network | MLP on the Q-network's observation, 2 hidden layers × 32 units, one output per action, Xavier-uniform start |

Three settings depend on the grid size:

| Grid size | Total timesteps | Exploration fraction | End epsilon |
|---|---|---|---|
| 6×6 | 200,000 | 0.5 | 0.01 |
| 8×8 | 500,000 | 0.5 | 0.01 |
| 10×10 | 1,000,000 | 0.8 | 0.1 |

---

## Learned Penalty

The reward-shaped agent uses one fixed rule: `-1` when nothing changed. The learned-penalty
agent replaces the rule by a small network:

```
observation of s (the vector the Q-network reads) → Linear(32) → ReLU → Linear(32) → ReLU → Linear(number of actions)
flag(s, a)    = round(sigmoid(output a))           (0 or 1; 1 when the sigmoid is above 0.5)
penalty(s, a) = -1 × flag(s, a)                    (0 or -1)
```

- The state enters exactly as it enters the Q-network; the action is not an input, each action has its own output.
- The agent learns from `reward + penalty` and acts greedily (argmax) on the Q-values learned from it.
- The network is trained to maximise the **original** return, by a meta-gradient through one learning step of the agent.
  Rounding has no gradient, so the gradient of the sigmoid is used in its place (straight-through estimator).
- `ddqn_learned_penalty_transition.py` is a second version for comparison. Its network reads `[s, s', s - s']`
  (three observation vectors) instead of `s` alone; the outputs and the training are the same.

Details: [TECHNICAL.md, section 8](TECHNICAL.md#8-the-learned-penalty).

---

## Project Structure

```
Capabilities_In_Reinforcement_Learning/
├── src/
│   ├── dqn_common.py             # Shared DQN/DDQN trainer (configuration, wrappers, network, buffer, training loop)
│   ├── dqn_vanilla.py            # Entry point: trains standard DQN (no double, no shaping)
│   ├── ddqn_baseline.py          # Entry point: trains Double DQN baseline (no shaping)
│   ├── ddqn_reward_shaping.py    # Entry point: trains Double DQN with stuck penalty
│   ├── ddqn_learned_penalty.py   # Entry point: trains Double DQN with a learned penalty (learned_penalty.py)
│   ├── ddqn_learned_penalty_transition.py   # Entry point: the same, the penalty network reads s, s' and s - s'
│   ├── learned_penalty.py        # Discrete state space, penalty network and its meta-gradient trainer
│   ├── random_agent.py           # Entry point: runs a random action baseline
│   ├── dqn_vqvae_masked.py       # Double DQN with a VQ-VAE self-loop penalty (classic-control tasks)
│   ├── dqn_atari_vqvae_masked.py # Atari Double DQN (18 actions) with a VQ-VAE penalty for redundant actions
│   ├── dqn_atari_baseline.py     # Standard Atari Double DQN baseline (minimal action space)
│   ├── plot_comparison.py        # Training curves: original return, shaped return, goal rate, TD loss
│   ├── plot_state_action_freq.py # Evaluation heatmaps: visited cells and preferred actions
│   ├── plot_training_action_freq.py  # JSON report of the irrelevant actions taken during training
│   ├── plot_q_values.py          # Draws the Q-values of two agents as heatmaps & a bar chart
│   ├── plot_learned_penalty.py   # Learned-penalty curves and the trained penalty flag of each action on the grid
│   ├── plot_penalty_explorer.py  # Interactive HTML page: walk the agent, read the learned penalty of each action
│   ├── penalty_explorer_template.html  # Template of that page
│   ├── statistical_analysis.py   # Paired Wilcoxon test: reward shaping vs baseline across seeds
│   └── architecture_diagram.py   # Draws the architecture figure of the VQ-VAE agent
├── .github/workflows/
│   ├── run_experiments.yml       # Baseline vs reward shaping on both envs
│   ├── run_learned_penalty_experiments.yml   # Baseline vs manual penalty vs the two learned penalties
│   └── run_q_value_visualization.yml         # Visualizing Q values: baseline vs reward shaping
├── hpc/ozstar/                   # SLURM scripts for the Atari runs
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── TECHNICAL.md                  # Detailed technical reference
├── results/                      # Training output (CSV logs, model weights, configs); not committed
└── plots/                        # Plots committed by the workflows, one timestamped folder per run
    └── plots_learned_penalty_<env>_<grid>_<timestamp>/
        ├── reward_comparison/    # Training curves (per seed & mean over seeds) + evaluation heatmaps
        ├── visualizing_q_values_manual_penalty/    # Q-value heatmaps: baseline vs reward shaping
        ├── visualizing_q_values_learned_penalty/   # Q-value heatmaps: baseline vs learned penalty
        ├── action_freq/          # Irrelevant-action report
        ├── learned_penalty/      # Penalty curves, penalty maps (one panel per facing direction), interactive pages
        └── learned_penalty_transition/   # The same plots for the agent whose penalty network reads s, s', s - s'
```

---

## Setup

```powershell
python -m venv venv_capabilities
.\venv_capabilities\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv_capabilities\Scripts\Activate.ps1
```

---

## Running Experiments

### On GitHub (recommended)

Start one of the workflows from the **Actions** tab and choose the grid size and the number
of seeds. The workflow trains all agents in parallel, draws the plots and commits them to
`plots/`. Pull the repository to get them.

| Workflow | Trains | Use it for |
|---|---|---|
| Run Experiments | baseline, reward shaping | the main comparison and the significance test |
| Run Learned-Penalty Experiments | baseline, reward shaping, learned penalty | the learned penalty and its maps; the interactive pages only when the `interactive_page` box is ticked |
| Visualizing Q Values | baseline, reward shaping | Q-value heatmaps |

### Locally

Training length and exploration are set by the grid size in the environment name.

```powershell
# Train the agents on one environment
python src/ddqn_baseline.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout
python src/ddqn_reward_shaping.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout
python src/ddqn_learned_penalty.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout

# Training curves
python src/plot_comparison.py --env-id MiniGrid-DoorKey-6x6-v0

# Learned penalty: curves, maps and the interactive page
python src/plot_learned_penalty.py --env-id MiniGrid-DoorKey-6x6-v0
python src/plot_penalty_explorer.py --env-id MiniGrid-DoorKey-6x6-v0
```

---

## Outputs

### Results Directory
Each training run creates a timestamped folder under `results/`:
```
results/MiniGrid-DoorKey-6x6-v0__ddqn_learned_penalty__1__1718300000/
├── config.json           # All hyperparameters used
├── episodes.csv          # Per-episode: original return, shaped return, length, goal reached, epsilon
├── metrics.csv           # Per-interval: TD loss, Q-values, stuck rate, mean penalty
├── q_net.pt              # Saved Q-network weights
├── state_action_counts*.npy   # How often each action was taken in each cell, direction and task stage
├── penalty_net.pt        # Learned penalty only: the trained penalty network
└── penalty_history.npz   # Learned penalty only: sigmoid output and flag of every (state, action) tried, every 1,000 steps
```

### Learned-Penalty Plots
- `<env>_penalty_transitions_seed<k>[_stage].png` — the trained penalty of every action on the grid, one panel per facing direction, one figure per task stage (DoorKey: `initial`, `key_picked`, `door_opened`).
- `<env>_penalty_explorer_seed<k>.html` — interactive page. Open it in a browser: walk the agent from its start state, read the sigmoid output, the flag and the penalty (0 or -1) of each action in its current state, and move through training with the episode slider.

---

## Key Design Decisions

1. **Exploration grows with the grid size:** On 6×6 and 8×8 grids epsilon decays to 0.01 over the first half of training. On 10×10 grids it decays more slowly, over 80% of training, and stays at 0.1.

2. **FullyObsWrapper:** MiniGrid's default 7×7 partial view makes it a POMDP. Since our DQN has no memory (no LSTM/attention), it cannot solve POMDPs. Full observability converts it to a standard MDP.

3. **Direction appended to observation:** The flattened grid image is followed by the agent's facing direction as a one-hot vector, because knowing which way you face is crucial for deciding whether to turn or move forward.

4. **Environment reward for logging, shaped reward for learning:** A penalty is only added to the reward the agent learns from. The comparison plots use the original environment reward, ensuring fair comparison; the shaped return is logged separately.

5. **Task-specific action subsets:** Removing irrelevant actions (like `drop` in Empty) shrinks the action space and accelerates learning.

6. **DQN vs DDQN:** The entry-point script chooses the TD target: `dqn_vanilla.py` uses standard DQN (`max_a Q_target`), the `ddqn_*.py` scripts use Double DQN (online selects, target evaluates). This allows direct comparison of Q-value overestimation.

7. **Fixed replay buffer:** The buffer holds 30,000 transitions for every grid size.

8. **One place for hyperparameters:** every constant is set once, in the configuration section of `src/dqn_common.py`, and not through command-line arguments or workflow inputs.

---

## Visualizing Q Values

The `run_q_value_visualization.yml` workflow trains the **Double DQN baseline** (`ddqn_baseline.py`) and the **reward-shaped Double DQN** (`ddqn_reward_shaping.py`) on both environments with a fixed layout. After training, `plot_q_values.py` draws, for the two agents:

1. **Q-Value Heatmaps**: `max_a Q(s, a)` of each agent for every free cell and facing direction, one figure per task stage.

2. **Bar Chart**: the mean maximum Q-value of the two agents.

Pass `--compare dqn_vanilla ddqn_baseline` to compare standard DQN with Double DQN instead.

### Why Standard DQN Overestimates

Standard DQN uses `max_a Q_target(s', a)` as the TD target. The `max` operator applied to noisy Q-value estimates is a **positively biased estimator** — it systematically picks the noisiest (highest) estimate, inflating Q-values over training.

Double DQN fixes this by decoupling selection from evaluation:
- The **online network** selects the best action: `a* = argmax_a Q_online(s', a)`
- The **target network** evaluates it: `Q_target(s', a*)`

Since these are different networks, the noise doesn't compound, reducing overestimation.
