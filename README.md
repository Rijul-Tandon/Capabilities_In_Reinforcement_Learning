# Capabilities in Reinforcement Learning — MiniGrid DQN Experiments

## Overview

This project investigates how reinforcement learning agents can learn to avoid
wasteful actions by understanding their own **capabilities** in a given state.
We train Deep Q-Network (DQN) agents on MiniGrid grid-world environments and compare
these agent types:

| Agent | Script | Description |
|---|---|---|
| **Random Agent** | `random_agent.py` | Takes uniformly random actions. Establishes the performance floor. |
| **Vanilla DQN** | `dqn_vanilla.py` | Standard DQN using the original TD target (`max_a Q_target`). Prone to Q-value overestimation. |
| **DDQN Baseline** | `ddqn_baseline.py` | Double DQN — decouples action selection from evaluation to reduce overestimation. No reward shaping. |
| **DDQN Reward-Shaped** | `ddqn_reward_shaping.py` | Same Double DQN with a fixed penalty (`-1.0`) when an action causes no observable state change (e.g., walking into a wall). |
| **DDQN Learned Penalty** | `ddqn_learned_penalty.py` | Double DQN trained on the original reward, as the baseline. A second network reads the change `s - s'` that an action made the last time it was taken and gives its penalty, `1` (held back) or `0`; the agent takes `argmax over a of [Q(s, a) - penalty(s, s'_a)]`. The penalty network is trained by a policy gradient on the original reward, with the Q-network as critic, in turns with the Q-network. |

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

Every hyperparameter of the DQN agents is decided in the configuration section at the top of `src/dqn_common.py`;
this table only repeats those values.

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
| Penalty (reward shaping) | -1.0 |
| Learned-penalty network | MLP that reads `s - s'`, 2 hidden layers × 256 units (the Q-network's size), one sigmoid output in (0, 1) rounded to the penalty 0 or 1; Adam learning rate 1e-3; trained after the first goal and while epsilon decays, in turns of 10 episodes with the Q-network |

Three settings depend on the grid size:

| Grid size | Total timesteps | Exploration fraction | End epsilon |
|---|---|---|---|
| 6×6 | 200,000 | 0.5 | 0.01 |
| 8×8 | 500,000 | 0.5 | 0.01 |
| 10×10 | 1,000,000 | 0.8 | 0.1 |

---

## Learned Penalty

The reward-shaped agent uses one fixed rule: `-1` in the reward when nothing changed. The learned-penalty agent
(`ddqn_learned_penalty.py`) keeps the Q-network of the baseline, trained on the **original** reward only, and
puts a second network on top of it:

```
observation of s - observation of s' → Linear(256) → ReLU → Linear(256) → ReLU → Linear(1) → sigmoid = output in (0, 1)
penalty(s, s') = 1 if the output is above 0.5, else 0
action         = argmax over a of [ Q(s, a) - penalty(s, s'_a) ]
```

- `s'_a` is the state that action `a` led to the last time the agent took it in `s`. The agent remembers every
  transition it makes in a transition table; an action never tried in a state has no entry and gets penalty 0.
- The input `s - s'` is all zeros exactly when the action changed nothing, which is what the manual rule tests for.
- A penalty of 1 outweighs any difference between Q-values (they lie in `[-0.2, 1]`), so a penalised action is held
  back; a penalty of 0 leaves the choice to the Q-values. Rounding makes the small differences the network makes
  between ordinary moves harmless: Q-value gaps between actions are only 0.01 to 0.05, and an unrounded penalty
  would flip the choice with every such difference. Every output starts at `sigmoid(-2) = 0.12`, so every penalty
  starts at 0 and the untrained network changes nothing. The gradient passes through the rounding unchanged
  (straight-through estimator).
- The Q-network never sees the penalty: a penalty that keeps changing while it is learned would stop the Q-network
  from settling on the expected original return.
- The penalty network is trained by a **policy gradient** on the original reward, with the Q-network as critic. Its
  policy is the softmax of the same numbers the agent takes the argmax of, `Q(s, ·) - penalty(s, s'_·)`, with the
  Q-values held fixed (stop-gradient): the only way to make a good action more likely is to lower its penalty or to
  raise the others. The weight of a step is its one-step TD error of the original reward,
  `r + γ V(s') - V(s)` with `V = max_a Q`: about 0 for a step that did what the Q-network expected, negative for a
  step that did worse, and always negative for a step that changed nothing (`s' = s`).
- The two networks are trained in **turns**: the Q-network alone until the agent has reached the goal once, then
  turns of 10 episodes each (penalty network first). In a penalty turn the Q-network is frozen and the penalty
  network takes one step at the end of every episode; in a Q-network turn the penalty network is frozen. The turns
  last while epsilon decays: the penalty network learns from the random actions of that phase, and once
  exploration is over it is frozen and the Q-network trains at every step again.

Details: [TECHNICAL.md, section 8](TECHNICAL.md#8-the-learned-penalty).

---

## Project Structure

```
Capabilities_In_Reinforcement_Learning/
├── src/
│   ├── dqn_common.py             # Shared DQN/DDQN trainer (configuration, wrappers, network, buffer, training loop, penalty network and transition table)
│   ├── dqn_vanilla.py            # Entry point: trains standard DQN (no double, no shaping)
│   ├── ddqn_baseline.py          # Entry point: trains Double DQN baseline (no shaping)
│   ├── ddqn_reward_shaping.py    # Entry point: trains Double DQN with stuck penalty
│   ├── ddqn_learned_penalty.py   # Entry point: Double DQN with a learned penalty (a second network, trained by a policy gradient) as a filter on the Q-values
│   ├── random_agent.py           # Entry point: runs a random action baseline
│   ├── dqn_vqvae_masked.py       # Double DQN with a VQ-VAE self-loop penalty (classic-control tasks)
│   ├── dqn_atari_vqvae_masked.py # Atari Double DQN (18 actions) with a VQ-VAE penalty for redundant actions
│   ├── dqn_atari_baseline.py     # Standard Atari Double DQN baseline (minimal action space)
│   ├── plot_comparison.py        # Training curves: original return, shaped return, goal rate, TD loss
│   ├── plot_state_action_freq.py # Evaluation heatmaps: visited cells and preferred actions
│   ├── plot_training_action_freq.py  # JSON report of the irrelevant actions taken during training
│   ├── plot_q_values.py          # Draws the Q-values of two agents as heatmaps & a bar chart (learned penalty: the action it takes is written in the cell)
│   ├── plot_learned_penalty.py   # The learned penalty over training (stuck vs moving transitions, how often it changed the action, its loss), penalty maps on the grid; stuck rate and episode length of every agent
│   ├── statistical_analysis.py   # Paired Wilcoxon test: reward shaping vs baseline across seeds
│   └── architecture_diagram.py   # Draws the architecture figure of the VQ-VAE agent
├── .github/workflows/
│   ├── run_experiments.yml       # Baseline vs reward shaping on both envs
│   ├── run_learned_penalty_experiments.yml   # Baseline vs manual penalty vs learned penalty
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
        ├── visualizing_q_values_learned_penalty/   # Q-value heatmaps: baseline vs learned penalty (the action the learned-penalty agent takes is written in the cell)
        ├── action_freq/          # Irrelevant-action report
        └── learned_penalty/      # The learned penalty over training and on the grid (penalty maps); stuck rate and episode length of every agent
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
of seeds. The workflow trains its agents in parallel, draws the plots and commits them to
`plots/`. Pull the repository to get them.

| Workflow | Trains | Use it for |
|---|---|---|
| Run Experiments | Double DQN baseline, reward shaping | the main comparison and the significance test |
| Run Learned-Penalty Experiments | Double DQN baseline, reward shaping, learned penalty | the learned penalty: its curves, the Q-values with the actions it takes, evaluation heat maps |
| Visualizing Q Values | Double DQN baseline, reward shaping | Q-value heatmaps |

### Locally

Training length and, for the DQN agents, exploration are set by the grid size in the environment name.

```powershell
# Train the agents on one environment
python src/ddqn_baseline.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout
python src/ddqn_reward_shaping.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout
python src/ddqn_learned_penalty.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout

# Training curves
python src/plot_comparison.py --env-id MiniGrid-DoorKey-6x6-v0

# Learned penalty: its curves over training, and the Q-values with the actions the agent takes
python src/plot_learned_penalty.py --env-id MiniGrid-DoorKey-6x6-v0
python src/plot_q_values.py --env-id MiniGrid-DoorKey-6x6-v0 --compare ddqn_baseline ddqn_learned_penalty --label-a "Baseline DDQN" --label-b "LP-DDQN (learned penalty)"
```

---

## Outputs

### Results Directory
Each training run creates a timestamped folder under `results/`:
```
results/MiniGrid-DoorKey-6x6-v0__ddqn_learned_penalty__1__1718300000/
├── config.json           # All hyperparameters used
├── episodes.csv          # Per-episode: original return, shaped return, length, goal reached, epsilon
├── metrics.csv           # Per-interval: TD loss, Q-values, stuck rate, mean penalty; learned penalty: the network's output for stuck and for moving transitions, how often the penalty changed the action, its loss
├── q_net.pt              # Saved Q-network weights
├── state_action_counts*.npy   # How often each action was taken in each cell, direction and task stage
├── penalty_net.pt        # Learned penalty only: the trained penalty network
└── transition_table.npz  # Learned penalty only: what every action did in every state the agent visited
```

### Learned-Penalty Plots
Paths are relative to the run folder `plots/plots_learned_penalty_<env>_<grid>_<timestamp>/`.
- `learned_penalty/learned_penalty_values.png` — the network's output for a transition that changes nothing (`s - s' = 0`, one number for all of them) and its mean output for the moving transitions, over training; the penalty is 1 above the dotted 0.5 line. The two curves should separate if the network learns the stuck rule.
- `learned_penalty/learned_penalty_changed_action_share.png` — the share of the greedy choices in which `argmax [Q - penalty]` differed from `argmax Q`.
- `learned_penalty/learned_penalty_loss.png` — the policy-gradient loss of the penalty network.
- `learned_penalty/stuck_rate_by_agent.png`, `episode_length_by_agent.png` — the share of steps that changed nothing and the episode length of the three agents over training.
- `learned_penalty/<env>_penalty_map_seed<k>[_stage].png` — the trained network on every action the agent tried in every state, drawn on the grid: one mark per action (arrow = forward, bar = forward blocked, triangle = turn, diamond = pickup, square = toggle), coloured by the network's output and outlined in black where the penalty is 1; one panel per facing direction, one figure per task stage (DoorKey: `initial`, `key_picked`, `door_opened`). This shows which actions are held back where.
- `visualizing_q_values_learned_penalty/q_values/...` — `max_a Q(s, a)` of the baseline and the learned-penalty agent for every free cell and facing direction; for the learned-penalty agent the action written in a cell is `argmax [Q - penalty]`, the one it takes.
- `reward_comparison/<env>_test_seed<k>_q_values.png` — visited cells and actions of evaluation episodes; the learned-penalty agent acts by `argmax [Q - penalty]`, as in training.

---

## Key Design Decisions

1. **Exploration grows with the grid size:** On 6×6 and 8×8 grids epsilon decays to 0.01 over the first half of training. On 10×10 grids it decays more slowly, over 80% of training, and stays at 0.1.

2. **FullyObsWrapper:** MiniGrid's default 7×7 partial view makes it a POMDP. Since our networks have no memory (no LSTM/attention), they cannot solve POMDPs. Full observability converts it to a standard MDP.

3. **Direction appended to observation:** The flattened grid image is followed by the agent's facing direction as a one-hot vector, because knowing which way you face is crucial for deciding whether to turn or move forward.

4. **Environment reward for logging, shaped reward for learning:** A penalty is only added to the reward the agent learns from. The comparison plots use the original environment reward, ensuring fair comparison; the shaped return is logged separately. The learned penalty never enters a reward at all: it is subtracted from the Q-values when the agent chooses.

5. **Task-specific action subsets:** Removing irrelevant actions (like `drop` in Empty) shrinks the action space and accelerates learning.

6. **DQN vs DDQN:** A DQN entry-point script chooses the TD target: `dqn_vanilla.py` uses standard DQN (`max_a Q_target`), the `ddqn_*.py` scripts use Double DQN (online selects, target evaluates). This allows direct comparison of Q-value overestimation.

7. **Fixed replay buffer:** The buffer holds 30,000 transitions for every grid size.

8. **One place for hyperparameters:** every constant is set once, in the configuration section of the trainer (`src/dqn_common.py`), and not through command-line arguments or workflow inputs.

9. **Learned penalty in turns:** The learned-penalty agent trains its Q-network alone until the first goal, then the Q-network and the penalty network in turns of 10 episodes while epsilon decays, so that a change of the agent's choice can be credited to one of them; after the decay the penalty network is frozen. Its policy-gradient step holds the Q-values fixed (stop-gradient) and weights every step by the Q-network's one-step TD error of the original reward.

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
