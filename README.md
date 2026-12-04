# Capabilities in Reinforcement Learning — MiniGrid DQN and Policy-Gradient Experiments

## Overview

This project investigates how reinforcement learning agents can learn to avoid
wasteful actions by understanding their own **capabilities** in a given state.
We train Deep Q-Network (DQN) agents and policy-gradient (REINFORCE) agents on
MiniGrid grid-world environments and compare these agent types:

| Agent | Script | Description |
|---|---|---|
| **Random Agent** | `random_agent.py` | Takes uniformly random actions. Establishes the performance floor. |
| **Vanilla DQN** | `dqn_vanilla.py` | Standard DQN using the original TD target (`max_a Q_target`). Prone to Q-value overestimation. |
| **DDQN Baseline** | `ddqn_baseline.py` | Double DQN — decouples action selection from evaluation to reduce overestimation. No reward shaping. |
| **DDQN Reward-Shaped** | `ddqn_reward_shaping.py` | Same Double DQN with a fixed penalty (`-1.0`) when an action causes no observable state change (e.g., walking into a wall). |
| **DDQN Learned Penalty** | `ddqn_learned_penalty.py` | Double DQN trained on the original reward, as the baseline. A second network reads the change `s - s'` that an action made the last time it was taken and gives its penalty, `1` (held back) or `0`; the agent takes `argmax over a of [Q(s, a) - penalty(s, s'_a)]`. The penalty network is trained by a policy gradient on the original reward, with the Q-network as critic, in turns with the Q-network. |
| **Policy Gradient Baseline** | `pg_baseline.py` | REINFORCE (policy gradient) instead of DQN: the network outputs one logit per action and every action is sampled from their softmax. The weight of an action is the sum of the rewards that followed it (reward-to-go). No penalty: the policy maximises the original reward. |
| **Policy Gradient Reward-Shaped** | `pg_reward_shaping.py` | Same REINFORCE agent with the manual penalty: `-1.0` is added to the reward whenever an action causes no observable state change (`s - s' = 0`). |

The penalties are a lightweight proxy for capability-aware learning: if an action
is useless in a state, the agent should learn to avoid it there. The two
policy-gradient agents are trained and plotted by their own workflow, so their
plots show these two agents only.

**[TECHNICAL.md](TECHNICAL.md) explains everything in detail**: the reinforcement-learning
background, the environments, how states and actions become vectors, the Double DQN
training loop, the learned penalty, masking, the policy-gradient agents, and the
GitHub workflows.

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

The policy network of the policy-gradient agents has the same layers; its outputs are action logits instead of
Q-values.

Every hyperparameter of the DQN agents is decided in the configuration section at the top of `src/dqn_common.py`;
this table only repeats those values. The policy-gradient agents have their own table in
[Policy Gradient (REINFORCE)](#policy-gradient-reinforce).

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

The policy-gradient agents train for the same number of timesteps. They have no epsilon, so the two epsilon
columns do not apply to them.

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

## Policy Gradient (REINFORCE)

The policy-gradient agents do not learn Q-values. Their network has the layers of the Q-network, its outputs are
action logits, and the agent is trained on whole episodes (`T` steps, `t = 0 ... T-1`):

```
observation of s → Linear(256) → ReLU → Linear(256) → ReLU → Linear(number of actions) = one logit per action
policy(a | s)   = softmax(logits)[a]                   (every action is sampled from it; there is no epsilon)
penalty_t       = 0                                    (pg_baseline.py)
penalty_t       = -1 if s_(t+1) = s_t, else 0          (pg_reward_shaping.py)
weight(t)       = (r_t + penalty_t) + ... + (r_(T-1) + penalty_(T-1))     (the shaped rewards from step t to the end of the episode, not discounted)
loss            = -(1 / N) × sum over N = 8 episodes and their steps t of  weight(t) × log policy(a_t | s_t)
```

- `pg_baseline.py`: the weight of an action is the sum of the original rewards that followed it in its episode
  (reward-to-go). This estimates the gradient of `J = E[sum of rewards]`.
- `pg_reward_shaping.py`: the manual penalty `-1` is added to the reward of every step that left the observation
  unchanged, so the policy maximises the shaped reward.
- One Adam step is taken after every 8 finished episodes, on all their steps. There is no baseline, no discount,
  no entropy bonus, no replay buffer and no target network.
- A penalty changes only the weight used for learning: `episodic_return` is the original return for both
  agents, and `shaped_episodic_return` is the original return plus the penalties of the episode.

The hyperparameters that only these agents have are decided in the configuration section at the top of
`src/pg_common.py`; the network size, the training length and the penalty settings are those of the DQN agents
(`src/dqn_common.py`).

| Hyperparameter | Value |
|---|---|
| Hidden layers | 2 × 256 neurons |
| Learning rate | 1e-3 (Adam optimizer) |
| Episodes per policy update (N) | 8 |
| Penalty (`PENALTY`) | -1.0, as for the DQN agents |
| Gradient clipping | norm 10, as for the DQN agents |
| Discount factor (γ) | None: the rewards are summed without a discount |
| Total timesteps | 200,000 / 500,000 / 1,000,000 on 6×6 / 8×8 / 10×10, as for the DQN agents |

Details: [TECHNICAL.md, section 10](TECHNICAL.md#10-policy-gradient-agents).

---

## Project Structure

```
Capabilities_In_Reinforcement_Learning/
├── src/
│   ├── dqn_common.py             # Shared DQN/DDQN trainer (configuration, wrappers, network, buffer, training loop, penalty network and transition table)
│   ├── dqn_vanilla.py            # Entry point: trains standard DQN (no double, no shaping)
│   ├── ddqn_baseline.py          # Entry point: trains Double DQN baseline (no shaping)
│   ├── ddqn_reward_shaping.py    # Entry point: trains Double DQN with stuck penalty
│   ├── ddqn_learned_penalty.py   # Entry point: Double DQN with a learned penalty (a second network, trained by REINFORCE) as a filter on the Q-values
│   ├── random_agent.py           # Entry point: runs a random action baseline
│   ├── pg_common.py              # Shared policy-gradient trainer (configuration, policy network, REINFORCE training loop)
│   ├── pg_baseline.py            # Entry point: REINFORCE on the original reward
│   ├── pg_reward_shaping.py      # Entry point: REINFORCE with the manual stuck penalty
│   ├── dqn_vqvae_masked.py       # Double DQN with a VQ-VAE self-loop penalty (classic-control tasks)
│   ├── dqn_atari_vqvae_masked.py # Atari Double DQN (18 actions) with a VQ-VAE penalty for redundant actions
│   ├── dqn_atari_baseline.py     # Standard Atari Double DQN baseline (minimal action space)
│   ├── plot_comparison.py        # Training curves: original return, shaped return, goal rate, TD loss (policy gradient: policy loss, entropy)
│   ├── plot_state_action_freq.py # Evaluation heatmaps: visited cells and preferred actions
│   ├── plot_training_action_freq.py  # JSON report of the irrelevant actions taken during training
│   ├── plot_q_values.py          # Draws the Q-values of two agents as heatmaps & a bar chart (learned penalty: the action it takes is written in the cell); --policy: action probabilities of two policy-gradient agents
│   ├── plot_learned_penalty.py   # The learned penalty over training (stuck vs moving transitions, how often it changed the action, its loss); stuck rate and episode length of every agent
│   ├── statistical_analysis.py   # Paired Wilcoxon test: reward shaping vs baseline across seeds
│   └── architecture_diagram.py   # Draws the architecture figure of the VQ-VAE agent
├── .github/workflows/
│   ├── run_experiments.yml       # Baseline vs reward shaping on both envs
│   ├── run_learned_penalty_experiments.yml   # Baseline vs manual penalty vs learned penalty
│   ├── run_policy_gradient_experiments.yml   # REINFORCE: baseline vs manual penalty (no DQN agent)
│   └── run_q_value_visualization.yml         # Visualizing Q values: baseline vs reward shaping
├── hpc/ozstar/                   # SLURM scripts for the Atari runs
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── TECHNICAL.md                  # Detailed technical reference
├── results/                      # Training output (CSV logs, model weights, configs); not committed
└── plots/                        # Plots committed by the workflows, one timestamped folder per run
    ├── plots_policy_gradient_<env>_<grid>_<timestamp>/
    │   ├── reward_comparison/    # Training curves (per seed & mean over seeds), stuck rate, episode length, evaluation heatmaps
    │   ├── visualizing_policy_manual_penalty/    # Most likely action and its probability in every cell: baseline vs manual penalty
    │   └── action_freq/          # Irrelevant-action report
    └── plots_learned_penalty_<env>_<grid>_<timestamp>/
        ├── reward_comparison/    # Training curves (per seed & mean over seeds) + evaluation heatmaps
        ├── visualizing_q_values_manual_penalty/    # Q-value heatmaps: baseline vs reward shaping
        ├── visualizing_q_values_learned_penalty/   # Q-value heatmaps: baseline vs learned penalty (the action the learned-penalty agent takes is written in the cell)
        ├── action_freq/          # Irrelevant-action report
        └── learned_penalty/      # The learned penalty over training; stuck rate and episode length of every agent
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
| Run Policy-Gradient Experiments | policy-gradient baseline, manual penalty | REINFORCE without a penalty and with the manual stuck penalty; no DQN agent is trained, so the plots show these two agents only |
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

# Policy-gradient agents (REINFORCE), in a results folder of their own so that their plots show only these two agents
python src/pg_baseline.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout --results-dir results/policy_gradient
python src/pg_reward_shaping.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout --results-dir results/policy_gradient

# Policy gradient: training curves, the learned policy on the grid, one evaluation episode with sampled actions
python src/plot_comparison.py --env-id MiniGrid-DoorKey-6x6-v0 --results-dir results/policy_gradient --plots-dir plots/policy_gradient
python src/plot_q_values.py --env-id MiniGrid-DoorKey-6x6-v0 --results-dir results/policy_gradient --plots-dir plots/policy_gradient --compare pg_baseline pg_reward_shaping --label-a "Baseline PG" --label-b "RS-PG (manual penalty)" --policy
python src/plot_state_action_freq.py --env-id MiniGrid-DoorKey-6x6-v0 --results-dir results/policy_gradient --plots-dir plots/policy_gradient --sample-actions
```

---

## Outputs

### Results Directory
Each training run creates a timestamped folder under `results/`:
```
results/MiniGrid-DoorKey-6x6-v0__ddqn_learned_penalty__1__1718300000/
├── config.json           # All hyperparameters used
├── episodes.csv          # Per-episode: original return, shaped return, length, goal reached, epsilon (no epsilon for the policy-gradient agents)
├── metrics.csv           # Per-interval: TD loss, Q-values, stuck rate, mean penalty; learned penalty: the network's output for stuck and for moving transitions, how often the penalty changed the action, its loss (policy-gradient agents: policy loss, entropy, mean weight, stuck rate, mean penalty)
├── q_net.pt              # Saved Q-network weights (DQN agents)
├── policy_net.pt         # Policy-gradient agents, in place of q_net.pt: the trained policy network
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
- `visualizing_q_values_learned_penalty/q_values/...` — `max_a Q(s, a)` of the baseline and the learned-penalty agent for every free cell and facing direction; for the learned-penalty agent the action written in a cell is `argmax [Q - penalty]`, the one it takes.
- `reward_comparison/<env>_test_seed<k>_q_values.png` — visited cells and actions of evaluation episodes; the learned-penalty agent acts by `argmax [Q - penalty]`, as in training.

### Policy-Gradient Plots
Paths are relative to the run folder `plots/plots_policy_gradient_<env>_<grid>_<timestamp>/`.
- `reward_comparison/<env>_comparison_seed<k>_<metric>.png` and `<env>_mean_<metric>.png` — the two agents on the same axes, per seed and as the mean over seeds. `<metric>` is `episodic_return`, `shaped_return`, `goal_reach`, `policy_loss` or `entropy`.
- `reward_comparison/stuck_rate_by_agent.png`, `episode_length_by_agent.png` — the share of steps that changed nothing and the episode length of the two agents over training.
- `reward_comparison/<env>_test_seed<k>_sampled.png` — visited cells and actions of one evaluation episode per agent, in which every action is sampled from the policy, as in training.
- `visualizing_policy_manual_penalty/policy/<Empty or DoorKey>/seed_<k>/policy_*.png` — the most likely action and its probability `max_a policy(a | s)` of the baseline and the manual-penalty agent for every free cell and facing direction; for every task stage one combined figure and one figure per facing direction; `visualizing_policy_manual_penalty/policy/policy_comparison.png` is a bar chart of the mean of that probability.
- `action_freq/<env>_action_analysis.json` — the irrelevant actions taken during training, with `rs_pg_improvement` (manual penalty) measured against `pg_baseline`.

---

## Key Design Decisions

1. **Exploration grows with the grid size:** On 6×6 and 8×8 grids epsilon decays to 0.01 over the first half of training. On 10×10 grids it decays more slowly, over 80% of training, and stays at 0.1. This holds for the DQN agents; the policy-gradient agents have no epsilon and explore by sampling from their policy.

2. **FullyObsWrapper:** MiniGrid's default 7×7 partial view makes it a POMDP. Since our networks have no memory (no LSTM/attention), they cannot solve POMDPs. Full observability converts it to a standard MDP.

3. **Direction appended to observation:** The flattened grid image is followed by the agent's facing direction as a one-hot vector, because knowing which way you face is crucial for deciding whether to turn or move forward.

4. **Environment reward for logging, shaped reward for learning:** A penalty is only added to the reward the agent learns from. The comparison plots use the original environment reward, ensuring fair comparison; the shaped return is logged separately. The policy-gradient agents follow the same rule: a penalty changes only the weight of an action in the policy-gradient loss. The learned penalty never enters a reward at all: it is subtracted from the Q-values when the agent chooses.

5. **Task-specific action subsets:** Removing irrelevant actions (like `drop` in Empty) shrinks the action space and accelerates learning.

6. **DQN vs DDQN:** A DQN entry-point script chooses the TD target: `dqn_vanilla.py` uses standard DQN (`max_a Q_target`), the `ddqn_*.py` scripts use Double DQN (online selects, target evaluates). This allows direct comparison of Q-value overestimation.

7. **Fixed replay buffer:** The buffer holds 30,000 transitions for every grid size. (DQN agents; the policy-gradient agents have no replay buffer and use the steps of an episode for one gradient step only.)

8. **One place for hyperparameters:** every constant is set once, in the configuration section of the trainer (`src/dqn_common.py` for the DQN agents; `src/pg_common.py` for the settings only the policy-gradient agents have), and not through command-line arguments or workflow inputs.

9. **Plain REINFORCE:** The policy-gradient agents use the reward-to-go formula without a baseline, a discount or an entropy bonus. The two agents differ only in the penalty that is added to the reward: none, or the manual stuck penalty.

10. **Learned penalty in turns:** The learned-penalty agent trains its Q-network alone until the first goal, then the Q-network and the penalty network in turns of 10 episodes while epsilon decays, so that a change of the agent's choice can be credited to one of them; after the decay the penalty network is frozen. Its policy-gradient step holds the Q-values fixed (stop-gradient) and weights every step by the Q-network's one-step TD error of the original reward.

---

## Visualizing Q Values

The `run_q_value_visualization.yml` workflow trains the **Double DQN baseline** (`ddqn_baseline.py`) and the **reward-shaped Double DQN** (`ddqn_reward_shaping.py`) on both environments with a fixed layout. After training, `plot_q_values.py` draws, for the two agents:

1. **Q-Value Heatmaps**: `max_a Q(s, a)` of each agent for every free cell and facing direction, one figure per task stage.

2. **Bar Chart**: the mean maximum Q-value of the two agents.

Pass `--compare dqn_vanilla ddqn_baseline` to compare standard DQN with Double DQN instead.

The policy-gradient agents have no Q-values. With `--policy`, `plot_q_values.py` loads their `policy_net.pt` and draws the most likely action and its probability `max_a policy(a | s)` instead; the `run_policy_gradient_experiments.yml` workflow writes these figures to `visualizing_policy_manual_penalty/`.

### Why Standard DQN Overestimates

Standard DQN uses `max_a Q_target(s', a)` as the TD target. The `max` operator applied to noisy Q-value estimates is a **positively biased estimator** — it systematically picks the noisiest (highest) estimate, inflating Q-values over training.

Double DQN fixes this by decoupling selection from evaluation:
- The **online network** selects the best action: `a* = argmax_a Q_online(s', a)`
- The **target network** evaluates it: `Q_target(s', a*)`

Since these are different networks, the noise doesn't compound, reducing overestimation.
