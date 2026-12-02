# Technical Reference

This document explains how the code in this repository works: the reinforcement-learning setting, the environments,
how states and actions become vectors, the DQN / Double DQN agent, the penalties that discourage useless actions
("masking"), and the GitHub workflows that run the experiments. The [README](README.md) gives the short overview and
the commands.

All MiniGrid hyperparameters live in the configuration section at the top of
[`src/dqn_common.py`](src/dqn_common.py). The values quoted here are copies of those constants.

## Contents

1. [The question the project asks](#1-the-question-the-project-asks)
2. [Reinforcement-learning background](#2-reinforcement-learning-background)
3. [Environments](#3-environments)
4. [Actions](#4-actions)
5. [States and their vector representations](#5-states-and-their-vector-representations)
6. [The Q-network and the training loop](#6-the-q-network-and-the-training-loop)
7. [The agents](#7-the-agents)
8. [The learned penalty](#8-the-learned-penalty)
9. [Masking](#9-masking)
10. [GitHub workflows and the HPC launcher](#10-github-workflows-and-the-hpc-launcher)
11. [Outputs](#11-outputs)
12. [File map](#12-file-map)

---

## 1. The question the project asks

An agent wastes much of its exploration on actions that do nothing useful in the state it is in: walking into a
wall, "picking up" when nothing is in front of it, two buttons that have the same effect. The project studies how an
agent can learn which actions are useless in which state, and how to steer it away from them.

In every experiment here the steering is done through the **reward**: a useless transition receives a negative
penalty, so its Q-value drops and the greedy policy stops choosing it. The agents differ in where the penalty comes
from:

| Source of the penalty | Agent | Script |
|---|---|---|
| none | Double DQN baseline | `src/ddqn_baseline.py` |
| a fixed rule: the observation did not change | reward-shaped Double DQN | `src/ddqn_reward_shaping.py` |
| a small neural network trained on the true reward | learned-penalty Double DQN | `src/ddqn_learned_penalty.py` |
| a VQ-VAE: the discrete code of the state did not change | VQ-VAE "masked" agents | `src/dqn_vqvae_masked.py`, `src/dqn_atari_vqvae_masked.py` |

---

## 2. Reinforcement-learning background

**Markov decision process.** At every step the agent is in a state $s$, takes an action $a$, receives a reward $r$
and moves to a next state $s'$. The return is the discounted sum of rewards
$G = r_0 + \gamma r_1 + \gamma^2 r_2 + \dots$ with discount factor $\gamma$ (0.95 on MiniGrid).

**Q-function.** $Q(s, a)$ is the expected return when taking action $a$ in state $s$ and acting greedily afterwards.
The optimal Q-function satisfies the Bellman equation

$$Q^*(s, a) = \mathbb{E}\left[\, r + \gamma \max_{a'} Q^*(s', a') \,\right].$$

**DQN.** A neural network $Q_\theta$ approximates $Q^*$. It is trained to make $Q_\theta(s, a)$ equal to a target
$y$ built from the next state, with three standard ingredients:

- **Replay buffer.** Transitions $(s, a, r, s', \text{terminated})$ are stored and random batches are sampled from
  them, so that consecutive updates are not correlated.
- **Target network.** A copy $Q_{\bar\theta}$ of the network, refreshed only every few hundred steps, computes the
  target, so that the target does not move with every update.
- **Epsilon-greedy exploration.** With probability $\epsilon$ the agent takes a random action, otherwise the action
  with the highest Q-value. $\epsilon$ decays linearly during training.

The loss is the mean squared TD error $\big(Q_\theta(s, a) - y\big)^2$ over the batch.

**Standard DQN target** (`src/dqn_vanilla.py`):

$$y = r + \gamma \, (1 - \text{terminated}) \, \max_{a'} Q_{\bar\theta}(s', a')$$

The same network both selects and evaluates the best next action. The maximum over noisy estimates is biased
upwards, so standard DQN overestimates Q-values.

**Double DQN target** (all `ddqn_*.py` scripts):

$$a^* = \arg\max_{a'} Q_\theta(s', a'), \qquad y = r + \gamma \, (1 - \text{terminated}) \, Q_{\bar\theta}(s', a^*)$$

The online network selects the action and the target network evaluates it, which removes most of the bias.

**Terminated versus truncated.** An episode ends either because the goal was reached (`terminated`) or because the
step limit was hit (`truncated`). Only `terminated` is stored in the buffer: when an episode is cut by the step limit,
$s'$ is an ordinary state and the target must still bootstrap from it.

---

## 3. Environments

The main experiments use two [MiniGrid](https://minigrid.farama.org/) grid worlds, each at three sizes.

| Environment | Task | Agent actions |
|---|---|---|
| `MiniGrid-Empty-Random-{6x6, 8x8, 10x10}-v0` | An empty room. Reach the goal in the bottom-right corner; the agent starts at a random cell. | left, right, forward |
| `MiniGrid-DoorKey-{6x6, 8x8, 10x10}-v0` | A wall with a locked door splits the room. Pick up the key, open the door, reach the goal. | left, right, forward, pickup, toggle |

MiniGrid ships only some of these sizes. `dqn_common.py` registers the missing ones
(`Empty-Random-8x8`, `Empty-Random-10x10`, `DoorKey-10x10`) with gymnasium when it is imported.

**Grid size.** The size counts the outer wall ring, so a 6×6 grid has a 4×4 interior. Coordinates $(x, y)$ start at
the top-left corner; $x$ grows to the right and $y$ grows downwards.

**Fixed layout.** With `--fixed-layout` the environment is reset with the same seed at the start of every episode,
so the walls, the key, the door and the agent's start cell are identical in every episode of a run. Different seeds
give different layouts. All three GitHub workflows use this flag. Without it the layout changes every episode.

**Episode step limit.** MiniGrid's own limit is kept (`--max-steps -1`):

| Grid | Empty-Random ($4 \cdot \text{size}^2$) | DoorKey ($10 \cdot \text{size}^2$) |
|---|---|---|
| 6×6 | 144 | 360 |
| 8×8 | 256 | 640 |
| 10×10 | 400 | 1000 |

**Reward.** `MarkovianStepPenaltyWrapper` replaces MiniGrid's reward, which shrinks with the number of steps taken,
by one that depends only on the transition:

| Event | Reward |
|---|---|
| the step that reaches the goal | $+1$ |
| every other step | $-0.01$ |

An episode that never reaches the goal on DoorKey 10×10 therefore returns $1000 \times (-0.01) = -10$. This is the
**original** (environment) reward. Penalties are added on top of it only for learning; see
[section 7](#7-the-agents).

---

## 4. Actions

MiniGrid has seven actions. `MiniGridActionSubsetWrapper` gives the agent only the ones a task needs (the default,
`--action-set task`), so the agent's action index is a position in the subset, not MiniGrid's own index.

| MiniGrid index | Name | Effect | Agent index in Empty | Agent index in DoorKey |
|---|---|---|---|---|
| 0 | `left` | turn 90° left, stay in the cell | 0 | 0 |
| 1 | `right` | turn 90° right, stay in the cell | 1 | 1 |
| 2 | `forward` | move one cell in the facing direction, if it is free | 2 | 2 |
| 3 | `pickup` | pick up the object in front | – | 3 |
| 4 | `drop` | drop the carried object | – | – |
| 5 | `toggle` | open or close the door in front | – | 4 |
| 6 | `done` | unused | – | – |

The Q-network has one output per agent action: 3 in Empty, 5 in DoorKey. `--action-set full` gives all seven.

The agent's **direction** is a number 0–3: 0 = East (right), 1 = South (down), 2 = West (left), 3 = North (up).
`left` lowers it by one and `right` raises it by one, modulo 4.

Several actions can leave the state unchanged: `forward` into a wall or the closed door, `pickup` with nothing in
front, `toggle` with no door in front. These are the "useless" transitions the penalties target.

---

## 5. States and their vector representations

The code uses two different representations of the same state: a dense observation vector for the Q-network, and a
small discrete description for the learned penalty and the plots.

### 5.1 Observation vector (input of the Q-network)

`make_env` stacks these wrappers:

```
gym.make(env_id)
  -> MarkovianStepPenaltyWrapper      reward: +1 at the goal, -0.01 otherwise
  -> MiniGridActionSubsetWrapper      only the actions of the task
  -> FullyObsWrapper                  the whole grid instead of the agent's 7x7 view
  -> ImgObsWrapper                    keep only the grid image of the observation dictionary
  -> FlatImageAndDirectionWrapper     flatten, scale to [0, 1], append the direction
```

`FullyObsWrapper` makes the problem a Markov decision process: the network has no memory, so it could not solve the
partially observed version.

After `ImgObsWrapper` the observation is an integer array of shape (width, height, 3), indexed `[x, y, channel]`.
Each cell holds three numbers:

| Channel | Meaning | Values | Divided by |
|---|---|---|---|
| 0 | object type | 1 empty, 2 wall, 4 door, 5 key, 8 goal, 10 agent | 10 |
| 1 | colour | 0 red, 1 green, 2 blue, 3 purple, 4 yellow, 5 grey | 5 |
| 2 | state | door: 0 open, 1 closed, 2 locked; in the agent's cell: its direction 0–3 | 3 |

`FlatImageAndDirectionWrapper` divides each channel by its largest value, flattens the array (cell $(x, y)$,
channel $c$ lands at position $(x \cdot \text{height} + y) \cdot 3 + c$) and appends the agent's direction as a
one-hot vector of length 4.

| Grid | Observation length ($\text{width} \cdot \text{height} \cdot 3 + 4$) |
|---|---|
| 6×6 | 112 |
| 8×8 | 196 |
| 10×10 | 304 |

Worked example, DoorKey 6×6 with seed 1 at the start of an episode (agent at $(1, 4)$ facing North):

| Cell | Content | Raw values | In the observation vector |
|---|---|---|---|
| $(1, 1)$ | yellow key | `[5, 4, 0]` | `[0.5, 0.8, 0.0]` |
| $(2, 1)$ | yellow locked door | `[4, 4, 2]` | `[0.4, 0.8, 0.667]` |
| $(1, 4)$ | agent facing North | `[10, 0, 3]` | `[1.0, 0.0, 1.0]` |
| $(4, 4)$ | green goal | `[8, 1, 0]` | `[0.8, 0.2, 0.0]` |
| $(0, 0)$ | grey wall | `[2, 5, 0]` | `[0.2, 1.0, 0.0]` |

The last four entries are `[0, 0, 0, 1]`: direction 3, North.

Whether the agent carries the key is not a separate entry. It shows indirectly: the key disappears from the grid
once it is picked up, and the door's state changes when it is opened.

### 5.2 Discrete state (learned penalty and plots)

`DiscreteStateSpace` in [`src/learned_penalty.py`](src/learned_penalty.py) describes a state by the facts that
matter for the task:

- Empty: $s = (x, y, \text{direction})$
- DoorKey: $s = (x, y, \text{direction}, \text{key picked}, \text{door opened})$

and numbers the states from 0:

```
index = (x * height + y) * 4 + direction                    # Empty
index = (index * 2 + key_picked) * 2 + door_opened          # DoorKey: two more binary digits
```

| Grid | Number of states, Empty ($W \cdot H \cdot 4$) | Number of states, DoorKey ($W \cdot H \cdot 16$) |
|---|---|---|
| 6×6 | 144 | 576 |
| 8×8 | 256 | 1024 |
| 10×10 | 400 | 1600 |

The count includes wall cells, which the agent never occupies. `key picked` and `door opened` are "sticky" within an
episode: once the key has been carried or the door has been open they stay true until the episode ends.

The index is used only to record and plot the learned penalty. The penalty network itself does not receive it:
its input is the observation vector of [section 5.1](#51-observation-vector-input-of-the-q-network).

Worked example, DoorKey 6×6, state $(x{=}1, y{=}4, \text{direction}{=}3, \text{no key}, \text{door closed})$:

```
index = ((1 * 6 + 4) * 4 + 3) * 4 = 172
```

### 5.3 Task stage

The plots split DoorKey into three stages, because the right action in a cell depends on the stage:

| Stage | Key | Door |
|---|---|---|
| 0, "initial" | on the ground | closed |
| 1, "key picked" | carried | closed |
| 2, "door opened" | carried | open |

---

## 6. The Q-network and the training loop

**Network** (`QNetwork`): a multilayer perceptron

```
observation (112 / 196 / 304) -> Linear(256) -> ReLU -> Linear(256) -> ReLU -> Linear(number of actions)
```

**Fixed hyperparameters:**

| Setting | Value |
|---|---|
| Learning rate (Adam) | 0.00171 |
| Discount factor $\gamma$ | 0.95 |
| Replay buffer | 30,000 transitions, sampled uniformly |
| Batch size | 128 |
| Learning starts | after 2,000 steps |
| Train frequency | one gradient step every 10 environment steps |
| Target network refresh | every 264 environment steps |
| Gradient clipping | norm 10 |
| Start epsilon | 1.0 |

**Settings chosen by the grid size** named in `--env-id` (`parse_args`):

| Grid | Training steps | Epsilon decays over | End epsilon |
|---|---|---|---|
| 6×6 | 200,000 | the first 50% | 0.01 |
| 8×8 | 500,000 | the first 50% | 0.01 |
| 10×10 | 1,000,000 | the first 80% | 0.1 |

**One step of the loop** (`train` in `dqn_common.py`):

1. Compute $\epsilon$ and choose an action epsilon-greedily from $Q_\theta$.
2. Count the (cell, direction, action, stage) visit for the frequency plots.
3. Step the environment and note whether the observation changed.
4. Compute the penalty of the transition, depending on the agent ([section 7](#7-the-agents)).
5. Store the transition in the replay buffer.
6. At the end of an episode, write one row to `episodes.csv` and reset the environment.
7. Every 10 steps, after the first 2,000: sample a batch, build the TD target, take one Adam step on the TD loss.
8. Every 264 steps: copy $Q_\theta$ into the target network.
9. Every 1,000 steps: write one row to `metrics.csv`.

**Reproducibility.** `--seed` seeds Python, NumPy, PyTorch and the environment's action sampler. The same seed also
fixes the layout when `--fixed-layout` is set.

---

## 7. The agents

All MiniGrid agents share the loop above. An entry script only chooses the TD target and the penalty type.

| Script | TD target | Penalty added to the reward the agent learns from |
|---|---|---|
| `random_agent.py` | – | – (uniformly random actions; the performance floor) |
| `dqn_vanilla.py` | standard DQN | none |
| `ddqn_baseline.py` | Double DQN | none |
| `ddqn_reward_shaping.py` | Double DQN | `PENALTY` $= -1$ whenever the observation did not change |
| `ddqn_learned_penalty.py` | Double DQN | `PENALTY` $\times$ flag, with a learned flag that is 0 or 1 |
| `ddqn_learned_penalty_transition.py` | Double DQN | the same, but the flag is computed from the whole transition $(s, s', s - s')$ |

**Two returns are logged for every episode.**

- `episodic_return`: the sum of the original reward only. Agents are compared on this.
- `shaped_episodic_return`: the sum of original reward plus penalty, which is what the agent is trained on. It
  equals `episodic_return` for agents without a penalty.

**The manual ("stuck") penalty.** `ddqn_reward_shaping.py` compares the observation before and after the step. If
they are identical, the action had no effect, and $-1$ is added to the stored reward. It needs no knowledge of the
environment, but it can only detect transitions that change nothing at all.

---

## 8. The learned penalty

`ddqn_learned_penalty.py` replaces the fixed rule by a network that decides, for every action in every state,
whether the action is penalised. The code is in [`src/learned_penalty.py`](src/learned_penalty.py).

### 8.1 The penalty network

`PenaltyNetwork` is a small multilayer perceptron:

```
observation of s (112 / 196 / 304) -> Linear(32) -> ReLU -> Linear(32) -> ReLU -> Linear(number of actions) = one logit per action
```

The input is the observation vector the Q-network reads, with the same length and the same encoding. The action is
not an input: every action has its own output ("head"), so the network answers for all actions of a state at once.

$$p(s, a) = \sigma\big(\text{logit}_a(s)\big) \in (0, 1), \qquad \text{flag}(s, a) = \operatorname{round}\big(p(s, a)\big) \in \{0, 1\}$$

$$\text{penalty}(s, a) = \texttt{PENALTY} \cdot \text{flag}(s, a), \qquad \texttt{PENALTY} = -1$$

The flag is 1 when the sigmoid output is above 0.5 (a positive logit). Every penalty is therefore either 0 or $-1$.

The weights start from Xavier-uniform values and the biases from zero. The starting logits are then scattered
around 0, so about half of the (state, action) pairs start with flag 1.

The hidden layers are shared by all states and actions, so an update made for one pair also changes the flags of
similar states, including ones the agent has not visited yet.

**Rounding and the gradient.** Rounding has a zero gradient everywhere, which alone would make the network
untrainable. `probabilities_and_flags` therefore uses the straight-through estimator: the value passed on is the
rounded flag, while the gradient is that of the sigmoid output $p(s, a)$.

**Second version: the whole transition as input.** `ddqn_learned_penalty_transition.py` trains the same agent with
a larger input of the penalty network (`PenaltyNetwork(..., with_next_state=True)`):

```
[ observation of s | observation of s' | observation of s - observation of s' ] (3 × 112 / 196 / 304)
    -> Linear(32) -> ReLU -> Linear(32) -> ReLU -> Linear(number of actions) = one logit per action
```

The third block is all zeros exactly when the action changed nothing, which is what the manual stuck penalty tests
for. The outputs, the rounding and the training rule are unchanged. Because $s'$ is the state the action taken led
to, only the head of that action is meaningful for a given input; the other heads are not used. The network is
therefore evaluated after the environment step, and at replay time on the stored $(s, a, s')$.

The two versions run side by side in the learned-penalty workflow. `plot_learned_penalty.py` and
`plot_penalty_explorer.py` take `--exp-name` to choose which of the two is drawn.

### 8.2 How the penalty enters learning

The replay buffer stores the **original** reward. When a batch is sampled, the penalty of each (state, action)
pair is computed again from the network as it is at that moment and added to the reward. The agent's Q-values are
learned from this shaped reward, and the agent acts on their argmax. A transition collected early in
training is therefore always shaped by the current penalties, not by the ones that existed when it was collected.

### 8.3 How the penalty network is trained

The network is trained to maximise the **original** return, although the agent learns from the shaped reward. The
original return depends on the penalties only through what the agent learns from them, so the gradient is taken
through one learning step of the agent (a meta-gradient). `MetaGradientPenaltyTrainer.update` does this on every
replay batch, before the agent's own update:

1. **A critic of the original reward.** A second Q-network $Q_{\text{true}}$, with the same architecture as the
   agent, is trained by Double DQN on the original reward alone.

2. **One simulated step of the agent.** With $\rho$ the (positive) size of the penalty and $\alpha$ the agent's
   learning rate, the agent's weights after one TD step on the shaped reward $r - \rho$ are

   $$\theta' = \theta - \alpha \, \nabla_\theta L_{\text{TD}}(\theta;\; r - \rho).$$

   The step is computed without changing the agent, and it stays differentiable with respect to the weights of the
   penalty network, which enter through $\rho$.

3. **Objective.** The updated Q-values are turned into a policy with a softmax of temperature $\tau = 0.1$, and the
   policy is scored by the critic of the original reward:

   $$J = \mathbb{E}_s \left[ \sum_a \operatorname{softmax}\big(Q_{\theta'}(s, \cdot) / \tau\big)_a \; Q_{\text{true}}(s, a) \right]$$

   The penalty network takes one Adam step (learning rate `PENALTY_LR` = 0.0001) that increases $J$.

In words: a penalty is good if, after the agent learns from it, the agent prefers actions that the original reward
rates highly.

The gradient that reaches the penalty network is very small (about $10^{-8}$ per weight in a test run), so its Adam
optimizer uses $\epsilon = 10^{-15}$ instead of the default $10^{-8}$, which would otherwise shrink the steps to
almost nothing.

### 8.4 What is recorded

The training loop keeps a list of every transition $(s, a, s')$ the agent has made, with the observation of $s$.
Every 1,000 steps, and once more after the last step, the network is evaluated on each of them: the sigmoid output
of the head of action $a$ (`probabilities`) and the flag it rounds to (`scores`) are saved together with how often
the transition has been made (`penalty_history.npz`). The static penalty maps and the interactive page are drawn
from this file. $s'$ is recorded only so that the plots can tell what the action did (for example `forward` into a
wall) and where the interactive page should move the agent; it is not an input of the network.

`metrics.csv` also logs `penalised_share_stuck` and `penalised_share_move`: the share of the agent's recent steps
with an unchanged (changed) observation whose flag was 1.

---

## 9. Masking

"Masking" in this project means discouraging the actions that are useless in a state. Two mechanisms exist in the
code, and only the first one removes actions outright.

**Hard restriction of the action set.** `MiniGridActionSubsetWrapper` removes the actions a task never needs
(`drop` and `done` everywhere; `pickup` and `toggle` in Empty). This is decided per environment by hand and does not
depend on the state.

**Soft masking through the reward.** No action is ever forbidden in a particular state. A useless transition
instead receives a negative penalty, which lowers the Q-value of that action in that state until the greedy policy
stops choosing it. The three penalty sources differ in how they decide that a transition is useless:

| Method | Rule | Works on |
|---|---|---|
| Manual stuck penalty | the observation is unchanged | MiniGrid |
| Learned penalty | a network trained on the original reward ([section 8](#8-the-learned-penalty)) | MiniGrid |
| VQ-VAE penalty | the discrete code of the state is unchanged | classic control, Atari |

### 9.1 VQ-VAE penalty for continuous states and pixels

On MiniGrid "nothing changed" can be checked exactly. With continuous states or pixels, two consecutive
observations are never exactly equal. The VQ-VAE scripts first turn each observation into one of $K$ discrete
codes, and then call a transition useless when the code does not change.

**Vector quantisation.** An encoder maps the observation to a vector $z_e$. The quantiser replaces $z_e$ by the
nearest of $K = 256$ codebook vectors $z_q$ (each of dimension 8); the index of that vector is the discrete code. A
decoder reconstructs the observation from $z_q$. The loss is

$$L = \underbrace{\lVert \hat{x} - x \rVert^2}_{\text{reconstruction}} + \underbrace{\lVert \operatorname{sg}[z_e] - z_q \rVert^2}_{\text{codebook}} + \beta \, \underbrace{\lVert z_e - \operatorname{sg}[z_q] \rVert^2}_{\text{commitment}}, \qquad \beta = 0.25$$

where $\operatorname{sg}$ stops the gradient. The quantisation step has no gradient of its own, so the gradient of
the reconstruction loss is copied from $z_q$ to $z_e$ unchanged (the straight-through estimator).

In both scripts the VQ-VAE is trained once, on observations collected with a random policy, before the agent
starts, and is then frozen.

**Classic control** ([`src/dqn_vqvae_masked.py`](src/dqn_vqvae_masked.py): Acrobot, CartPole, MountainCar,
LunarLander).

- Encoder and decoder are MLPs with two hidden layers of 128 units.
- Trained for 50 epochs on 20,000 random-policy states.
- Rule: if $\text{code}(s) = \text{code}(s')$ (a self-loop), `--mask-penalty` (default 1.0) is subtracted from the
  reward.

**Atari** ([`src/dqn_atari_vqvae_masked.py`](src/dqn_atari_vqvae_masked.py)).

- Observation: 4 stacked greyscale 84×84 frames, frame skip 4. The full set of 18 Atari actions is used, which
  contains many actions that do the same thing in a given game.
- Q-network: the Nature-DQN network, three convolutions (32 filters 8×8 stride 4, 64 filters 4×4 stride 2,
  64 filters 3×3 stride 1), then Linear(512), then one output per action.
- VQ-VAE encoder: the same three convolutions, an average over the 7×7 feature map, then Linear(8). The whole
  observation gets **one** code. The decoder mirrors the encoder. Trained for 10 epochs on 5,000 random-policy
  observations.
- Rule: the penalty is subtracted when the transition is a **self-loop** ($\text{code}(s) = \text{code}(s')$) or an
  **action alias**: a different action has already produced the same code transition
  $\text{code}(s) \to \text{code}(s')$ earlier in training.
- `--agent ddqn_baseline` runs the same Double DQN on 18 actions without VQ-VAE and penalty.
  [`src/dqn_atari_baseline.py`](src/dqn_atari_baseline.py) is the conventional benchmark on the game's minimal
  action set.

In all penalised agents the logs report the original reward; the penalty changes only the reward stored for
learning.

---

## 10. GitHub workflows and the HPC launcher

The three workflows in `.github/workflows/` are started by hand (`workflow_dispatch`) from the Actions tab.

**Inputs, common to all three:**

| Input | Meaning | Default |
|---|---|---|
| `grid_size` | 6x6, 8x8 or 10x10; applied to both environments | 6x6 |
| `num_seeds` | seeds 1 … N are run | 3 |
| `max_steps` | episode step limit; -1 keeps MiniGrid's own | -1 |
| `interactive_page` | learned-penalty workflow only: also build the interactive page of every seed | unticked |

Training length and exploration follow from the grid size inside `dqn_common.py`; they are not workflow inputs.

**Structure, common to all three:**

1. `seeds`: turns `num_seeds` into the list of seeds.
2. `train`: one job per (agent, environment, seed), all in parallel, each run with `--fixed-layout`. Every job
   uploads its `results/` folder as an artifact, kept for 14 days.
3. `plot`: downloads the artifacts of this run only, draws the plots, and commits the `plots/` folder to `main`.
   Each run writes a new folder named with a timestamp.

| Workflow | Agents trained | Plots written to |
|---|---|---|
| `run_experiments.yml` | Double DQN baseline, reward shaping | `plots/plots_<env>_<grid>_<timestamp>/` |
| `run_learned_penalty_experiments.yml` | baseline, reward shaping, learned penalty (input s), learned penalty (input s, s', s - s') | `plots/plots_learned_penalty_<env>_<grid>_<timestamp>/` |
| `run_q_value_visualization.yml` | baseline, reward shaping | `plots/visualizing_q_values_<grid>_<timestamp>/<env>/` |

**Plot folders:**

| Folder | Script | Content |
|---|---|---|
| `reward_comparison/` | `plot_comparison.py`, `plot_state_action_freq.py` | original return, shaped return, goal rate and TD loss over training, per seed and as the mean over seeds; evaluation heat maps of visited cells and preferred actions |
| `visualizing_q_values*/` | `plot_q_values.py` | $\max_a Q(s, a)$ of two agents for every cell, facing direction and task stage |
| `action_freq/` | `plot_training_action_freq.py` | JSON report of the useless actions taken during training |
| `learned_penalty/`, `learned_penalty_transition/` (one per learned-penalty agent) | `plot_learned_penalty.py`, `plot_penalty_explorer.py` | the share of stuck and moving steps penalised over training, the trained flag of every action on the grid, and (only when the workflow's `interactive_page` box is ticked) one interactive page per seed |
| run folder root | `statistical_analysis.py` (`run_experiments.yml` only) | paired Wilcoxon signed-rank test, reward shaping against the baseline |

**Penalty maps** (`<env>_penalty_transitions_seed<k>[_stage].png`): one figure per task stage, with one panel per
facing direction of the agent. Each mark is one action the agent took in that state, coloured by its trained
penalty: an arrow for `forward`, a bar for a blocked `forward`, a triangle for a turn, a diamond for `pickup`, a
square for `toggle`. Nothing is averaged.

**Interactive page** (`<env>_penalty_explorer_seed<k>.html`): a self-contained file to open in a browser. The agent
starts in the run's start state and is walked by clicking the marks in its cell or with the keyboard. For the
agent's current state the page lists every action with its penalty and how often the agent chose it, plots those
penalties over training, and shows the return curves. A slider selects the training episode.

**Atari on OzSTAR.** The Atari runs are too long for GitHub Actions. `hpc/ozstar/submit_atari_matrix.py` submits one
SLURM GPU job per (game, agent, seed) for `ALE/DemonAttack-v5`, `ALE/BeamRider-v5`, `ALE/MsPacman-v5` and
`ALE/Qbert-v5`; see [`hpc/ozstar/README.md`](hpc/ozstar/README.md).

---

## 11. Outputs

Each training run writes a folder `results/<env_id>__<agent>__<seed>__<timestamp>/`:

| File | Content |
|---|---|
| `config.json` | every setting of the run |
| `episodes.csv` | one row per episode: step, original return, shaped return, length, goal reached, epsilon |
| `metrics.csv` | one row per 1,000 steps: TD loss, mean and maximum Q-value, share of steps with an unchanged observation, mean penalty; for the learned penalty also the share of steps penalised on unchanged and on changed observations and the two training losses |
| `q_net.pt` | the trained Q-network |
| `state_action_counts*.npy` | how often each action was taken in each (cell, direction, stage): whole training, last half, last quarter |
| `penalty_net.pt` | learned penalty only: the trained penalty network |
| `penalty_history.npz` | learned penalty only: the sigmoid output and the flag of every (state, action) pair tried, every 1,000 steps |

`results/` is not committed to the repository. The workflows commit only the `plots/` folder.

---

## 12. File map

| File | Role |
|---|---|
| `src/dqn_common.py` | configuration, environment wrappers, Q-network, replay buffer and training loop of all MiniGrid agents |
| `src/dqn_vanilla.py`, `src/ddqn_baseline.py`, `src/ddqn_reward_shaping.py`, `src/ddqn_learned_penalty.py`, `src/ddqn_learned_penalty_transition.py` | entry scripts: each calls `train` with a TD target and a penalty type |
| `src/learned_penalty.py` | discrete state space, penalty network and its meta-gradient trainer |
| `src/random_agent.py` | random-action baseline |
| `src/dqn_vqvae_masked.py` | Double DQN with a VQ-VAE self-loop penalty on classic-control tasks |
| `src/dqn_atari_vqvae_masked.py`, `src/dqn_atari_baseline.py` | Atari agents |
| `src/plot_*.py`, `src/statistical_analysis.py` | plots and the significance test |
| `src/penalty_explorer_template.html` | template of the interactive page, filled by `plot_penalty_explorer.py` |
| `src/architecture_diagram.py` | draws the architecture figure of the VQ-VAE agent |
| `src/continuous_to_discrete_state*.ipynb` | notebooks exploring VQ-VAE discretisation |
| `.github/workflows/` | the three workflows of [section 10](#10-github-workflows-and-the-hpc-launcher) |
| `hpc/ozstar/` | SLURM scripts for the Atari runs |
