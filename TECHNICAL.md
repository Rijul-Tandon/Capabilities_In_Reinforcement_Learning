# Technical Reference

This document explains how the code in this repository works: the reinforcement-learning setting, the environments,
how states and actions become vectors, the DQN / Double DQN agent, the penalties that discourage useless actions
("masking"), and the GitHub workflows that run the experiments. The
[README](README.md) gives the short overview and the commands.

The MiniGrid hyperparameters of the DQN agents live in the configuration section at the top of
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

In the DQN experiments the steering is done through a **penalty** in the reward: a useless transition receives a
negative reward, so its Q-value drops and the greedy policy stops choosing it. The agents differ in where the
penalty comes from:

| Source of the penalty | Agent | Script |
|---|---|---|
| none | Double DQN baseline | `src/ddqn_baseline.py` |
| a fixed rule: the observation did not change | reward-shaped Double DQN | `src/ddqn_reward_shaping.py` |
| a second network that reads the transition $s \to s'$ with its action and gives it a penalty between 0 and $-1$, trained to raise the value a critic (a baseline agent on the original reward) gives to the agent's choices | learned-penalty Double DQN | `src/ddqn_learned_penalty.py` |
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

MiniGrid ships only some of these sizes. `make_env` registers a missing one with gymnasium before it builds the
environment (`register_env`); the size is read from the id.

**Environments of a chosen size** (`run_large_minigrid_experiments.yml`). The same function builds DoorKey on any
grid and the four MiniGrid tasks of the *No Prior Mask* paper (Zhong et al., 2024), which are BabyAI levels:

| Environment id | Built from | Task | Whole grid | Actions the task needs |
|---|---|---|---|---|
| `MiniGrid-DoorKey-NxN-v0` | `DoorKeyEnv(size=N)` | as DoorKey above | N × N | left, right, forward, pickup, toggle |
| `BabyAI-PutNextLocal-SN-v0` | `PutNextLocal(room_size=N, num_objs=8)` | one room, 8 objects: put a named object next to another | N × N | left, right, forward, pickup, drop |
| `BabyAI-UnlockPickup-SN-v0` | `UnlockPickupOfSize(room_size=N)` | two rooms: take the key, unlock the door, pick up the box behind it | (2N − 1) × N | left, right, forward, pickup, drop, toggle |
| `BabyAI-Maze4Rooms-SN-v0` | `GoTo(num_rows=2, num_cols=2, num_dists=1)` | 2 × 2 rooms, closed doors: go to the one object | (2N − 1)² | left, right, forward, toggle |
| `BabyAI-Maze9Rooms-SN-v0` | `GoTo(num_rows=3, num_cols=3, num_dists=1)` | 3 × 3 rooms, closed doors: go to the one object | (3N − 2)² | left, right, forward, toggle |

- N is the side of ONE room in the BabyAI tasks (rooms side by side share a wall, hence 2N − 1 and 3N − 2).
  `grid_side_length` turns the id into the side of the whole grid, which chooses the settings of
  [section 6](#6-the-q-network-and-the-training-loop).
- `UnlockPickupOfSize` is a three-line subclass in `dqn_common.py`: BabyAI's `UnlockPickup` fixes the room size at 6.
  The key has to be dropped before the box can be picked up (the agent carries one object), hence `drop`.
- A BabyAI task is given as a sentence ("go to the yellow key"), which the wrappers drop. With `--fixed-layout` the
  objects and the sentence are the same in every episode, so the task is still well defined; without it the agent
  could not know which object is meant.
- The reward is that of every environment here: +1 on the step that completes the task, 0 otherwise.
- BabyAI sets short episode limits (72 steps for UnlockPickup-S6, 324 for Maze9Rooms-S6); `--max-steps` replaces them.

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
| every other step | $0$ |

There is no step penalty, as in the original MiniGrid. An episode returns 1 if it reaches the goal and 0 if it does
not, whatever its length; a shorter path is worth more only through the discount (a goal reached after $d$ steps is
worth $\gamma^{d-1}$ at the start). Until 2026-12-17 every other step gave $-0.01$, also in every plot made before
that day. For any sequence of actions the discounted return with that step penalty is $1.2$ times the return
without it, minus $0.2$ (with $\gamma = 0.95$), so the actions of a state keep their order. This is the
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

The Q-network has one output per agent action: 3 in Empty, 5 in DoorKey (the subsets of the other tasks are in the
table of [section 3](#3-environments)). `--action-set full` gives all seven in any environment; it is the
`action_set` input of `run_learned_penalty_experiments.yml` and `run_large_minigrid_experiments.yml`.
`--action-set doorkey` gives DoorKey's five in any environment (in Empty, `pickup` and `toggle` then do nothing); it
is the default of `run_transfer_learning.yml`, where Empty and DoorKey must have the same actions.

The agent's **direction** is a number 0–3: 0 = East (right), 1 = South (down), 2 = West (left), 3 = North (up).
`left` lowers it by one and `right` raises it by one, modulo 4.

Several actions can leave the state unchanged: `forward` into a wall or the closed door, `pickup` with nothing in
front, `toggle` with no door in front. These are the "useless" transitions the penalties target.

---

## 5. States and their vector representations

The Q-network reads a dense observation vector, built as follows. The penalty network of the learned-penalty agent
reads two of them and their difference both ways ([section 8](#8-the-learned-penalty)).

### 5.1 Observation vector (input of the Q-network)

`make_env` stacks these wrappers:

```
gym.make(env_id)
  -> MarkovianStepPenaltyWrapper      reward: +1 at the goal, 0 otherwise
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
| 20×20 | 1,204 |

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

### 5.2 Task stage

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
observation (112 / 196 / 304) -> Linear(64) -> ReLU -> Linear(256) -> ReLU -> Linear(number of actions)
                                 latent                hidden layer

grids with a side above 10, one more hidden layer:
... -> Linear(256) -> ReLU -> Linear(256) -> LayerNorm -> ReLU -> Linear(number of actions)
```

- **Latent** (`state_encoder`, `LATENT_SIZE` $= 64$). Most values of an observation are the same in every state of a
  layout (walls, empty cells). The first layer has far fewer units than the observation has values (1,204 on 20x20,
  7,504 on 50x50), so it has to keep what tells the states apart: a compact representation of the state.
- **Hidden layer** (`hidden_layer`, `HIDDEN_SIZE` $= 256$).
- **Extra layer** (`extra_layer`, only where `parse_args` sets `extra_hidden_layer`: grids with a side above 10). One
  more layer of 256 units with layer normalisation before its ReLU. Until 2026-12-21 its output was added to its
  input (a skip connection); that was taken out, and no network of the project has a skip connection now. The
  extra layer without it has not been trained locally.
- Until 2026-12-19 the network was `Linear(256) -> ReLU -> Linear(256) -> ReLU -> Linear(number of actions)`. A
  Q-network saved before that date has other layer names and cannot be loaded by the current scripts.

Local check of the new layers on the fixed layout, seeds 1 to 3, nothing else changed
(`plots/latent_64_check_20261219/`). A unit counts as active if its input is above 0 in at least one state of the
layout. The extra layer is used by the trainer only above 10x10; for the check it was switched on by hand on 8x8,
with the skip connection it had at that date.

| | 256 → 256 (before) | 64 → 256 | 64 → 256 → + 256 |
|---|---|---|---|
| Baseline, DoorKey 6x6: goal rate in the last quarter | 100% | 100% | not run |
| Baseline, DoorKey 6x6: step at which the goal rate first reaches 95% | 29k, 36k, 34k | 28k, 38k, 34k | not run |
| Baseline, DoorKey 8x8: goal rate in the last quarter | 100% | 100% | 99.6 to 99.8% |
| Baseline, DoorKey 8x8: step at which the goal rate first reaches 95% | 61k, 76k, 78k | 57k, 87k, 83k | 61k, 89k, 76k |
| Baseline, DoorKey 8x8: steps per episode in the last quarter | 19.6, 20.6, 16.6 | 19.4, 20.4, 16.5 | 22.2, 25.0, 18.6 |
| Baseline, DoorKey 8x8: active units of the first layer | 66 to 95 of 256 | 21 to 28 of 64 | 13 to 16 of 64 |
| Baseline, DoorKey 8x8: active units of the second layer | 82 to 102 of 256 | 154 to 184 of 256 | 133 to 150 of 256 (extra layer: 217 to 231) |
| Learned-penalty actor, DoorKey 6x6: goal rate in the last quarter | 100%, 100%, 100% | 100%, 100%, 99.9% | not run |
| Learned-penalty actor, DoorKey 6x6: steps per episode in the last quarter | 13.2, 15.5, 14.2 | 13.2, 16.1, 14.4 | not run |
| Learned penalty, DoorKey 6x6: penalty size of steps that change nothing | 0.99, 0.42, 0.76 | 1.00, 0.08, 0.93 | not run |
| Learned penalty, DoorKey 6x6: penalty size of steps that change the state | 0.004, 0.005, 0.003 | 0.004, 0.003, 0.080 | not run |
| DoorKey 20x20: time per step of the baseline | 7.5 ms | not run | 6.3 ms |
| DoorKey 20x20: time per step in the penalty network's turn | 47.0 ms | not run | 20.2 ms |

On these small grids the 64-unit first layer learns as well as the two layers of 256 units, and more units of the
layer behind it stay active. Fewer latent units stay active on the larger grid (38 to 42 of 64 on DoorKey 6x6, 21 to
28 on 8x8). The extra layer ended slightly worse on 8x8: the goal rate dips after it is learned, and the episodes
are 12 to 21% longer. A variant with layer normalisation after the first two layers as well (not in the code) kept
30 to 50 latent units active on 8x8 and reached 95% at 64k, 89k and 91k steps, with a final goal rate of 99.7 to
100%. Whether the new layers help on the large grids has not been run locally (2,000,000 steps per run).

**Fixed hyperparameters of the DQN agents:**

| Setting | Value |
|---|---|
| Learning rate (Adam) | 0.0003 (0.00171 until 2026-12-09, see the note below the table) |
| Discount factor $\gamma$ | 0.95 |
| Replay buffer | 30,000 transitions, sampled uniformly |
| Hindsight goals (`ddqn_baseline_her.py`, and the critic of the learned penalty with `--her`) | 80 % of a batch (`HER_SHARE`), see below |
| Batch size | 128 |
| Learning starts | after 2,000 steps |
| Train frequency | one gradient step every 10 environment steps |
| Target network refresh | every 264 environment steps |
| Gradient clipping | norm 10 |
| Start epsilon | 1.0 |

**Why the learning rate is 0.0003.** Until 2026-12-09 it was 0.00171. With that value the baseline failed on DoorKey
8x8 (seeds 2 and 3) and DoorKey 10x10, and the saved Q-networks of the failed runs show why: every one of the 256
ReLU units of the first hidden layer is inactive for every state. The network's output is then one constant,
$-0.01 / (1 - \gamma)$, the value of walking forever under the step reward of $-0.01$ used then, and no gradient reaches the first layer any more, so it cannot
recover ("dying ReLUs"). Even the successful runs kept only 4 to 9 active units. In local check runs on the fixed
layout, one setting changed at a time (goal rate in the last quarter of training, DoorKey 10x10 seed 1 / 8x8 seed 2
/ 8x8 seed 3):

| Change | Goal rate | Active first-layer units |
|---|---|---|
| none (learning rate 0.00171) | 23% / 0% / 0% | 0 to 2 |
| learning rate 0.0003 | 100% / 100% / 100% | 26 to 81 |
| train frequency 10 → 4 | 100% / 0% / 100% | 0 to 5 |
| replay buffer 30,000 → 100,000 | 24% / 0% / 0% | 0 to 2 |
| $\gamma$ 0.95 → 0.99 | 17% / 0% / 0% | 0 |

With 0.0003 the baseline also reached 100% on DoorKey 10x10 seeds 2 and 3, 8x8 seed 1 and 6x6 seeds 1 and 2, and the
reward-shaped agent on DoorKey 6x6 (seed 1), 8x8 (seeds 1 and 2) and 10x10 (seed 1). Every plot committed before
2026-12-09 was made with 0.00171.

**ELU units, tried on 2026-12-19 and taken out the same day.** With the two hidden layers of 256 units of that date,
ELU (ELU(x) = x above 0 and exp(x) - 1 below, so a unit whose input is negative for every state still has a
gradient) replaced ReLU in `QNetwork`. Local check on the fixed layout, seeds 1 to 3, nothing else changed
(`plots/elu_check_20261219/`). A unit counts as active if its input is above 0 in at least one state of the layout
(192 states on DoorKey 6x6, 432 on 8x8):

| | ReLU | ELU |
|---|---|---|
| Active first-layer units of 256, baseline, DoorKey 6x6 | 132 to 142 | 236 to 241 |
| Active first-layer units of 256, baseline, DoorKey 8x8 | 66 to 95 | 244 to 247 |
| Active second-layer units of 256, baseline, DoorKey 6x6 / 8x8 | 104 to 116 / 82 to 102 | 216 to 240 / 242 to 250 |
| The same first-layer count before any training | 180 to 194 | 180 to 194 |
| Baseline, goal rate in the last quarter, DoorKey 6x6 / 8x8 | 100% / 100% | 99.8 to 99.9% / 100% |
| Baseline, step at which the goal rate first reaches 95%, DoorKey 6x6 | 29k, 36k, 34k | 36k, 75k, 56k |
| Baseline, step at which the goal rate first reaches 95%, DoorKey 8x8 | 61k, 76k, 78k | 67k, 142k, 112k |
| Learned-penalty actor, goal rate in the last quarter, DoorKey 6x6 | 100%, 100%, 100% | 100%, 0%, 31% |

ELU kept almost every unit active (with ReLU training switches off units that were active at the start), but it did
not help learning: the baseline reached the goal later in all six pairs of runs, and the learned-penalty agent
failed on two of three seeds. On seed 2 neither agent had learned the task when the warm-up ended (critic at 23 to
33% goal rate); the first turn of the penalty network took the actor from 58% to 14%, and the penalties ended at 1
for every action. On seed 3 the actor was at 100% until the last turn of the penalty network, which left a penalty
of 0.1 to 0.2 on steps that change the state and none on steps that change nothing. Why that last turn went wrong
is not established, and three seeds are few.

**Settings chosen by the grid size** named in `--env-id` (`parse_args`):

| Grid | Training steps | Epsilon decays over | End epsilon |
|---|---|---|---|
| 6×6 | 200,000 | the first 50% | 0.01 |
| 8×8 | 500,000 | the first 50% | 0.01 |
| 10×10 | 1,000,000 | the first 80% | 0.1 |
| more than 10 cells along a side | 2,000,000 | the first 80% | 0.1 |

The row is chosen by the side of the whole grid (`grid_side_length`): up to 6, 7 to 8, 9 to 10, more. An id without a
size is handled as 6×6. 2,000,000 steps is the length the *No Prior Mask* paper trains its MiniGrid tasks for; it is
not a number that grows with the grid, because the time of a run does (below).

**Shape of the decay.** With $p$ the share of the decay steps elapsed (capped at 1),

$$\epsilon = \epsilon_{\text{end}} + (1 - \epsilon_{\text{end}}) \, (1 - p)^{\,k}$$

with $k =$ `EXPLORATION_POWER` $= 0.5$ in every environment: a square root, which stays above the straight line
($k = 1$) all the way ($\epsilon$ is still 0.7 of the way down at $p = 0.5$ and 0.3 at $p = 0.9$), so the agent
keeps taking many random actions for most of the decay. The goals are found by exploration, not by the half-trained
Q-values. (The DoorKey baseline's loss of the goal once $\epsilon$ fell, first put down to the straight-line decay,
was the learning rate described above.)

**One step of the loop** (`train` in `dqn_common.py`):

1. Compute $\epsilon$ and choose an action epsilon-greedily from $Q_\theta$.
2. Count the (cell, direction, action, stage) visit for the frequency plots.
3. Step the environment and note whether the observation changed.
4. Compute the penalty of the transition, depending on the agent ([section 7](#7-the-agents)).
5. Store the transition in the replay buffer.
6. At the end of an episode, write one row to `episodes.csv` and reset the environment.
7. Every 10 steps, after the first 2,000: sample a batch (with hindsight goals part of it is given another goal, see
   below), build the TD target, take one Adam step on the TD loss
   (`td_update`). The learned-penalty agent runs a second agent, the critic, beside this one: the critic takes its
   own environment step at every step and this TD step on a batch of its own buffer; the actor takes it on the
   shaped reward, or, in the penalty network's turns, the penalty network takes a gradient step instead
   ([section 8.3](#83-the-three-updates)).
8. Every 264 steps: copy $Q_\theta$ into the target network (and the critic into its target copy).
9. Every 1,000 steps: write one row to `metrics.csv`.

**Hindsight experience replay (`--her`; Andrychowicz et al. 2017).** On a large grid nearly every episode ends
without the goal, so every stored reward is 0. Such an episode still shows how to reach every cell the agent
walked to, and the goal is a cell of the observation image, so a stored transition can be redrawn as a transition
towards one of those cells. All of it happens in `ReplayBuffer.sample`, on the copy of the batch; the buffer keeps
every transition once, as it happened. For each transition of a batch, with $c_k$ the agent's cell after step $k$ of
its episode and $T$ the last step of that episode (the newest step, if the episode is still running):

1. Draw a later step $t'$ uniformly from $t, \dots, T$ (the paper's "future" rule); the hindsight goal is
   $g = c_{t'}$. Later steps of the same episode were added after step $t$, so they are still in the buffer.
2. The goal can be drawn if the cell $g$ is empty in $s$, and empty or the agent's in $s'$. That leaves out the cell
   of the key or the door (the goal would erase them), the cell the agent already stands in, and the real goal's own
   cell (the transition that reached the real goal keeps it).
3. With probability 0.8 (`HER_SHARE`: 4 hindsight goals for every real one), and if the goal can be drawn: the real
   goal's cell is drawn empty in $s$ and $s'$, and the goal is drawn in $g$ in $s$, and in $s'$ unless the agent
   stands on it there (an agent on the goal hides it, as in MiniGrid).
4. If $s'$ shows the agent in $g$, the step reached the hindsight goal: the stored reward 0 becomes +1 and
   `terminated` becomes 1. Otherwise both stay.

Every other transition of the batch keeps the real goal. The agent always acts on the real goal, and `episodes.csv`
counts only the real goal. For the bookkeeping the buffer stores, with every transition, the agent's cell in $s'$,
the transition's running number and the number of the last transition of its episode (`end_episode`, called when an
episode ends).

*The universal value function approximator.* HER trains $Q(s, g, a)$: a value function with the goal $g$ among its
inputs, trained on many goals (Schaul et al. 2015; the HER paper concatenates $g$ to the state). Here $g$ already is
part of the input: the goal cell of the image, three numbers at the position of that cell in the flat vector, which
carries the same information as a one-hot vector of the goal's cell appended to the state. The Q-network therefore
keeps its inputs and its size, and a run with hindsight goals differs from one without only in the batches. Without
them the network sees one $g$ in all of training (fixed layout); with them it sees every cell the agent walked to.

*Against Algorithm 1 of the HER paper.* The paper stores, after every episode, each transition once with the real
goal and $k = 4$ more times with the goal of a later step, and then draws uniform minibatches. Here a transition is
stored once and its goal is drawn when the batch is sampled, a hindsight goal with probability $k / (k + 1) = 0.8$.
A minibatch has the same distribution either way; the buffer holds 30,000 real transitions instead of 6,000 and
their copies, and a transition gets a fresh goal every time it is sampled. Measured against a literal implementation
on the same random episodes (DoorKey 8×8 / DoorKey 20×20 / Empty 8×8): share of a minibatch with a hindsight goal in
a free cell 0.654 / 0.782 / 0.695 literal against 0.653 / 0.780 / 0.694 here; share that reaches it 0.0119 / 0.0027 /
0.0247 against 0.0119 / 0.0029 / 0.0254. What differs from the paper:

- The goal is a cell of the image, not a vector concatenated to the state (the paragraph above).
- A hindsight goal that falls on a cell that is not free is not used, and the transition keeps the real goal. In the
  literal algorithm those entries exist; nearly all of them are "the agent already stands on the goal" (10.7 % of a
  minibatch on DoorKey 8×8, 1.5 % on 20×20), a state this environment does not have, because the episode ends at the
  goal.
- The reward is the environment's ($+1$ at the goal, which ends the episode, $0$ otherwise), not the paper's
  example of $-1$ / $0$ without an end.
- Transitions are stored at every step and one gradient step follows every 10 steps, as in the DQN here, instead of
  all gradient steps after the episode. A transition sampled while its episode still runs draws its goal from the
  steps made so far.

*Which buffers.* Only a buffer that holds the original reward gets hindsight goals. For `ddqn_baseline_her.py` (the
baseline with `--her` switched on) that is its replay buffer. For the learned-penalty agent with `--her` it is the
critic's buffer only: the critic is a baseline agent on the original reward, and it is the judge of the actor's
actions. The actor's buffer never gets them, because its stored reward carries the penalty, and the penalty
network's step reads the actor's batch as stored. The reward-shaped agent refuses `--her`. `--her` needs a task that
is "walk to the goal cell": Empty or DoorKey. The share can be set for one run with `--her-share` (used only by the
search workflow, [section 10](#10-github-workflows-and-the-hpc-launcher)); every other run uses `HER_SHARE`.

*Navigation test* (`src/evaluate_goal_navigation.py`). A trained baseline network is tested as $Q(s, g, a)$: the
layout of the run is reset, the real goal is taken away and a goal is put into one free cell (a real `Goal` object,
so the environment ends the episode and pays the reward there), and the agent acts greedily from the start. This is
repeated for every free cell and for the real goal's cell. An episode ends at the goal or as soon as an observation
repeats: the policy is greedy, the environment deterministic and the observation the whole state, so a repeated
observation is a loop without end. In DoorKey the cells right of the door's column are reported separately as
`behind_door`.

Checked against the environment: every relabelled transition of 4,000 to 16,000 sampled ones on DoorKey 6×6, 8×8,
20×20 and Empty 8×8 equals the transition the real environment makes from the same state with its goal moved to that
cell ($s$, $s'$, reward, `terminated`). Without `--her` a run is the same, value for value, as before the option
existed. Measured on random 4,000-step episodes of DoorKey 20×20: 98 % of the drawn cells are free (so about 78 % of a
batch is relabelled), 0.3 to 0.4 % of the relabelled transitions reach their goal (0.7 % on Empty 20×20), which is
about one transition in every second or third batch of 128, and the hindsight goal lies 7 to 10 cells from the agent
on average. On a small grid the agent stays in few cells and far fewer transitions are relabelled (20 to 50 % of a
batch on DoorKey 6×6). `metrics.csv` logs both shares for the last batch (`hindsight_share`, `hindsight_reached`).

**Reproducibility.** `--seed` seeds Python, NumPy, PyTorch and the environment's action sampler. The same seed also
fixes the layout when `--fixed-layout` is set.

**Starting from a trained network (`--load-model`, transfer learning).** `--load-model <run folder>/q_net.pt` loads
the Q-network of a finished run of the same kind of agent before training; the environment must have the same grid
size and action set, or the network's input and output sizes do not fit. Two things then differ from a run from
scratch: the first update comes at step 10 instead of 2,000 (no steps are collected first), and epsilon starts at 0.3
instead of 1.0 and decays over the same steps to the same end value. The optimizer and the replay buffer start
empty. The learned-penalty agent also loads `critic_net.pt` and `penalty_net.pt` from the same folder
([section 8.2](#82-the-schedule)).

---

## 7. The agents

All DQN agents share the loop above. An entry script only chooses the TD target and the penalty type.

| Script | TD target | Penalty |
|---|---|---|
| `random_agent.py` | – | – (uniformly random actions; the performance floor) |
| `dqn_vanilla.py` | standard DQN | none |
| `ddqn_baseline.py` | Double DQN | none |
| `ddqn_baseline_her.py` | Double DQN | none; part of every replay batch is given a hindsight goal ([section 6](#6-the-q-network-and-the-training-loop)) |
| `ddqn_reward_shaping.py` | Double DQN | `PENALTY` $= -1$ added to the reward whenever the observation did not change |
| `ddqn_learned_penalty.py` | Double DQN | a penalty between 0 and $-1$ that a network decides for every transition $(s, s')$, added to the reward of the actor; a second agent, the critic, learns the original reward in its own copy of the environment ([section 8](#8-the-learned-penalty)) |

**Two returns are logged for every episode.**

- `episodic_return`: the sum of the original reward only. Agents are compared on this.
- `shaped_episodic_return`: the sum of original reward plus penalty, which is what the agent is trained on. It
  equals `episodic_return` for the agents without a penalty.

**The manual ("stuck") penalty.** `ddqn_reward_shaping.py` compares the observation before and after the step. If
they are identical, the action had no effect, and $-1$ is added to the stored reward. It needs no knowledge of the
environment, but it can only detect transitions that change nothing at all.

---

## 8. The learned penalty

`ddqn_learned_penalty.py` replaces the fixed rule of the manual penalty by a network that decides the **size** of
the penalty of every transition. Two agents run side by side, each in its own copy of the environment, with a
penalty network between them:

| Network | Environment and replay buffer | Trained on | Role |
|---|---|---|---|
| critic $Q^c$ | its own: it chooses its own epsilon-greedy actions | the **original** reward, exactly as the baseline | judges the actor's steps; never sees a penalty or a transition of the actor, so neither can damage it |
| penalty network $q_\eta$ | the states of batches of the actor's buffer | the critic's value of the actions the actor takes under its penalties | gives every transition a score; the penalty of the action is $-1$ times that score (two more terms of the loss keep the scores in $[0, 1]$ and at 1 where the action changed nothing) |
| actor $Q_\theta$ | its own; the buffer stores the shaped reward and is emptied when the penalties change | the shaped reward $r + \text{penalty}(s, s')$ | the agent that is evaluated, $a = \arg\max_a Q_\theta(s, a)$: the reward-shaped agent with the network's penalty in place of the fixed rule |

The critic is the baseline agent trained in parallel: one run of this agent takes two environment steps per
timestep, one in each copy. The actor never receives the critic's weights and never bootstraps from it; the only
thing that passes from the critic to the rest is the value it gives to the actor's choices.

(Until 2026-12-09 the penalty network was trained by a policy gradient weighted by the critic's advantage of the
step the actor took, $-A \log \pi_\eta(a \mid s)$ with $A = r + \gamma V^c(s') - V^c(s)$. In every run it ended with
one value for all transitions: 1.00 in most runs, which is a step cost, and 0.00 in the others. $A \le 0$ pushed the
transition taken towards more penalty only, and nothing in the loss held the common level of the penalties.)

(Three earlier designs of the agent are replaced by this one. A critic that learned from the actor's transitions, with the actor
restarting from the critic's weights at each of its turns, failed when the actor lost the goal: the critic lost its
data with it. A filter, $\arg\max_a [Q(s, a) - \rho(s, s'_a)]$ on a Q-network
trained on the original reward, collapsed at the end of the epsilon decay: the TD target bootstrapped on the action
the filter held back, which was never executed. A single Q-network trained on the shaped reward from the first goal
on failed because the penalty network's first updates ran against an untrained Q-network: every step then looked
worse than expected, all penalties rose together, and the $-1$ rewards corrupted the only Q-network there was.)

The code is in [`src/dqn_common.py`](src/dqn_common.py): the classes `TransitionPenaltyNetwork` and
`TransitionTable`, the functions `penalties_of_transitions` and `td_update`, and the learned-penalty branches of
`train`.

### 8.1 The penalty network and the transition table

**The penalty network** (`TransitionPenaltyNetwork`) reads a transition and gives it one number, a score
$z_\eta(s, s')$ (any real number):

```
z  = ReLU(LayerNorm(Linear(64)(s)))        the latent of s  (s: 112 / 196 / 304 values)
z' = ReLU(LayerNorm(Linear(64)(s')))       the latent of s', from the SAME first layer
[ z, z', z - z', z' - z, one-hot a ] (4 x 64, plus the number of actions) -> Linear(256) -> LayerNorm -> ReLU -> Linear(1) = score
```

- The two observation vectors of [section 5.1](#51-observation-vector-input-of-the-q-network) go through the same
  first layer of 64 units, as in the Q-network ([section 6](#6-the-q-network-and-the-training-loop)), and the next
  layer reads the two latents and their difference both ways. The difference parts are all zeros exactly when the
  action changed nothing ($s = s'$ gives $z = z'$), which is what the manual penalty tests for; the two latents let
  the network rate the same change differently depending on where it happens. (Until 2026-12-19 the network read
  $[s, s', s - s', s' - s]$ directly, with two hidden layers of 256 units and no skip connection.)
- The action that made the transition is a further input, as a one-hot vector (`scores_of_all_actions`). $s'$
  already follows from $s$ and the action here, so the action is new information only where several actions lead to
  the same $s'$ (the actions that change nothing): without it those always get the same score.
- The network has one output: it rates one (transition, action) pair at a time, it does not choose.
- Every layer is followed by layer normalisation (`nn.LayerNorm`, before the ReLU), which the Q-networks have only
  in the extra layer of the large grids: for each input on its own, the values of the layer are shifted and scaled
  to mean 0 and standard deviation 1, then a learned scale and shift per unit. It was added on 2026-12-18 to keep
  the scores small (results below, measured with the layers of that date).
- **No skip connection.** A second hidden layer whose output was added to its input was in the network on
  2026-12-20 (on 2026-12-19 only on grids with a side above 10) and was taken out on 2026-12-21, on every grid
  size: the actor and the scores were the same with it (results below). A sigmoid came after the output layer
  then, so no skip connection went around it: where a score is far from 0 the slope of the sigmoid,
  $\sigma(z)(1 - \sigma(z))$, is close to 0 and multiplies the whole gradient of that score.
- The layers below the output start as the Q-network's do. The output layer starts with zero weights and the bias
  `PENALTY_INITIAL_SCORE` $= 0.12$, so all scores are equal at first.

**From scores to penalties** (`penalties_of_all_actions`; since 2026-12-22). The score of an action is its penalty
size, and the penalty is `PENALTY` $= -1$ times it. No sigmoid follows the output layer:

$$q_\eta(s, a) = z_\eta(s, s'_a), \qquad \text{penalty}_\eta(s, s'_a) = -\,q_\eta(s, a)$$

An action never taken in the state (its $s'_a$ is not in the transition table below) has penalty 0.

- **The range is set by the loss, not by the network.** A term of the penalty network's loss
  ([8.3](#83-the-three-updates)) grows with the square of how far a score lies outside $[0, 1]$. Nothing clamps
  the penalty itself, so it can leave $[-1, 0]$ by as much as that term allows.
- **Each action on its own.** The sizes of a state are not tied to each other and need not add up to anything:
  all of them can be near 0 (no action of that state is penalised), or all near 1.
- **The start.** Every score starts at `PENALTY_INITIAL_SCORE` $= 0.12$ (the bias of the output layer, whose
  weights start at zero): a small step cost, the same for every action, which does not change which action is
  best. It is the size every penalty started at under the sigmoid, $\sigma(-2)$.
- **The level.** The objective of [8.3](#83-the-three-updates) only sees the differences between the penalties of
  a state; the bound term and the revision term there are what hold their level.

(From 2026-12-17 to 2026-12-21 a sigmoid turned each score into the size, $q = \sigma(z) \in (0, 1)$, every score
started at $-2$, and the loss was the critic's value alone. The local runs below, up to the pre-training, were
made with it; where they say "size" they mean $\sigma(z)$.)

The penalty of a step depends on its own score alone; $s'_a$ of the other known actions is still looked up when
the step is stored, for the snapshot plot.

**First local runs, still without layer normalisation** (DoorKey 6x6, fixed layout, seeds 1 to 3, 200,000 steps,
2026-12-18; figure, table and scripts in `plots/sigmoid_penalty_6x6_20261218/`):

- The scores saturate (they end between about $-49$ and $+48$): 90 to 96% of the sizes are below 0.01 or above
  0.99, so the penalty is in effect a 0 / 1 switch per action.
- It frees the critic's best action of a state (mean size 0.13 to 0.14) and penalises the others (0.80 to 0.92),
  which is what the gradient of [8.3](#83-the-three-updates) asks for.
- Mean size per action: left 0.53, right 0.61, forward 0.70, pickup 0.88, toggle 0.89 (under the softmax 0.39,
  0.31, 0.20, 0.07, 0.03). Transitions that change nothing: 0.83 to 0.96 (softmax 0.05); `pickup` where it takes
  the key: 0.00.
- Seeds 1 and 2 reach the goal in every episode of the last quarter, with 13.2 and 16.5 steps per episode
  (baseline 13.2 and 15.2; softmax 14.4 and 19.2).
- Seed 3 fails. In the state after the key is picked up the network ends with the critic's best action
  (`forward`) fully penalised and `pickup` and `toggle`, which change nothing there, free; the actor repeats
  `pickup` to the end (goal rate 0 from step 120,000). The turns that followed, up to step 150,000, did not
  correct it, which fits a saturated sigmoid (size 1.000) that passes almost no gradient to that score.

**A sampled mask on top of the sizes** (tried on 2026-12-18 and taken out the same day; same setting and seeds;
figure, table and scripts in `plots/sigmoid_mask_6x6_20261218/`). The aim was that not every action of a state is
penalised at once. A softmax of the sizes over the actions of the state, with temperature $T = 0.5$, gave each
action its probability of being the one action of the state that is penalised at a step:

$$m_\eta(a \mid s) = \frac{\exp\big(q_\eta(s, a) / T\big)}{\sum_b \exp\big(q_\eta(s, b) / T\big)}$$

At every step of the actor one action was drawn from it, and the step got the penalty of the action taken only if
that was the drawn one. Averaged over the draw, action $a$ carried the mean penalty
$-\,m_\eta(a \mid s)\, q_\eta(s, a)$, which stood in place of the penalty in the objective of
[8.3](#83-the-three-updates); the mean penalties of a state add up to at most $-1$. The baseline on these seeds takes 13.2, 15.2 and 14.2 steps per episode, with
0.8% of its steps changing nothing.

| Last quarter of training, seeds 1 / 2 / 3 | sigmoid alone | mask over the sizes | mask over the raw scores (first version) |
|---|---|---|---|
| episodes that reach the goal | 1.000 / 1.000 / 0.000 | 0.999 / 0.995 / 0.996 | 0.998 / 0.976 / 0.997 |
| steps per episode | 13.2 / 16.5 / 360 | 16.6 / 22.1 / 21.9 | 17.7 / 34.0 / 21.6 |
| share of steps that change nothing | 0.005 / 0.086 / 0.975 | 0.189 / 0.299 / 0.343 | 0.260 / 0.559 / 0.345 |
| largest mask probability of a state, mean | no mask | 0.47 / 0.44 / 0.53 | 0.90 / 0.90 / 0.90 |
| states with one action drawn at more than 99% of the steps | no mask | 0 / 0 / 0 | 0.47 / 0.51 / 0.51 |
| size of the critic's best action, of the other actions | 0.13, 0.92 / 0.13, 0.88 / 0.14, 0.80 | 0.02, 0.48 / 0.01, 0.22 / 0.03, 0.40 | 0.99, 1.00 / 0.99, 1.00 / 0.99, 1.00 |
| mean penalty of the critic's best action, of the other actions | 0.13, 0.92 / 0.13, 0.88 / 0.14, 0.80 | 0.005, 0.18 / 0.006, 0.11 / 0.007, 0.18 | 0.004, 0.25 / 0.007, 0.25 / 0.006, 0.25 |
| mean penalty of a transition that changes nothing | 0.96 / 0.92 / 0.83 | 0.08 / 0.02 / 0.05 | 0.06 / 0.10 / 0.05 |

- **The stand-still failure is gone on these seeds.** All three seeds reach the goal with both versions of the mask,
  and the final greedy policy with the mask over the sizes takes the critic's path (13, 15, 14 steps).
- **The mask over the sizes stays random; the mask over the raw scores does not.** Over the raw scores (which grew to
  between 19 and 31) one action was drawn at more than 99% of the steps in half of the states, every size went
  to 1, and the softmax alone decided the penalty: the rule of 2026-12-17 again. That version was replaced by the
  softmax over the sizes before any GitHub run.
- **The penalties are smaller and their order turns round.** Mean penalty per step with the mask over the sizes:
  left 0.21, right 0.21, forward 0.14, pickup 0.04, toggle 0.04 (sigmoid alone: 0.53, 0.61, 0.70, 0.88, 0.89). A
  transition that changes nothing carries 0.02 to 0.08, less than one that changes something (0.15 to 0.24).
  The mask caps the mean penalties of a state at a sum of 1 (they sum to 0.45 to 0.74 here, against 3.4 to 3.8
  under the sigmoid alone), and the loss spends that sum on the actions the critic values least, which are the
  wrong turns and moves: the critic values an action that changes nothing at $\gamma V(s)$, only a little below
  its best action. (This reading is not tested on its own.)
- **The sizes still saturate.** 95% of them are below 0.01 or above 0.99 and the scores end between $-46$ and
  $+35$, so a wrong entry would still get almost no gradient. What the mask changes is its cost: an action of
  size 1 is drawn at no more than 65% of the steps (when every other size of the state is 0), and at 20% when
  all five sizes are 1.
- **While it trains, the actor is slower than the baseline** on every seed (16.6 to 22.1 steps per episode against
  13.2 to 15.2), with 19 to 34% of its steps changing nothing, in every block of 10,000 steps of the second half.

**Layer normalisation in the penalty network** (2026-12-18; DoorKey 6x6 and Empty-Random 6x6, fixed layout, seeds 1
to 3, 200,000 steps; figure, tables and scripts in `plots/layer_norm_6x6_20261218/`). It was added against the
saturation above: the slope of the sigmoid at a score $z$ is $\sigma(z)\,(1 - \sigma(z)) \approx e^{-|z|}$, about
$5 \cdot 10^{-22}$ at $|z| = 49$, and every gradient that reaches the score is multiplied by it. Two rules were run
with it: the sigmoid alone, which is the rule in the code, and the sigmoid with the mask above.

| DoorKey 6x6, last quarter, seeds 1 / 2 / 3 | sigmoid alone | sigmoid alone + layer norm (in the code) | sigmoid + mask | sigmoid + mask + layer norm |
|---|---|---|---|---|
| episodes that reach the goal | 1.000 / 1.000 / 0.000 | 1.000 / 1.000 / 1.000 | 0.999 / 0.995 / 0.996 | 0.998 / 0.985 / 0.999 |
| steps per episode (baseline 13.2 / 15.2 / 14.2) | 13.2 / 16.5 / 360 | 13.2 / 15.5 / 14.2 | 16.6 / 22.1 / 21.9 | 17.4 / 30.4 / 18.5 |
| share of steps that change nothing | 0.005 / 0.086 / 0.975 | 0.004 / 0.022 / 0.007 | 0.189 / 0.299 / 0.343 | 0.246 / 0.488 / 0.235 |
| scores, lowest and highest over the seeds | $-49$, $+48$ | $-13$, $+12$ | $-46$, $+35$ | $-13$, $+13$ |
| sizes below 0.01 or above 0.99 | 0.958 / 0.903 / 0.932 | 0.997 / 0.964 / 0.995 | 0.958 / 0.954 / 0.953 | 0.987 / 0.936 / 0.982 |
| mean penalty of a transition that changes nothing | 0.96 / 0.92 / 0.83 | 0.98 / 0.97 / 0.93 | 0.08 / 0.02 / 0.05 | 0.05 / 0.02 / 0.05 |
| final greedy policy: steps to the goal | 13 / 15 / never | 13 / 15 / 14 | 13 / 15 / 14 | 13 / never / 14 |

| Empty-Random 6x6, last quarter, seeds 1 / 2 / 3 | baseline | sigmoid alone + layer norm (in the code) | sigmoid + mask + layer norm |
|---|---|---|---|
| episodes that reach the goal | | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 0.999 |
| steps per episode | 5.1 / 3.1 / 7.1 | 5.1 / 3.0 / 7.1 | 5.2 / 3.0 / 7.3 |
| share of steps that change nothing | 0.001 / 0.008 / 0.002 | 0.001 / 0.001 / 0.000 | 0.021 / 0.003 / 0.027 |
| mean penalty of a transition that changes nothing | | 1.00 / 0.79 / 1.00 | 0.31 / 0.31 / 0.31 |

- **The scores are smaller, the sizes still saturate.** With layer normalisation the scores end within $\pm 13$
  instead of $\pm 49$, so the slope of the sigmoid is about $2 \cdot 10^{-6}$ instead of $5 \cdot 10^{-22}$. The
  sizes are still below 0.01 or above 0.99 in 94 to 100% of the entries: layer normalisation fixes the scale of the
  hidden values, but the output layer's weights still grow until the gradient is gone.
- **The sigmoid alone with layer normalisation is the best version of these runs, and the rule in the code.** No seed stands still, the
  actor is as fast as the baseline on DoorKey and Empty, and the penalty is a 0 / 1 picture of the critic's greedy
  policy: the critic's best action of a state has a mean size of 0.03 to 0.13, the other actions 0.88 to 0.92
  (DoorKey). Three seeds do not show that the failure of seed 3 cannot come back.
- **With the mask, layer normalisation does not help.** The DoorKey actor stays slower than the baseline on every
  seed, and the final greedy policy of seed 2 turns left and right for ever in one state after the key is picked
  up, where neither turn carries a penalty. On Empty the masked agent matches the baseline. The mask was taken out
  for that reason.
- **MinAtar** has the same network change (layer normalisation after the convolution and after the linear layer).
  It was not trained in this form: the last MinAtar run, with the mask, was stopped at step 18,500 of 24,000 after
  every phase of the schedule had started, without an error, and the network was checked on a made-up batch.

**Second hidden layer with a skip connection in the penalty network** (tried on 2026-12-20 and taken out the next
day; DoorKey 6x6 and Empty-Random 6x6, fixed layout, seeds 1 to 3, 200,000 steps, no pre-training; table, scripts
and the network figures of the DoorKey runs in `plots/penalty_skip_check_20261220/`). The three columns are the
three penalty networks the code has had since the layer normalisation; the Q-networks of the first column are the
two layers of 256 units, of the other two the 64-unit latent
([section 6](#6-the-q-network-and-the-training-loop)).

| DoorKey 6x6, seeds 1 / 2 / 3 | two layers of 256 on $[s, s', s - s', s' - s]$ (until 2026-12-19) | latents, one hidden layer (the network in the code) | latents, second hidden layer with skip connection (2026-12-20) |
|---|---|---|---|
| episodes that reach the goal, last quarter | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 0.999 | 1.000 / 1.000 / 1.000 |
| steps per episode, last quarter | 13.2 / 15.5 / 14.2 | 13.2 / 16.1 / 14.4 | 13.2 / 16.3 / 14.3 |
| lowest goal rate (last 100 episodes) after the warm-up | 1.00 / 0.93 / 0.95 | 0.98 / 0.93 / 0.93 | 0.89 / 0.91 / 0.91 |
| logged penalty size of the actor's steps that change nothing, last quarter | 0.99 / 0.42 / 0.76 | 1.00 / 0.08 / 0.93 | 0.69 / 0.11 / 0.65 |
| logged penalty size of its steps that change the state, last quarter | 0.004 / 0.005 / 0.003 | 0.004 / 0.003 / 0.080 | 0.004 / 0.003 / 0.004 |
| final scores, lowest and highest over the seeds | $-13$, $+12$ | $-16$, $+13$ | $-18$, $+14$ |
| final sizes below 0.01 or above 0.99 (all pairs of the transition table) | 0.997 / 0.964 / 0.995 | 0.993 / 0.989 / 0.920 | 0.988 / 0.999 / 0.991 |

On Empty-Random 6x6 the network with the skip connection gives 1.000 / 1.000 / 1.000 with 5.1 / 3.0 / 7.1 steps per
episode (the baseline's lengths), a logged size of 1.00 on the steps that change nothing and 0.005 to 0.007 on the
others; its scores end between $-16$ and $+13$, with every size below 0.01 or above 0.99.

- **The actor is the same with and without the skip connection**: every seed reaches the goal, and the episode
  lengths differ by at most 0.2 steps. The logged penalty sizes differ between the versions by no more than they
  differ between the seeds of one version.
- **The scores saturate as before** (99 to 100% of the sizes below 0.01 or above 0.99). The skip connection gives
  the gradient a second way through the hidden layers, but the slope of the sigmoid multiplies the gradient of a
  score before it reaches either way. Nothing in the network or the loss limits the size of a score.

**Supervised pre-training of the penalty network** ([8.2](#82-the-schedule); 2026-12-21; DoorKey 6x6 and
Empty-Random 6x6, fixed layout, seeds 1 to 3, 200,000 steps, no skip connection; table, scripts, the
penalty-network figures of the DoorKey runs and the failed seed step by step in
`plots/penalty_pretrain_check_20261221/`). The first column is the same network without the pre-training, the
middle column of the table above.

| DoorKey 6x6, seeds 1 / 2 / 3 | no pre-training | pre-trained (in the code) |
|---|---|---|
| episodes that reach the goal, last quarter | 1.000 / 1.000 / 0.999 | 1.000 / **0.000** / 0.999 |
| steps per episode, last quarter | 13.2 / 16.1 / 14.4 | 13.2 / 360 / 14.8 |
| share of the actor's steps that change nothing, last quarter | 0.006 / 0.058 / 0.011 | 0.004 / 0.954 / 0.046 |
| logged penalty size of the actor's steps that change nothing, last quarter | 1.00 / 0.08 / 0.93 | 0.98 / 0.005 / 0.075 |
| logged penalty size of its steps that change the state, last quarter | 0.004 / 0.003 / 0.080 | 0.004 / 0.284 / 0.004 |
| pairs on the side of their label right after the pre-training | | 1.000 / 1.000 / 1.000 |
| scores beyond $\pm 4.6$ right after the pre-training | | 0.40 / 0.40 / 0.41 |
| pairs whose size crossed 0.5 between the pre-training and the end | | 0.31 / 0.35 / 0.33 |
| mean change of a score between the pre-training and the end | | 5.1 / 4.9 / 5.2 |
| final scores, lowest and highest over the seeds | $-16$, $+13$ | $-9$, $+6$ |
| final sizes below 0.01 or above 0.99 | 0.993 / 0.989 / 0.920 | 0.945 / 0.847 / 0.921 |
| active units of the penalty network at the end: latent, hidden layer | | 61, 256 / 60, 256 / 61, 256 (of 64, of 256) |

On Empty-Random 6x6 the pre-trained agent gives 1.000 / 1.000 / 1.000 with 5.1 / 3.0 / 7.1 steps per episode, as
before. Only 14 of its 180 pairs change nothing; 91% of the scores are beyond $\pm 4.6$ right after the
pre-training, and 54 to 58% of the pairs cross 0.5 afterwards.

- **The pre-training does what it is asked.** After the 200 steps every pair of the table is on the side of its
  label: sizes of 0.94 to 0.96 on the actions that change nothing and 0.00 to 0.06 on the others (seed 2, along the
  path to the goal).
- **The turns then overwrite it.** The scores move by 5 on average and a third of the pairs change side. The final
  network is again the 0 / 1 picture of the critic's greedy policy of the earlier versions: the critic's best
  action of a state is free and most of the others are penalised, moves included (mean final size of the pairs
  that change the state: 0.59 to 0.60).
- **No vanishing gradient in the penalty network.** Its units are active (60 or 61 of the 64 latent units, all 256
  hidden units: the layer normalisation centres the input of every ReLU), and the scores moved after the
  pre-training although 40% of them started beyond $\pm 4.6$. The saturation is where the turns end (85 to 95% of
  the sizes), not something that stops them.
- **Seed 2 fails, by the stand-still failure of 2026-12-18.** From step 100,000 on the actor reaches the goal in no
  episode. In the state where it stops (cell (2, 2), facing up, carrying the key) the critic's best action is
  `right` (critic value 0.73). `pickup` and `toggle` change nothing there, and the critic values them at 0.71,
  above the two wrong moves (0.66 and 0.59). The turns took the size of `pickup` and `toggle` from 0.95 to 0.00 and
  put 1.00 on the two wrong moves. The actor's own values there are $-0.01$ for `toggle` and $-0.95$ for `right`,
  and it repeats `toggle`. The objective of [8.3](#83-the-three-updates) orders the actions of a state by the
  critic's values, and for the critic an action that changes nothing is worth $\gamma V(s)$, more than a move in
  the wrong direction. The pre-trained rule is not part of that objective, so nothing keeps it.
- **What three seeds show.** Without the pre-training the same seed already had almost free steps that change
  nothing (size 0.08) but reached the goal. The runs do not show whether the pre-training makes the failure more
  likely; they show that it does not prevent it.

**No sigmoid, with the bound term and the revision term** ([8.3](#83-the-three-updates); 2026-12-22; the same
setting and seeds; tables, scripts and figures in `plots/penalty_bound_revision_20261222/`). The first column is
the pre-trained network with the sigmoid, the second column of the table above. Scores and sizes are the same
number in the new version.

| DoorKey 6x6, seeds 1 / 2 / 3 | sigmoid, pre-trained (2026-12-21) | no sigmoid, bound and revision terms (in the code) |
|---|---|---|
| episodes that reach the goal, last quarter | 1.000 / **0.000** / 0.999 | 1.000 / 1.000 / 1.000 |
| steps per episode, last quarter | 13.2 / 360 / 14.8 | 13.2 / 15.2 / 14.2 |
| share of the actor's steps that change nothing, last quarter | 0.004 / 0.954 / 0.046 | 0.004 / 0.008 / 0.007 |
| logged penalty size of the actor's steps that change nothing, last quarter | 0.98 / 0.005 / 0.075 | 1.000 / 1.002 / 1.001 |
| logged penalty size of its steps that change the state, last quarter | 0.004 / 0.284 / 0.004 | $-0.034$ / $-0.024$ / $-0.026$ |
| mean score right after the pre-training: pairs that change nothing, the others | | 0.98, $-0.01$ / 0.98, $-0.01$ / 1.00, 0.01 |
| final score of the pairs that change nothing: mean, lowest | | 1.00, 0.98 / 1.00, 1.00 / 1.00, 0.99 |
| final score of the pairs that change the state: mean, share above 0.5 | 0.59 to 0.60 (size) | 0.53, 0.53 / 0.51, 0.50 / 0.52, 0.51 |
| final scores, lowest and highest over the seeds | $-9$, $+6$ | $-0.12$, $+1.05$ |
| final scores outside $[0, 1]$ by more than 0.05 | | 0.018 / 0.011 / 0.007 |
| mean change of a score between the pre-training and the end | 5.1 / 4.9 / 5.2 | 0.30 / 0.29 / 0.29 |
| states in which the critic's best action is free (score below 0.5), and is the only free one | | 0.97, 0.78 / 0.95, 0.65 / 0.97, 0.66 |
| free actions among the pairs that change nothing | | 0 of 292 / 0 of 359 / 0 of 360 |

On Empty-Random 6x6 the agent gives 1.000 / 1.000 / 1.000 with 5.1 / 3.0 / 7.1 steps per episode, as before; its
pairs that change nothing end at 1.00 and those that change the state at 0.60 to 0.62 on average. A second check
with 100,000 steps on DoorKey 6x6 had the baseline beside it (`baseline_100000_steps.txt`): goal rate 1.000 / 0.994
/ 1.000 with 13.2 / 17.6 / 14.2 steps per episode, against 1.000 / 1.000 / 1.000 with 13.1 / 15.3 / 14.2 for the
baseline; on seed 2 the actor still made 4.5% of its steps without changing the state (baseline 1.0%).

- **The revision term keeps the pre-trained rule.** No stored pair that changes nothing ends below 0.98, and the
  actor's own steps that change nothing are logged at 1.00 from the first penalty turn to the end. With the
  sigmoid the turns had taken such pairs to 0.00.
- **The bound term keeps the range.** The scores end between $-0.12$ and $1.05$, and 1 to 2% of the pairs lie
  outside $[0, 1]$ by more than 0.05. A score outside is where the pull of the bound term equals that of $V$: the
  steps the actor takes end at about $-0.03$, a bonus of 0.03 per step.
- **The turns still draw the critic's greedy policy with the pairs that change the state.** These split into two
  groups, near 0 and near 1 (the score panel of the penalty-network figures): in 95 to 97% of the states the
  critic's best action is free, and in 65 to 78% it is the only free action, although 2.6 actions per state change
  it. A move the critic values below the actor's average choice is pushed up until the bound term stops it at 1.
  The new terms do not change this; they change what happens to the actions that change nothing.
- **Seed 2 reaches the goal.** Its failure of 2026-12-21 needed `pickup` and `toggle` freed in a state where they
  change nothing, which the revision term now prevents for every stored pair. Three seeds on one layout do not
  show that no other failure is left.

Two rules that tie the actions of a state together came before the sigmoid:

- Until 2026-12-17 the scores were rescaled, the smallest of a state to size 0 and the largest to 1:
  $q_\eta(s, a) = \big(z_a - \min_b z_b\big) / \big(\max_b z_b - \min_b z_b + 10^{-6}\big)$. That rule fixed one free
  and one fully penalised action in every state, also where no action deserves a penalty, and it used only the
  order of the scores, which stayed almost equal inside a state.
- On 2026-12-17 a softmax over the $k$ known actions of the state's $n$ was tried:
  $q_\eta(s, a) = \frac{k}{n} \exp(z_a) / \sum_b \exp(z_b)$, so the sizes of a state sum to 1. In local runs on
  DoorKey 6x6 (3 seeds) it put the penalty on the turn and forward actions the critic values least (mean size
  0.20 to 0.39 per action) and almost none on `pickup` and `toggle` (0.03 to 0.07).

The sigmoid replaced the softmax the same day. It is the rule of 2026-12-09 again, from before the regularisation
terms and the rescaling, now with the action as an input. On 2026-12-18 it got layer normalisation; the mask tried that day was taken out again. MinAtar changed each time
([9.3](#93-the-learned-penalty-on-minatar)).

**The transition table** (`TransitionTable`) serves the training of the penalty network
([8.3](#83-the-three-updates)), which needs the state $s'_a$ every action $a$ leads to from $s$. It remembers what
every action did in every state either agent visited: after every step of the actor and of the critic, the pair
(observation of $s$, $a$) is mapped to the observation of $s'$. MiniGrid is deterministic, so a transition seen once
is known for good. An action neither agent has taken in a state has no entry; its penalty is then taken as 0. It is
saved as `transition_table.npz`, so that the plots can draw the penalty of every transition the two agents made.

### 8.2 The schedule

With $T$ the total timesteps:

| Steps | What trains | Penalty in the actor's reward |
|---|---|---|
| $0$ to `PENALTY_START_FRACTION` $\cdot T$ (0.25) | the critic and the actor (the **warm-up**) | none: the actor learns the original reward |
| at `PENALTY_START_FRACTION` $\cdot T$, once | the penalty network: `PENALTY_PRETRAIN_UPDATES` (200) supervised steps (the **pre-training**) | |
| to `PENALTY_END_FRACTION` $\cdot T$ (0.75) | the critic, and in **turns** of `PENALTY_TURN_STEPS` (5,000) steps the penalty network, then the actor, then the penalty network, ... | the snapshot $\eta^-$ of the penalty network |
| to $T$ | the critic and the actor | the last snapshot |

Both agents act in their own environment at every step of every phase, with the same epsilon schedule.

- **Warm-up.** The penalty network's first feedback comes from a critic that already tells actions apart, and the
  actor it first steers has learned the task without a penalty.
- **Pre-training** (since 2026-12-21). When the warm-up ends, before its first turn, the penalty network takes
  `PENALTY_PRETRAIN_UPDATES` $= 200$ supervised gradient steps. The data are the (state, action) pairs of the
  transition table, so every pair the two agents made in the warm-up, in batches of 128. The label is the rule of
  the reward-shaped agent, $y = 1$ where the action changed nothing ($s' = s$) and $y = 0$ where it changed the
  state, and the loss is the squared difference between the score and the label (since 2026-12-22; with the
  sigmoid it was the binary cross-entropy between $\sigma(z_\eta)$ and $y$):

  $$L_{\text{pre}} = (z_\eta - y)^2$$

  The turns then start from the manual penalty instead of from equal penalties and change it from there. The
  network is saved at that moment as `penalty_net_pretrained.pt`. With `--load-model` there is no pre-training.
  (With the sigmoid the labels 0 and 1 were never reached, so more steps only pushed the scores further from 0:
  in a test on saved transition tables, DoorKey 6x6 and 20x20 and Empty-Random 6x6, 98 to 100% of the pairs were
  on the right side of size 0.5 after 200 steps, with about 40% of the DoorKey scores beyond $\pm 4.6$, where the
  slope of the sigmoid is below 0.01. The squared difference has its minimum at the label itself.)
- **Start of an actor turn.** The penalties the actor will learn are fixed as a snapshot $\eta^-$ of the penalty
  network, and the actor's replay buffer is **emptied**: every transition in it was stored with the previous
  penalties. The actor keeps its weights, its target network and its optimizer, and takes its first update of the
  turn once the buffer holds one batch (128 transitions) again. Until the next actor turn the buffer holds at most
  the steps of this turn and of the penalty turn after it (10,000), and after the turns it fills up to its
  capacity.
- **Frozen during the other's turn.** In a penalty turn the actor does not train (it keeps acting and filling its
  buffer); in an actor turn the penalty network does not train.
- The critic takes one TD step at every training step of every phase.
- **Transfer learning (`--load-model`).** Actor, critic and penalty network start from those of the source run. The
  first row of the table then changes: in the warm-up the actor's reward carries the penalties of the **loaded**
  penalty network, unchanged (the snapshot $\eta^-$ is the loaded network), so the first quarter of training shows
  what the source's penalties are worth on the new layout before anything is retrained. The transition table starts
  empty, so a state's penalties appear as its actions are tried. From the first turn on the penalty network is
  trained on the new environment, against a critic that has by then had the warm-up to adapt.

### 8.3 The three updates

Every 10 environment steps, on batches of 128 transitions. There are **two replay buffers** of the same size: the
critic's holds the critic's own transitions with the original reward $r$; the actor's holds the actor's own with the
shaped reward $r + \text{penalty}_{\eta^-}(s, s')$.

**Critic** (every phase), the Double DQN step of the baseline, on a batch of the critic's buffer:

$$y^c = r + \gamma \, Q^c_{\text{target}}\big(s', \arg\max_a Q^c(s', a)\big) (1 - \text{terminated})$$

**Actor** (the warm-up and its turns), the same step on the shaped reward, on a batch of the actor's buffer:

$$y = r + \text{penalty}_{\eta^-}(s, s') + \gamma \, Q_{\theta^-}\big(s', \arg\max_a Q_\theta(s', a)\big) (1 - \text{terminated})$$

$Q_\theta$ and $Q_{\theta^-}$ are the actor's own network and target network: the future reward it bootstraps from
is the shaped one, and the critic takes no part in this target. This is the update of the reward-shaped agent; the
only difference is where the penalty comes from. The shaped reward is stored with the transition when it is made,
with the penalty of the snapshot $\eta^-$ then in force (0 in the warm-up), and the buffer is emptied whenever the
snapshot changes, so every batch carries the current penalties and no older ones. Through the bootstrapping, a penalised transition lowers not only its own Q-value
but also the values of the states that lead to it.

**Penalty network** (its turns), on the states $s$ of a batch of the actor's buffer. The idea in one line: the
network gives new penalties, the actor acts by the argmax of its Q-values under them, and the critic's value of the
action it then takes is what the network maximises. In three steps:

1. *The actor's Q-values under the new penalties.* The actor was trained on rewards that held the old penalty
   $\text{penalty}_{\eta^-}$, so $Q_\theta(s, a)$ already contains $\text{penalty}_{\eta^-}(s, s'_a)$ for its first
   step. That one is taken out and the new one put in (without the subtraction the penalty of the step would be
   counted twice):

   $$\tilde{Q}_\eta(s, a) = Q_\theta(s, a) - \text{penalty}_{\eta^-}(s, s'_a) + \text{penalty}_\eta(s, s'_a)$$

   Both penalties are the mean penalties $-m q$ of [8.1](#81-the-penalty-network-and-the-transition-table).
   $s'_a$ comes from the transition table (an unknown $s'_a$ has penalty 0 in both terms). When a turn starts
   $\eta = \eta^-$ and $\tilde{Q}_\eta = Q_\theta$: the starting point is the actor as it is.
2. *The action the actor takes.* It is $\arg\max_a \tilde{Q}_\eta(s, a)$, which has no gradient; its soft version
   stands in for it, the probability of each action being the one taken:

   $$\pi_\eta(a \mid s) = \operatorname{softmax}_a \tilde{Q}_\eta(s, a)$$

3. *The critic's value of that action*, from the target copy of the critic (original reward only), averaged over
   the batch:

   $$V(\eta) = \frac{1}{B} \sum_{i=1}^{B} \sum_a \pi_\eta(a \mid s_i) \, Q^c_{\text{target}}(s_i, a)$$

The gradient of $V$ with respect to the penalty of one action is, up to the factor $1/B$,
$\pi_\eta(a \mid s) \, \big(Q^c(s, a) - \sum_b \pi_\eta(b \mid s) Q^c(s, b)\big)$:
the penalty of an action the critic values above the actor's average choice moves towards 0, that of an action
below it away from 0 (each through its own score). Every action of the state takes part, whichever one the actor actually took.

The loss has three terms (since 2026-12-22; until then it was $-V(\eta)$ alone):

$$L_{\text{penalty}}(\eta) = -V(\eta) + \lambda_{\text{bound}} \, L_{\text{bound}}(\eta) + \lambda_{\text{rev}} \, L_{\text{rev}}(\eta)$$

- *The bound term* keeps the scores in $[0, 1]$, the job the sigmoid did. It is the square of how far a score lies
  outside that range, averaged over the scored (state, action) pairs of the batch (the actions whose $s'_a$ is
  known):

  $$L_{\text{bound}} = \operatorname{mean}\Big[\max(0, -z_\eta)^2 + \max(0, z_\eta - 1)^2\Big]$$

  A score inside $[0, 1]$ gets no gradient from it; a score outside is pulled back with a force that grows with
  its distance, against the gradient of $V$. `PENALTY_BOUND_WEIGHT` $= \lambda_{\text{bound}} = 1$.
- *The revision term* keeps the rule of the pre-training, which $V$ alone lets fade over the turns. Whenever one
  of the two agents makes a (state, action) pair for the first time and the action changed nothing ($s' = s$), the
  transition table keeps the pair in a list. Every gradient step of the penalty network draws a batch of 128 from
  that list (all such pairs so far, not only those of the warm-up) and adds the squared difference of their scores
  to 1:

  $$L_{\text{rev}} = \operatorname{mean}\big[(z_\eta(s, s) - 1)^2\big]$$

  `PENALTY_REVISION_WEIGHT` $= \lambda_{\text{rev}} = 1$. The pairs that changed the state are not revised: their
  label 0 was only the starting point, and $V$ is free to move them.

The column `penalty_loss` of `metrics.csv` is the sum of the three terms.

**The level of the penalties.** The policy softmax $\pi_\eta$ does not change when all actions of a state get the same
penalty, so $V$ does not see the common level of the penalties of a state, only their differences. Under the per-action
sigmoid (2026-12-17 to 21) nothing set that level: it was where the scores
started ($-0.12$) plus whatever the gradient above and the network's generalisation added, and it could end with no
transition penalised (the agent is the baseline) or with every transition penalised alike (a step cost, the
baseline again). The bound and revision terms now hold it from both sides. The two rules the sigmoid replaced on 2026-12-17 set the level by construction (the rescaling:
smallest 0, largest $-1$; the softmax: the penalties of a state sum to $-1$). Regularisation terms were tried before
the rescaling on 2026-12-09 / 10 and taken out before any GitHub run: on the share of penalised actions,
$m (1 - m)$; on the norm of the penalties, $(\lVert P \rVert_2 / \sqrt{N} - 0.577)^2$; on a small variance,
$\max(0, 0.01 - \text{Var}(P))$; and on a small standard deviation, $\max(0, 0.1 - \text{std}(P))$. In local runs on
DoorKey (6x6 seeds 1 and 2, 8x8 seed 1) each of them lost at least one of the three runs: either the agent stood
still on a free no-op while a step of its path was penalised, or all penalties still became alike.

One Adam step with the Q-networks' learning rate `LEARNING_RATE` (the penalty network had its own, 1e-3, until
2026-12-11), gradient clipped to norm 10.

### 8.4 What is recorded

`metrics.csv` has seven extra columns for this agent, every 1,000 steps. `episodes.csv` and the other columns of
`metrics.csv` describe the actor (`td_loss`, `q_value` and `max_q` are its own; `mean_penalty` is the mean penalty
of its recent transitions).

| Column | Content |
|---|---|
| `penalty_stuck` | the mean penalty size $q_\eta$ (0 to 1; the penalty is $-1$ times it) of the agent's recent transitions that changed nothing |
| `penalty_move` | the mean penalty size of its recent transitions that changed the observation |
| `penalty_greedy` | the mean penalty size of its recent transitions made by a greedy choice |
| `penalty_loss` | the loss $L_{\text{penalty}}$ of the latest step of the penalty network |
| `critic_td_loss`, `critic_q_value` | TD loss and mean $Q^c(s, a)$ of the critic's latest step |
| `critic_goal_rate` | share of the critic's own last 100 episodes that reached the goal: the baseline it is |

`shaped_episodic_return` in `episodes.csv` is the original return plus the penalties the actor was learning at the
time of each step (none in the warm-up). The run folder also holds `critic_net.pt`, `penalty_net.pt` and
`transition_table.npz`; `q_net.pt` is the actor. `plot_learned_penalty.py` draws the penalty columns over training,
with the end of the warm-up and the end of the turns marked, and the **penalty maps**: it runs the trained network
on the (state, action) pairs of the transition table and draws, for every state the actor still visits at the end
of training, one mark per action tried there, coloured by the penalty size $q_\eta$ (one figure
per task stage; the state of a pair is read off its observation vector). A state counts as visited when the actor
stood in it at least once per 10 episodes in the last quarter of training (`MIN_VISITS_PER_EPISODE`, counted from
`state_action_counts_last_quarter.npy`). The table also holds every state the two agents only reached while they
explored, such as the start cell with the key already picked up; those are left out. `plot_q_values.py` applies
the same rule to its heat maps, for each agent with its own visits.

`plot_network_weights.py` draws the networks of a run, two figures per seed (`plots/.../network_weights/`): the
actor and the critic in one, the penalty network in the other. For every layer it shows the weights as a heat map
(one column per unit, one row per input; red above 0, blue below, white at 0) and, below it, the output of every
unit after its ReLU in every state of the transition table, so all states either agent visited (one row per state;
for the hidden layer of the penalty network one row per (state, action) pair). A unit whose output is 0 in all of
those rows is **inactive** and drawn as a grey column, with the count in the panel title: it adds nothing to the
output and its incoming weights get no gradient. The weights of the output layer are in the last column: one column
per action for the Q-networks, one bar per hidden unit for the penalty network.

The rows of a weights map are grouped by the part of the input they belong to, one block of rows per part with its
name and its number of inputs on the left. A block is at least 7% of the map's height (`MIN_PART_SHARE`), so a part
of 3 inputs can be seen; the heights therefore do not compare the sizes of the parts.

- *Latent layers* (they read the state vector). The vector is the grid cell by cell, 3 values per cell (object
  type, colour, state), then the 4 values of the direction, so the inputs of the key or of the walls are not next to
  each other in it. The script groups the cells by what they hold in the visited states of the run: `direction`
  (the last 4 inputs), `key cell`, `door cell`, `goal cell` (a cell where that object was seen in at least one
  state; the key's cell is empty once the key is picked up, and the image shows the carried key nowhere else),
  `map: wall cells` (a wall in every state) and `position: floor cells` (every other cell: empty, or the agent
  stands on it). This needs the fixed layout; without it there are two blocks, the direction and the grid cells.
- *Hidden layer of the penalty network*: `z`, `z'`, `z − z'`, `z' − z` (64 inputs each) and `action` (one input per
  action).
- The other layers read the units of the layer before them and have one block.

The penalty figure has one more panel, for the gradient that the units cannot show: the score of every (state,
action) pair right after the pre-training (`penalty_net_pretrained.pt`) against its score at the end of training
(`penalty_net.pt`). A point on the dashed diagonal was not changed by the turns. The grey area is where a score is
outside $[0, 1]$, the range the bound term of the loss keeps it in; the title gives the share of the pairs outside
it by more than 0.05 at both moments.

---

## 9. Masking

"Masking" in this project means discouraging the actions that are useless in a state. Two mechanisms exist in the
code, and only the first one removes actions outright.

**Hard restriction of the action set.** `MiniGridActionSubsetWrapper` removes the actions a task never needs
(`drop` and `done` everywhere; `pickup` and `toggle` in Empty). This is decided per environment by hand and does not
depend on the state.

**Soft masking through the reward.** No action is ever forbidden in a particular state. A useless transition
instead receives a negative penalty, which lowers the Q-value of that action in that state until the greedy policy
stops choosing it (on Atari the learned penalty is still subtracted from the Q-values at the moment of choice,
[9.2](#92-the-learned-penalty-on-atari)). The three penalty sources differ in how they decide that a transition is
useless:

| Method | Rule | Works on |
|---|---|---|
| Manual stuck penalty | the observation is unchanged | MiniGrid |
| Learned penalty | a network reads the transition ($s$, $s'$ and their difference) and is trained from the values of the original reward ([section 8](#8-the-learned-penalty), [9.2](#92-the-learned-penalty-on-atari), [9.3](#93-the-learned-penalty-on-minatar)) | MiniGrid, Atari, MinAtar |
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

**Grid and events** ([`vqvae_discrete_grid.ipynb`](vqvae_discrete_grid.ipynb), run locally; no agent and no
penalty). Part I of the newer design in `plots/architecture/VQ-VAE_masking_architecture.drawio.xml`: a VQ-VAE in
which the frame keeps its layout and every cell gets a code of its own (codebook 1), and an event layer after it
that turns the whole grid into one event id (codebook 2), the discrete state.

- Data: 20,000 steps of a random policy on Demon Attack (18 actions, frame skip 4, greyscale 84×84, seed 1),
  collected once and saved with the actions, rewards and episode ends in
  `data/demon_attack/random_policy_20000_steps_seed1.npz`; later runs load the file. The last 2,000 frames are
  held out as test frames.
- Encoder: one 3×3 convolution to 16 channels, no pooling, so the grid has one cell per pixel (`CELL_SIZE = 1`;
  2 gives 42×42 cells). Codebook 1: $K = 64$ vectors of dimension 16. Decoder: one 3×3 transposed convolution
  without a sigmoid (a single layer followed by a sigmoid cannot give back the gray levels: error on the sprites
  20 gray levels against 11.5).
- Stage 1, the cell level: the VQ-VAE loss above, with the reconstruction term (the task term of the diagram needs
  the agent). Codebook 1 starts from the encoder outputs of 64 different cells of the training frames; with the
  uniform start only 3 of the 64 codes stay in use, because 86% of the cells are black background. Adam, batch of
  8 frames, learning rate 0.001 falling linearly to 0, 2 epochs.
- Event layer: $z_q$ is averaged over blocks of 6×6 cells (`POOL_SIZE`), which gives $g \in \mathbb{R}^{16 \times 14 \times 14}$;
  the nearest of the $N = 256$ entries of codebook 2 is the event. An event decoder (one transposed convolution,
  kernel and stride 6) draws the frame from that entry alone.
- Stage 2, the event level: reconstruction from the event + codebook-2 loss, 1 epoch, with the encoder and
  codebook 1 frozen. Codebook 2 starts from the pooled grids of 256 different training frames. Trained together
  with the cell level (from the start, or after stage 1 with learning rates 0.001 and 0.0001), every frame fell
  on one event within 50 to 250 steps: the background vector of codebook 1 keeps moving, only the chosen entries
  of codebook 2 follow it, and 86% of every grid is background. Without the averaging over blocks the same
  happens, and two frames whose sprites are one pixel apart are as far from each other as unrelated frames.
- Result on the test frames: 60 of 64 codes and 182 of 256 events in use (all 256 over the 20,000 frames), the
  largest event holds 5.3% of the frames. Reconstruction error over the pixels that are not background: 11.9 gray
  levels from the grid, 32.3 from the event (their mean level is 54: an event keeps the ground, the block the
  ship is in and faint enemies, not the sprites).
- Transitions: the event stays the same, $e_{t+1} = e_t$, in 54% of the random-policy steps (45% on the test
  frames): 56 to 62% for the actions that do not move the ship (NOOP, FIRE, UP, DOWN, UPFIRE, DOWNFIRE), 48 to 53%
  for those that do, with UPLEFTFIRE (56%) as the exception.

In all penalised agents the logs report the original reward; the penalty changes only the reward used for
learning.

### 9.2 The learned penalty on Atari

[`src/dqn_atari_learned_penalty.py`](src/dqn_atari_learned_penalty.py) carries the learned penalty to an Atari game
with the full set of 18 actions. It still has the **earlier design** of the penalty (the one section 8 describes
in brackets): the Q-network learns the original reward and the penalty is subtracted from the Q-values at the
moment of choice, $\arg\max_a [Q(s, a) - \rho(s, s'_a) \cdot \text{spread}(s)]$; the penalty in the reward of
[section 8](#8-the-learned-penalty) has not been carried over yet. The Q-network is the Nature-DQN network above,
trained by Double DQN on the original reward (buffer 10,000, batch 32, learning rate $10^{-4}$, $\gamma = 0.99$,
one update every 4 steps, target copy every 1,000 steps, $\epsilon$ from 1 to 0.01 on a straight line over the
first 10% of training). `--agent ddqn_baseline` is that network alone. The penalty network and the policy-gradient
step (with the softmax of $Q - \rho \cdot \text{spread}$ as policy) are those of section 8; pixels force four changes.

**The state space of the penalty network** (`--state-space`), i.e. what "$s - s'_a$" is:

| | `raw` | `vqvae` |
|---|---|---|
| state | the 84×84 frame | the VQ-VAE code of the observation (one of $K = 256$; the VQ-VAE of [9.1](#91-vq-vae-penalty-for-continuous-states-and-pixels), trained once on 5,000 random-policy observations, then frozen) |
| input of the penalty network | the frame action $a$ would produce minus the current frame, in $[-1, 1]$ | $\text{one\_hot}(\text{code}(s)) - \text{one\_hot}(\text{code}(s'_a))$ |
| penalty network | the three convolutions of the Q-network on one channel, Linear(256), Linear(1), sigmoid | the MiniGrid MLP: Linear(256), Linear(256), Linear(1), sigmoid |
| where $s'_a$ comes from | a copy of the emulator: at every step the game state is saved, each of the 18 actions is played for the 4 skipped frames, the frame is read, and the state is restored | the transition table $(\text{code}, a) \to$ the code it led to the last time |

The input is all zeros exactly when the action changes nothing on the screen (`raw`) or does not change the code
(`vqvae`), as on MiniGrid. The emulator copy is exact because the trainer switches off sticky actions
(`repeat_action_probability = 0`) for all its agents; it costs 18 extra emulator steps per environment step, so the
`raw` agent runs about 10x slower than the baseline. A table on raw frames would never hit, since two frames are
never equal twice.

**Scale of the penalty.** Atari Q-values have no fixed range, so the penalty of 1 is measured in units of the
spread of the state's Q-values:

$$a = \arg\max_a \big[ Q(s, a) - \rho(s, s'_a) \cdot (\max_b Q(s, b) - \min_b Q(s, b)) \big]$$

A held-back action falls to or below the lowest Q-value; if every action is held back, all fall by the same amount
and the choice is unchanged. The softmax of the policy-gradient step is taken over the same numbers.

**Training** of the penalty network starts after the first episode with a positive return (the critic has then
seen a reward) and ends when $\epsilon$ reaches its final value, after which the penalty network is kept, as on
MiniGrid; the policy-gradient step is taken on the replay batch of the TD step every 4 steps, with the target
network's one-step TD error as advantage, and the agent acts with the target copy of the penalty network. Epsilon
is not held before the first reward: Atari rewards come at once.

**What is recorded**, in `metrics.csv`, besides the TD loss and Q-values: the network's output for the zero input
(`penalty_no_change`), for the transitions the agent made (`penalty_taken`), and, at greedy choices, for the actions
whose outcome equals NOOP's (`penalty_noop_like`: in `raw`, the same frame as action 0; in `vqvae`, the same next
code) against the other actions (`penalty_distinct`); the share of actions with NOOP's outcome
(`noop_like_share`), the share held back (`penalty_flag_share`), the share of choices the penalty changed
(`penalty_changed_action_share`), and the loss. The no-op columns are the Atari counterpart of the stuck curve:
in Demon Attack about 40% of the 18 actions produce NOOP's frame in a random state.

### 9.3 The learned penalty on MinAtar

[`src/dqn_minatar_learned_penalty.py`](src/dqn_minatar_learned_penalty.py) runs the design of
[section 8](#8-the-learned-penalty) (critic, penalty network and actor) on a
[MinAtar](https://github.com/kenjyoung/MinAtar) game: Breakout, Freeway, Asterix, Seaquest or Space Invaders. The
observation is a 10×10 grid with 4 to 10 binary channels; every game has the same 6 actions (`noop`, `left`, `up`,
`right`, `down`, `fire`) but uses only some of them (Breakout: `left`, `right`; Freeway: `up`, `down`; Space
Invaders: `left`, `right`, `fire`), so the others are no-ops everywhere, and the used ones are no-ops in some
states (a move against a wall). No VQ-VAE is needed, and no table: the game is a small Python object, so `s'_a` of
every action (which the penalty network's update needs) is read from a deep copy of it at every step. The copy includes
the game's random number generator, hence it is exact once sticky actions are switched off (the trainer sets
`sticky_action_prob = 0` for both agents), and the six copies cost about 3 ms per step.

- Q-network: the MinAtar-paper network, Conv(16 filters, 3×3) → Linear(128) → one output per action, trained by
  Double DQN with the paper's settings (buffer 100,000, batch 32, learning rate 0.00025 with Adam, $\gamma = 0.99$,
  one update per step after 5,000 steps, target copy every 1,000 steps, $\epsilon$ from 1 to 0.1 over the first
  10% of training, as a square root as on MiniGrid). Episodes are cut at 10,000 steps (the games have no limit of
  their own, except Freeway).
- Penalty network: the same layers with one output, the score, on the stacked channels $[s, s', s - s', s' - s]$
  (the difference channels are all zeros when the action changes nothing). The one-hot action is joined to the
  output of the convolution, before the first linear layer; layer normalisation follows the convolution and that
  linear layer. Each score goes through the sigmoid of
  MiniGrid ([8.1](#81-the-penalty-network-and-the-transition-table)), and the penalty is `PENALTY` $= -1$ times
  it (a MinAtar point is worth $+1$). Every $s'_a$ is known here, so no action is left at penalty 0 for being
  untried; every penalty starts at $-0.12$.
- Critic, actor, schedule and the three updates are those of [8.2](#82-the-schedule) and
  [8.3](#83-the-three-updates): the critic is a baseline agent in its own copy of the game (seeded differently, so
  it meets its own random events) with its own replay buffer; no penalty for the first 25% of training, then turns of
  `PENALTY_TURN_STEPS` $= 10{,}000$ steps (one update per step) until 75%, then the actor to the end.
  `s'_a` is
  taken from copies of the actor's game only and stored in the actor's buffer.
- The supervised pre-training of [8.2](#82-the-schedule) (2026-12-21) is in the MiniGrid agent only; this script
  does not have it. MinAtar and Atari are to be taken up again later, with the VQ-VAE.
- Recorded: `penalty_no_change` is the mean penalty size of the transitions the agent made that changed nothing,
  `penalty_taken` for all the transitions it made, `penalty_greedy` for those made by a greedy choice; at greedy
  choices, the penalty size of the actions whose copy of the game gives the same observation as `noop`'s
  (`penalty_noop_like`) and for the other actions (`penalty_distinct`), and the share of such no-op actions
  (`noop_like_share`); the loss, and the critic's TD loss, mean Q-value and the mean return of its own last 100
  episodes (`critic_episodic_return`). In a random state
  the share of actions with `noop`'s outcome is 67% in Breakout, 87% in Freeway, 40% in Asterix, 32% in Seaquest
  and 59% in Space Invaders. `episodes.csv` holds the original and the shaped return.

---

## 10. GitHub workflows and the HPC launcher

The nine workflows in `.github/workflows/` are started by hand (`workflow_dispatch`) from the Actions tab. Four
train the MiniGrid agents from scratch (the table below); one starts MiniGrid agents from trained networks (transfer
learning between layouts), two are about hindsight experience replay (the search for the hindsight share, and the
agents with and without hindsight goals), and two run one Atari or one MinAtar game; these five are described after
the table.

**Inputs of the MiniGrid workflows** (`run_large_minigrid_experiments.yml`, `run_transfer_learning.yml`,
`run_her_share_search.yml` and `run_her_experiments.yml` have their own, described below):

| Input | Meaning | Default |
|---|---|---|
| `grid_size` | 6x6, 8x8 or 10x10; applied to both environments | 6x6 |
| `num_seeds` | seeds 1 … N are run | 3 |
| `max_steps` | episode step limit; -1 keeps MiniGrid's own | -1 |

Training length and exploration follow from the grid size inside `dqn_common.py`; they are not workflow inputs.

**Structure, common to them:**

1. `seeds`: turns `num_seeds` into the list of seeds.
2. `train`: one job per (agent, environment, seed), all in parallel, each run with `--fixed-layout`. Every job
   uploads its `results/` folder as an artifact, kept for 14 days.
3. `plot`: downloads the artifacts of this run only, draws the plots, and commits the `plots/` folder to `main`.
   Each run writes a new folder named with a timestamp.

| Workflow | Agents trained | Plots written to |
|---|---|---|
| `run_experiments.yml` | Double DQN baseline, reward shaping | `plots/plots_<env>_<grid>_<timestamp>/` |
| `run_learned_penalty_experiments.yml` | Double DQN baseline, reward shaping, learned penalty | `plots/plots_learned_penalty_<env>_<grid>_<timestamp>/` |
| `run_large_minigrid_experiments.yml` | the same three agents on one environment of a chosen size | `plots/plots_large_<env>_<action set>_actions_<timestamp>/` |
| `run_q_value_visualization.yml` | Double DQN baseline, reward shaping | `plots/visualizing_q_values_<grid>_<timestamp>/<env>/` |

**Plot folders:**

| Folder | Script | Content |
|---|---|---|
| `reward_comparison/` | `plot_comparison.py`, `plot_state_action_freq.py` | original return, shaped return and goal rate over training, per seed and as the mean over seeds; evaluation heat maps of visited cells and preferred actions |
| `visualizing_q_values*/` | `plot_q_values.py` | $\max_a Q(s, a)$ of two agents for every state (cell, facing direction, task stage) the agent still visits at the end of its own training, with the argmax action written in the cell |
| `action_freq/` | `plot_training_action_freq.py` | JSON report of the useless actions taken during training |
| `learned_penalty/` | `plot_learned_penalty.py`, `plot_penalty_snapshot.py` | the learned penalty over training: the penalty size (0 to 1; the penalty is $-1$ times it) for the transitions that change nothing, for the moving ones and for those chosen greedily, with the end of the warm-up and of the turns marked (`learned_penalty_values.png`), its loss (`learned_penalty_loss.png`); the penalty maps, one per seed and task stage (`<env>_penalty_map_seed<k>[_stage].png`): every action tried in the states the actor still visits at the end of training, coloured by its mean penalty size per step, one panel per facing direction; the stuck rate and episode length of all agents (`stuck_rate_by_agent.png`, `episode_length_by_agent.png`); one snapshot from the middle of training for the lowest seed (`<env>_penalty_snapshot_seed<k>.png`): up to 8 different states of the first episode the actor starts in the second half of training, each drawn as a picture of the grid (MinAtar: the observation, one colour per object) with one bar per action under it: the penalty size (the sigmoid of the score), with the raw score of the penalty network written beside it. The action the actor took is marked in blue (`(random)` in the title when it was not the greedy one); `not tried yet` is an action whose next state was not known yet |
| run folder root | `statistical_analysis.py` (`run_experiments.yml` only) | paired Wilcoxon signed-rank test, reward shaping against the baseline |

**`run_atari_learned_penalty.yml`** runs [section 9.2](#92-the-learned-penalty-on-atari) on one game, with its own
dependency file `requirements_atari.txt` (gymnasium 1.x, ale-py, opencv; the MiniGrid pin of `requirements.txt` is
older).

| Input | Meaning | Default |
|---|---|---|
| `game` | DemonAttack, BeamRider, MsPacman or Qbert (`ALE/<game>-v5`) | DemonAttack |
| `state_space` | `raw`, `vqvae`, or `both`: which learned-penalty agents run next to the baseline | both |
| `num_seeds` | seeds 1 … N | 1 |
| `total_timesteps` | environment steps per run | 100,000 |

One job per (agent, seed), each limited to the 6 hours of a GitHub job; the plot job writes
`plots/plots_atari_learned_penalty_<game>_<timestamp>/` with `plot_game_learned_penalty.py` (return and episode
length of every agent, the penalty network's outputs, shares and loss, all as the mean over seeds, and the return
of every seed on its own in `episodic_return_per_seed.png`). The default
step count is what fits a CPU runner with the slow `raw` agent; a 10M-step run belongs on the cluster.

**`run_large_minigrid_experiments.yml`** runs the three Double DQN agents on one environment of a chosen size
([section 3](#3-environments)). Inputs: `environment` (DoorKey, PutNextLocal, UnlockPickup, Maze4Rooms, Maze9Rooms),
`size` (N of the id: the whole grid for DoorKey, one room for the others), `action_set` (`task` or `full`),
`num_seeds`, `total_timesteps` (empty: 2,000,000 for every grid with more than 10 cells along a side) and
`max_steps`. Plots: the learning curves (`plot_comparison.py`), the learned penalty over training and the penalty
maps (`plot_learned_penalty.py`; in the BabyAI tasks a map shows several states in one cell, because states there
differ in more than position, direction, key and door) and the snapshot (`plot_penalty_snapshot.py`).

*Cost.* The observation is the whole grid (3 numbers per cell), so every network input, replay-buffer row and entry of
the transition table grows with the number of cells. The learned-penalty agent is the slow one: two agents, and in the
penalty network's turns a forward and backward pass over `[s, s', s − s', s' − s]` of every action of 128 states.
Measured locally, one CPU thread, DoorKey:

| Grid | Baseline | Learned penalty, outside penalty turns | Learned penalty, in penalty turns | Learned penalty, 2,000,000 steps |
|---|---|---|---|---|
| 20×20 | 6 ms per step | 14 ms | 40 to 70 ms | about 12 hours |
| 30×30 | not measured | 20 ms | 72 ms | about 18 hours |
| 50×50 | not measured | 100 ms | 223 ms | about 73 hours |
| 100×100 | does not start locally | does not start locally | – | – |

A GitHub job ends after 6 hours. The workflow therefore stops the training step after 5 h 40 min and still uploads the
run folder: `episodes.csv` and `metrics.csv` are complete up to that step and `penalty_snapshot.npz` is written at
half of training, while the networks and the transition table are only saved at the end, so a stopped run has curves
and (if it got that far) the snapshot but no penalty map. On 100×100 one replay-buffer array is 3.4 GB; the
learned-penalty agent has four of them and a transition table on top, more than the 16 GB of a GitHub runner.

**`run_transfer_learning.yml`** asks whether an agent learns a new layout faster, or more stably, when it starts from
the networks of a run on another layout, and whether that differs between the baseline, the manual penalty and the
learned penalty. Inputs: `grid_size` (6x6, 8x8, 10x10), `num_seed_pairs` (N, default 3; 1 = only seed 1 → seed 2)
and `action_set` (`doorkey`, the default, or `full`). Every run uses `--fixed-layout`, so a seed is a layout. A
network fits only an environment with the same actions, so both environments get the same ones: DoorKey's five
([section 4](#4-actions)) or all seven. With all seven, a local check on DoorKey 6×6 had the reward-shaped agent fail
from scratch on 2 of 5 layouts (the baseline on none) and the learned-penalty agent on the one layout it was tried
on with both sets; with the five, all three agents reached the goal on that layout. A transfer from a source that
failed says nothing about transfer, hence the default.

1. `seeds`: the source seeds 1 … N and the scratch seeds 1 … N+1.
2. `scratch`: one job per (agent, environment, seed): the three agents from scratch on Empty and DoorKey.
3. `transfer`: one job per (agent, source environment, target environment, source seed k). It downloads the artifact
   of the agent's scratch run on seed k of the source and trains the same agent on seed k+1 of the target with
   `--load-model` ([section 6](#6-the-q-network-and-the-training-loop)) under the experiment name
   `<agent>_from_<source>`. The four (source → target) combinations: DoorKey → DoorKey and Empty → Empty (another
   layout of the same environment), DoorKey → Empty and Empty → DoorKey (the other environment).
4. `plot`: `plot_transfer_learning.py` writes `plots/plots_transfer_learning_<grid>_<action set>_actions_<timestamp>/`.

With N pairs the workflow runs 6·(N+1) scratch jobs and 12·N transfer jobs (60 for N = 3). The plot script pairs
every transferred run with the scratch run of the same agent on the same target seed (seed 1 is only a source):

| Output | Content |
|---|---|
| `transfer_goal_rate.png`, `transfer_episodic_return.png` | one panel per (source → target): goal rate / original return on the target over training, per agent transferred (solid) and from scratch (dashed), moving average over 20 episodes, mean over the seed pairs |
| `transfer_gain.png` | per (source → target) and agent, transferred against from scratch: the difference in the mean goal rate over training, and the steps saved until the goal rate first reaches 0.9 (a run that never reaches it counts as the whole training length); one dot per seed pair |
| `transfer_learned_penalty.png` | `penalty_stuck` and `penalty_move` of the learned-penalty agent on the target, transferred against from scratch: whether the penalty network brought from the source still separates the transitions that change nothing from the moving ones |
| `transfer_summary.csv` | one row per run: `early_goal_rate` (episodes that ended in the first tenth of training), `mean_goal_rate` (mean height of the goal-rate curve, i.e. the area under it), `steps_to_reach` (first step at which the curve is at 0.9 or above; empty if never), `goal_rate_after_reach` (all episodes after that step; below 0.9 means the agent lost the goal again), `final_goal_rate` (last quarter) |

*Reading it.* A transferred run starts at epsilon 0.3 and a scratch run at 1.0, for every agent alike, so part of the
gap between an agent's two curves is the smaller exploration, not the knowledge moved. What separates the agents is
the comparison of their transferred curves and of their gains with each other. For the learned penalty two things
are moved at once (the actor's Q-network and the penalties); `transfer_learned_penalty.png` shows the second one on
its own.

**`run_her_share_search.yml`** is run first: it searches the one hyperparameter of hindsight experience replay
([section 6](#6-the-q-network-and-the-training-loop)), the share of a batch that gets a hindsight goal. The baseline
with hindsight goals (`ddqn_baseline_her.py`) is trained with every value of the input `her_shares` (default
`0.2 0.5 0.8 0.95`; passed as `--her-share`, experiment name `ddqn_baseline_her_share_<value>`) next to the baseline
without hindsight goals (`ddqn_baseline`), on the same seeds of one environment. A share $p$ is $p / (1 - p)$
hindsight goals for every real one: 0.5 is 1, 0.8 is 4 (the HER paper's value), 0.95 is 19. Other inputs:
`environment` (DoorKey, the default, or Empty), `size` (default 20), `num_seeds` (default 3). Jobs: `setup`, `train`
(one job per share and seed, and one per seed without hindsight goals), `plot`
(`plots/plots_her_share_search_<environment>_<grid>_<timestamp>/`, the outputs of the table below with one curve
per share). The value chosen is written into `HER_SHARE` in `src/dqn_common.py` by hand.

*Choosing the value.* First by the real goal, which is what the agent is for: `final_goal_rate` and
`first_goal_step` in `her_summary.csv` and the goal-rate curves. Then by the navigation test (`reached_share` in
`goal_navigation.csv`): a higher share shows the network more goals but fewer transitions with the real one. The
realised share (`hindsight_share`) lies below the value set wherever the drawn cells are not free.

**`run_her_experiments.yml`** asks whether hindsight experience replay helps on a grid where the real goal is rarely
found. Five runs per seed on one environment:

| Experiment name | Script | Hindsight goals |
|---|---|---|
| `ddqn_baseline` | `ddqn_baseline.py` | none |
| `ddqn_baseline_her` | `ddqn_baseline_her.py` | its replay buffer |
| `ddqn_reward_shaping` | `ddqn_reward_shaping.py` | none |
| `ddqn_learned_penalty` | `ddqn_learned_penalty.py` | none |
| `ddqn_learned_penalty_her` | `ddqn_learned_penalty.py --her` | the critic's buffer only |

Nothing else differs between a run with hindsight goals and its counterpart without. Inputs: `environment` (DoorKey,
the default, or Empty), `size` (side of the whole grid, default 20) and `num_seeds` (default 3). Every run uses
`--fixed-layout`; training length and exploration follow from the grid size (`parse_args`).

1. `setup`: the environment id and the seeds 1 … N.
2. `train`: one job per (experiment name, seed), 5 jobs per seed.
3. `plot`: `plot_her.py` and `evaluate_goal_navigation.py` write `plots/plots_her_<environment>_<grid>_<timestamp>/`.

Every training step is stopped after 5 h 40 min, before the 6-hour limit of a job, and what it logged is still
plotted. Measured locally on one CPU thread on 20×20, the learned-penalty agent takes 10 to 15 ms per step outside the
penalty network's turns and about 40 ms inside them, about 11 hours for its 2,000,000 steps, so its curves end near
half, with and without `--her`. The relabelling itself costs little next to the gradient step. The navigation test
needs the trained network (`q_net.pt`), which is saved at the end of a run: a run that was stopped has no map.

| Output | Content |
|---|---|
| `her_goal_rate.png`, `her_episodic_return.png` | goal rate (the real goal) / original return of every agent in one panel: one colour per agent, solid with hindsight goals, dashed without; moving average over 20 episodes, mean over the seeds |
| `her_hindsight_goals.png` | the runs with hindsight goals: `hindsight_share` (share of a batch that was given a hindsight goal) and `hindsight_reached` (share that reached it); for the learned penalty these are the critic's batches |
| `her_learned_penalty.png` | the learned-penalty agent with and without hindsight goals for its critic: `critic_goal_rate` (left), and `penalty_stuck` and `penalty_move` (right) |
| `her_summary.csv` | one row per run: `agent` (the experiment name), `seed`, `total_timesteps`, `last_logged_step` (far below `total_timesteps`: the run was stopped by the time limit), `episodes`, `first_goal_step` (empty: the goal was never reached), `goal_rate` (all episodes), `final_goal_rate` (episodes of the last quarter of the run) |
| `goal_navigation.png` | the navigation test of every finished run whose experiment name starts with `ddqn_baseline`: one map per run (rows: seeds, columns: agents); a free cell is green if the greedy agent reached it from the start S when the goal was moved there, pale red if not; G is the goal it was trained on |
| `goal_navigation.csv` | one row per run: `goal_cells`, `reached_share`, `real_goal_reached`, `reached_share_start_room` and `reached_share_behind_door` (DoorKey), `mean_steps_when_reached` |
| `goal_navigation_cells.csv` | one row per (run, goal cell): `goal_x`, `goal_y`, `is_real_goal`, `behind_door`, `reached`, `steps` |

*Reading it.* All curves count the real goal, on the same layouts with the same exploration, so the gap between a
solid and a dashed curve of one colour is what the hindsight goals did. `first_goal_step` is the same with and
without them as long as no gradient step has changed the greedy actions, and later shows whether the agent finds the
goal sooner. `hindsight_reached` near 0 means the batches held almost no rewarded transition: the agent stood still
or walked in circles. For the learned penalty the question has two parts: whether the critic reaches the goal more
often with hindsight goals (`critic_goal_rate`), and whether the actor, which learns from that critic's judgement
only through the penalties, gains from it. In the navigation maps the baseline without hindsight goals never saw another
goal: it reaches G and the cells that happen to lie on its way to G (a goal put there is walked over), and little
else; what the baseline + HER reaches beyond that is what the hindsight goals taught. In DoorKey a hindsight goal is a cell, not "the key is picked up" or "the door is open":
cells behind the door only become hindsight goals in an episode in which the agent went through the door, so until
exploration has opened the door once, the hindsight goals all lie in the agent's own room.

**`run_minatar_learned_penalty.yml`** runs [section 9.3](#93-the-learned-penalty-on-minatar) on one game
(`requirements_minatar.txt`): inputs `game` (breakout, freeway, asterix, seaquest, space_invaders), `num_seeds`
(default 3) and `total_timesteps` (default 1,000,000); agents `ddqn_baseline` and `ddqn_learned_penalty`; plots in
`plots/plots_minatar_learned_penalty_<game>_<timestamp>/`, drawn by the same `plot_game_learned_penalty.py`, and the
snapshot from the middle of training by `plot_penalty_snapshot.py` (the run writes the same `penalty_snapshot.npz`).

**Atari on OzSTAR.** `hpc/ozstar/submit_atari_matrix.py` submits one SLURM GPU job per (game, agent, seed) for
`ALE/DemonAttack-v5`, `ALE/BeamRider-v5`, `ALE/MsPacman-v5` and `ALE/Qbert-v5`; the agents include
`ddqn_learned_penalty_raw` and `ddqn_learned_penalty_vqvae`. See [`hpc/ozstar/README.md`](hpc/ozstar/README.md).

---

## 11. Outputs

Each training run writes a folder `results/<env_id>__<agent>__<seed>__<timestamp>/`:

| File | Content |
|---|---|
| `config.json` | every setting of the run |
| `episodes.csv` | one row per episode: step, original return, shaped return, length, goal reached, epsilon |
| `metrics.csv` | one row per 1,000 steps: TD loss, mean and maximum Q-value, share of steps with an unchanged observation, mean penalty; for the learned penalty also the network's mean output for the transitions that change nothing, for the moving ones and for those chosen greedily, its loss, and the critic's TD loss, mean Q-value and goal rate ([section 8.4](#84-what-is-recorded)); with `--her` also the share of the last batch that was given a hindsight goal and the share that reached it (learned penalty: the critic's batch) |
| `q_net.pt` | the trained Q-network (learned penalty: the actor) |
| `critic_net.pt` | learned penalty only: the critic, a baseline agent trained beside the actor on the original reward |
| `state_action_counts*.npy` | how often each action was taken in each (cell, direction, stage): whole training, last half, last quarter |
| `penalty_net.pt` | learned penalty only: the trained penalty network |
| `penalty_snapshot.npz` | learned penalty only, written as soon as it is complete: for up to 30 steps of the first episode the actor starts in the second half of training, a picture of the state (`frames`; MinAtar: `observations` and `channel_names`), the scores of all actions (`raw_scores`), the penalty sizes those scores give (`penalty_sizes`), which actions had a known $s'_a$ (`known`), the action taken (`actions`) and whether it was the greedy one (`greedy`); from the network whose penalties the actor's reward carries at that step |
| `transition_table.npz` | learned penalty only: the transition table, what every action did in every state the agent visited (the observations of $s$ and $s'$ of every (state, action) pair taken) |

An Atari run of `dqn_atari_learned_penalty.py` writes `config.json`, `episodes.csv` (step, return, length, epsilon),
`metrics.csv` (TD loss, Q-values and the penalty columns of [section 9.2](#92-the-learned-penalty-on-atari)),
`q_net.pt`, and for the learned penalty `penalty_net.pt`; with `--state-space vqvae` also `vqvae.pt` and the table of
code transitions `transition_table.npz`. A MinAtar run of `dqn_minatar_learned_penalty.py` writes the same files
without the VQ-VAE ones, in `results/minatar_<game>__<agent>__<seed>__<timestamp>/`.

`results/` is not committed to the repository. The workflows commit only the `plots/` folder.

---

## 12. File map

| File | Role |
|---|---|
| `src/dqn_common.py` | configuration, environment wrappers, Q-network, replay buffer and training loop of the DQN / Double DQN MiniGrid agents, with the critic, the penalty network and the transition table of the learned penalty |
| `src/dqn_vanilla.py`, `src/ddqn_baseline.py`, `src/ddqn_baseline_her.py`, `src/ddqn_reward_shaping.py`, `src/ddqn_learned_penalty.py` | entry scripts: each calls `train` with a TD target and a penalty type (`ddqn_baseline_her.py` also switches `--her` on) |
| `src/random_agent.py` | random-action baseline |
| `src/dqn_vqvae_masked.py` | Double DQN with a VQ-VAE self-loop penalty on classic-control tasks |
| `src/dqn_atari_vqvae_masked.py`, `src/dqn_atari_baseline.py` | Atari agents with the VQ-VAE hand rule, and the minimal-action-set benchmark |
| `src/dqn_atari_learned_penalty.py` | Atari Double DQN (18 actions) with the learned penalty on raw frames or VQ-VAE codes ([section 9.2](#92-the-learned-penalty-on-atari)), and its baseline |
| `src/dqn_minatar_learned_penalty.py` | MinAtar Double DQN with the learned penalty, $s'_a$ from a copy of the game ([section 9.3](#93-the-learned-penalty-on-minatar)), and its baseline |
| `src/plot_*.py`, `src/statistical_analysis.py` | plots and the significance test (`plot_game_learned_penalty.py` for the Atari and MinAtar runs, `plot_transfer_learning.py` for the transfer-learning workflow, `plot_her.py` for the two hindsight-experience-replay workflows) |
| `src/evaluate_goal_navigation.py` | navigation test of the trained baseline agents: the goal is moved to every free cell ([section 6](#6-the-q-network-and-the-training-loop)) |
| `src/architecture_diagram.py` | draws the architecture figure of the VQ-VAE agent |
| `src/continuous_to_discrete_state*.ipynb` | notebooks exploring VQ-VAE discretisation |
| `vqvae_discrete_grid.ipynb`, `data/demon_attack/` | notebook: a VQ-VAE with an event layer that turns a Demon Attack frame into a grid of code ids and then into one event id ([section 9.1](#91-vq-vae-penalty-for-continuous-states-and-pixels)), and the frames it collects once |
| `.github/workflows/` | the nine workflows of [section 10](#10-github-workflows-and-the-hpc-launcher) |
| `requirements.txt`, `requirements_atari.txt`, `requirements_minatar.txt` | dependencies of the MiniGrid, Atari and MinAtar scripts |
| `hpc/ozstar/` | SLURM scripts for the Atari runs |
