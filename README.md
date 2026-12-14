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
| **DDQN Learned Penalty** | `ddqn_learned_penalty.py` | Two agents side by side and a penalty network between them: a critic, which is a complete baseline agent in its own copy of the environment (own actions, own replay buffer, original reward); a penalty network that reads the transition `[s, s', s - s', s' - s]` together with the action that made it and gives it a score, the scores of the actions of one state being rescaled so that the action with the smallest score gets penalty 0 and the one with the largest gets -1; and an actor, the agent that is evaluated: the reward-shaped agent with the penalty network's value in place of the fixed rule, whose replay buffer is emptied whenever its penalties change. After a warm-up without penalty the penalty network (it maximises the critic's value of the actions the actor takes under its penalties) and the actor train in turns. |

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
- `--action-set full` gives all 7 in any environment; `--action-set doorkey` gives DoorKey's 5 in any environment (used by the transfer-learning workflow, where Empty and DoorKey must have the same actions)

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
| Learning rate | 3e-4 (Adam optimizer; 1.71e-3 until 2026-12-09, see below) |
| Replay buffer size | 30,000 transitions |
| Batch size | 128 |
| Discount factor (γ) | 0.95 |
| Target network update | Every 264 steps |
| Learning starts | After 2,000 random steps |
| Train frequency | Every 10 environment steps |
| Start epsilon | 1.0 (100% random) |
| Penalty (reward shaping) | -1.0 |
| Learned-penalty network | MLP that reads `[s, s', s - s', s' - s]` and the one-hot action, 2 hidden layers × 256 units (the Q-network's size), one output, the score of the transition; inside each state the scores are rescaled to penalties from 0 (smallest score) to -1 (largest score); Adam with the Q-networks' learning rate, 3e-4 (it had its own, 1e-3, until 2026-12-11) |
| Learned-penalty schedule | no penalty for the first 25% of training (`PENALTY_START_FRACTION`; critic and actor both learn the original reward); then turns of 5,000 steps (`PENALTY_TURN_STEPS`), penalty network and actor alternating, until 75% (`PENALTY_END_FRACTION`); then the actor to the end |

**Learning rate, changed on 2026-12-09 from 1.71e-3 to 3e-4.** With 1.71e-3 the baseline failed on DoorKey 8x8
(seeds 2 and 3) and DoorKey 10x10: in every failed run all 256 ReLU units of the first hidden layer had become
inactive for every state, so the Q-network gave one constant value and could not recover ("dying ReLUs"). Local
check runs on the fixed layout, goal rate in the last quarter of training:

| Run (Double DQN baseline) | 1.71e-3 | 3e-4 |
|---|---|---|
| DoorKey 10x10, seed 1 | 23% | 100% |
| DoorKey 8x8, seed 1 | 100% | 100% |
| DoorKey 8x8, seeds 2 and 3 | 0%, 0% | 100%, 100% |
| First-layer units still active at the end | 0 to 7 of 256 | 26 to 135 of 256 |

With 3e-4 the baseline also reaches 100% on DoorKey 10x10 seeds 2 and 3 and DoorKey 6x6 seeds 1 and 2, and the
reward-shaped agent on DoorKey 6x6, 8x8 and 10x10. A larger replay buffer (100,000) and a higher discount factor
(0.99) did not help; training every 4 steps instead of 10 fixed two of the three failing runs. Every plot committed
before this date was made with 1.71e-3.

Three settings depend on the grid size. Epsilon decays from 1.0 to the end value over the exploration fraction of
the total timesteps as `end + (1 - end) * (1 - progress) ** 0.5`, a square root that keeps epsilon higher than a
straight line all the way (0.7 of the way down at half the decay, 0.3 at 90%), then stays there. The square root
is used in every environment, because the goals are found by exploration. (The DoorKey baseline's loss of the goal
once epsilon fell, first put down to the straight-line decay, was the learning rate described above.)

| Grid size | Total timesteps | Exploration fraction | End epsilon |
|---|---|---|---|
| 6×6 | 200,000 | 0.5 | 0.01 |
| 8×8 | 500,000 | 0.5 | 0.01 |
| 10×10 | 1,000,000 | 0.8 | 0.1 |
| more than 10 cells along a side | 2,000,000 | 0.8 | 0.1 |

**Larger grids and other tasks.** `dqn_common.py` builds an environment of any size from its id (`register_env`); the size that decides the row of the table is the side of the whole grid:

| Environment id | Task | Whole grid | Actions (`--action-set task`) |
|---|---|---|---|
| `MiniGrid-DoorKey-NxN-v0` | DoorKey on N × N cells (20, 30, …, 100) | N × N | left, right, forward, pickup, toggle |
| `BabyAI-PutNextLocal-SN-v0` | one room with 8 objects: put one object next to another | N × N | left, right, forward, pickup, drop |
| `BabyAI-UnlockPickup-SN-v0` | two rooms: unlock the door with the key, pick up the box behind it | (2N − 1) × N | left, right, forward, pickup, drop, toggle |
| `BabyAI-Maze4Rooms-SN-v0` | 2 × 2 rooms with closed doors: go to the one object | (2N − 1)² | left, right, forward, toggle |
| `BabyAI-Maze9Rooms-SN-v0` | 3 × 3 rooms with closed doors: go to the one object | (3N − 2)² | left, right, forward, toggle |

In the four BabyAI tasks (those of the *No Prior Mask* paper, Zhong et al. 2024) N is the side of one room. Their task is a sentence the agent does not see; with `--fixed-layout` it is the same in every episode. `--action-set full` gives the agent all 7 MiniGrid actions in any environment.

The workflow `run_large_minigrid_experiments.yml` runs the three Double DQN agents on one of these (inputs: `environment`, `size`, `action_set`, `num_seeds`, `total_timesteps`, `max_steps`). **Cost.** The observation is the whole grid, so time and memory grow with the number of cells, most for the learned-penalty agent (two agents, and a penalty network that reads four copies of the observation for every action). Measured locally on one CPU thread: the baseline takes 6 ms per step on DoorKey 20×20; the learned-penalty agent 14 ms per step outside the penalty network's turns and 40 to 70 ms inside them on 20×20, 20 and 72 ms on 30×30, 100 and 223 ms on 50×50. A GitHub job ends after 6 hours, so the workflow stops a training run after 5 h 40 min and still uploads and plots its curves. On 100×100 one replay-buffer array alone is 3.4 GB (the learned-penalty agent has four) and the run does not fit the 16 GB of a GitHub runner.

---

## Learned Penalty

The reward-shaped agent uses one fixed rule: `-1` in the reward when nothing changed. The learned-penalty agent
(`ddqn_learned_penalty.py`) lets a network decide the size of the penalty of every transition. Two agents run side
by side, each in its own copy of the environment, with a penalty network between them:

```
critic   a complete baseline agent: own environment, own epsilon-greedy actions, own replay buffer, ORIGINAL reward
penalty  [ s, s', s - s', s' - s, one-hot action ] → Linear(256) → ReLU → Linear(256) → ReLU → Linear(1) = score of the transition
         inside each state: penalty(s, s'_a) = -1 * (score_a - smallest score) / (largest score - smallest score)
         the action with the smallest score gets 0, the one with the largest gets -1, the others lie in between
actor    the agent that is evaluated: the reward-shaped agent with penalty(s, s') in place of the fixed rule;
         own environment, actions and replay buffer, which stores r + penalty(s, s')
```

- **The critic is the baseline, trained in parallel.** It chooses its own actions, learns from its own replay
  buffer and never sees a penalty or a transition of the actor, so nothing the actor or the penalty network does
  can damage it. One run therefore takes twice the environment steps of a baseline run.
- **The actor stands on its own.** Its TD target bootstraps from its own target network, never from the critic, and
  no weights are copied from the critic at any time.
- **Only current penalties in the actor's buffer.** The actor stores the shaped reward `r + penalty(s, s')`, as
  the reward-shaped agent does. Its penalties change at the start of each of its turns; at that moment its replay
  buffer is emptied, so it never learns from a transition that carries an older penalty. The buffer therefore holds
  at most the steps since the last change (10,000 during the turns), and the actor waits for one batch of new
  transitions before its first update of a turn.
- **Warm-up.** For the first 25% of training there is no penalty: the actor learns the original reward, as the
  critic does. The penalty network's first feedback then comes from a critic that already tells actions apart.
- **Then the penalty network and the actor train in turns** of 5,000 steps each, until 75% of training; after that
  the actor trains on to the end. In the penalty network's turn the actor still acts but does not train.
- **The penalty network's turn.** The network gives new penalties; the actor would act by the argmax of its
  Q-values under them; the critic's value of the action the actor then takes is what the network **maximises**, on
  the states of batches of the actor's replay buffer:
  - *The actor's Q-values under the new penalties* are `Q_actor(s, a) - old penalty(s, s'_a) + new penalty(s, s'_a)`.
    The actor was trained on rewards that held the old penalty, so its Q-value already contains it for the first
    step; it is taken out and the new one put in, otherwise the penalty would be counted twice.
  - *The argmax has no gradient*, so its soft version is used: the softmax of those values, `pi(a | s)`.
  - *The objective* is `sum over a of pi(a | s) * Q_critic(s, a)`, the critic's value of the actor's choice.
  - `s'_a` is the state that action `a` led to the last time one of the two agents took it in `s`, from a
    transition table of their transitions.
- **Penalties are rescaled inside each state; there is no regularisation term.** The objective above does not see
  the common level of the penalties (the softmax does not change when all actions of a state get the same
  penalty), so by itself it can end with nothing penalised (the agent is the baseline) or with everything penalised
  (a step cost, the baseline again). Three things must therefore hold: the penalties are not all 0, not all -1 and
  not all the same. They hold by construction:
  - The network gives every action of a state a score, and the scores of that state are rescaled:
    `size = (score - smallest score) / (largest score - smallest score)`, `penalty = -1 * size`. The smallest and
    largest are taken over the actions tried so far in that state.
  - In every state the action with the smallest score has no penalty (never a step cost), the one with the largest
    score has the full penalty (never "nothing penalised"), and so they are never all the same.
  - There is no weight and no threshold. The network only decides the order of the actions of a state and how the
    ones in between are spaced; the loss stays the critic's value alone.
  - When the scores of a state are all equal, or only one of its actions has been tried, no action is penalised.
  - The penalty of a step now depends on the other actions of its state, so `s'_a` of every action tried there is
    looked up when the step is stored.
  - It is strict: every state with two differently scored actions has one fully penalised action, also early on,
    and also in a state where no action deserves it.
  - Regularisation terms were tried in its place on 2026-12-09 / 10 and taken out before any GitHub run: on the
    share of penalised actions, on the norm of the penalties, and on a small variance or standard deviation of the
    penalties. In local runs on DoorKey each of them lost at least one of three runs (the agent stands still on a
    free no-op while a step of its path is penalised, or all penalties still become alike).
- **The input** is the two observation vectors and their difference both ways. The difference parts are all zeros
  exactly when the action changed nothing, which is what the manual rule tests for; the two observations let the
  network rate a transition differently depending on where it happens. The output layer starts with zero weights:
  all scores are equal at first, so no action is penalised until the network has learned to tell them apart.
- Earlier forms of the penalty network's training are replaced by this one. Until 2026-12-09 it was a policy
  gradient weighted by the critic's advantage of the step the actor took: in every run the network ended with one
  value for all transitions (1.00 in most runs, a step cost; 0.00 in the others). That loss pushed the transition
  taken towards more penalty only; the present one gives every action of the state a push in either direction.
- Three earlier designs of the agent are replaced by this one: a filter that subtracted the penalty from the Q-values at the
  moment of choice (the TD target bootstrapped on actions that were never executed, and the Q-values diverged); a
  single Q-network on the shaped reward (the penalty network's first updates ran against an untrained Q-network,
  and the wrong penalties corrupted the only Q-network there was); and a critic that learned from the actor's
  transitions, with the actor restarting from the critic's weights at each of its turns (when the actor lost the
  goal, the critic lost its data with it).

Details: [TECHNICAL.md, section 8](TECHNICAL.md#8-the-learned-penalty).

### On Atari

`dqn_atari_learned_penalty.py` runs the learned penalty on an Atari game with all 18 actions (many of which do the
same thing in a given game). It still has the first of the earlier designs: one Q-network, the Nature-DQN
convolutional network, trained on the original reward, a penalty network whose output is rounded to a penalty of 0
or 1, and the penalty subtracted from the Q-values at the moment of choice. Pixels force these differences from MiniGrid:

- **What "s - s'" is** (`--state-space`). `raw`: the frame action `a` would produce minus the current frame, rated by
  a small convolutional network. `vqvae`: the state is the discrete code of a VQ-VAE (one code per observation,
  trained once on random-policy frames), and the penalty network is the MLP above on `one_hot(code) - one_hot(next code)`.
- **Where `s'_a` comes from.** Frames never repeat, so a transition table on raw frames would never hit. In `raw`
  the frame of every action is taken from a copy of the emulator at every step (exact, since sticky actions are
  switched off, but 18 extra emulator steps per step: about 10x slower than the baseline). In `vqvae` the transition
  table of codes works as on MiniGrid.
- **Scale of the penalty.** Atari Q-values have no fixed range, so the penalty of 1 is measured in units of the
  Q-value spread of the state: `argmax over a of [Q(s, a) - penalty(s, s'_a) * (max_a Q - min_a Q)]`. A held-back
  action falls to or below the lowest Q-value; if every action is held back the choice is unchanged.
- The penalty network trains from the first episode with a positive return to the end of the epsilon decay (the
  first 10% of training); epsilon is not held before the first reward, since Atari rewards come at once.

The run also logs, at every greedy choice, which actions produce the same outcome as NOOP (the true no-ops of that
state) and the network's output for them against the other actions: this is the Atari counterpart of the stuck
curve. Workflow: **Run Atari Learned-Penalty Experiments** (game, state space, seeds and steps are its inputs).

### On MinAtar

`dqn_minatar_learned_penalty.py` is the cleanest test of the design between MiniGrid and Atari: a
[MinAtar](https://github.com/kenjyoung/MinAtar) game (Breakout, Freeway, Asterix, Seaquest or Space Invaders) has a
10×10 observation with a few binary channels and the same 6 actions in every game, of which each game uses only
some (Breakout uses `left` and `right`; `up`, `down` and `fire` do what `noop` does). No VQ-VAE is needed: the
penalty network reads the stacked channels `[s, s', s - s', s' - s]` directly, with the Q-network's own layers
(one 3×3 convolution with 16 filters, Linear(128), one output; the one-hot action is joined to the output of the convolution, and the learning rate is the Q-networks', 2.5e-4). The design is that of MiniGrid: a critic that is a baseline agent in
its own copy of the game, a penalty between 0 and -1 per transition (a MinAtar point is worth +1; the scores are
rescaled inside each state as on MiniGrid, and when every action leads to the same observation no action is penalised), an actor on the
shaped reward with its own game and replay buffer; no penalty for the first 25% of training, then turns of 10,000
steps until 75%, with the same training of the penalty network. `s'_a` of every action comes from a copy of the actor's game
object (exact, since sticky actions are switched off; about 3 ms per step). The DQN settings are those of the
MinAtar paper, with the square-root epsilon decay. In a random
state, the share of actions whose outcome equals `noop`'s is 67% in Breakout, 87% in Freeway, 40% in Asterix, 32%
in Seaquest and 59% in Space Invaders. Workflow: **Run MinAtar Learned-Penalty Experiments** (game, seeds and steps
are its inputs; 1M steps fit a GitHub job).

---

## Transfer Learning

The workflow **Run Transfer Learning Experiments** (`run_transfer_learning.yml`) asks whether an agent learns a new
layout faster, or more stably, when it starts from the networks of a run on another layout, and whether that helps
the two penalty agents more than the baseline. With `--fixed-layout` a seed is a layout (the map and the agent's
start cell), so "seed k → seed k+1" is a move to a layout the agent has not seen.

1. **Scratch.** Every agent is trained from scratch on Empty and on DoorKey, seeds 1 … N+1.
2. **Transfer.** Every agent is trained on seed k+1 of a target environment, started from its own scratch run on
   seed k of a source environment (`--load-model`), for k = 1 … N and the four combinations DoorKey → DoorKey,
   Empty → Empty (another layout of the same environment), DoorKey → Empty and Empty → DoorKey (the other
   environment).
3. **Plot.** `plot_transfer_learning.py` compares each transferred run with the scratch run of the same agent on the
   same target seed.

| Agent | What the transferred run starts from |
|---|---|
| Baseline DDQN | the Q-network |
| RS-DDQN | the Q-network; the manual penalty is a rule, so it applies in the target as it is |
| LP-DDQN | the actor's Q-network, the critic and the penalty network. The actor's reward carries the source's penalties from the first step (the first quarter of training is otherwise penalty-free); the penalty network is trained on the target from 25% of training on, as usual |

A network can only be moved between environments with the same actions, and Empty needs 3 and DoorKey 5. Both
environments therefore get the same ones, chosen by the `action_set` input: `doorkey` (default), the 5 actions of
DoorKey, of which `pickup` and `toggle` do nothing in Empty; or `full`, all 7 MiniGrid actions. In a local check on
DoorKey 6×6 with all 7 actions the reward-shaped agent never reached the goal from scratch on 2 of 5 layouts (the
baseline did on all 5), while with the 5 actions all three agents did on the layout tried; a transfer from a run
that failed says nothing about transfer. A transferred run starts at epsilon 0.3 instead of 1.0
and takes its first update after 10 steps instead of 2,000. It therefore explores less than a scratch run from the
start, for every agent alike: the gap between an agent's transferred and scratch curve is partly this, and the
comparison that isolates the penalties is between the transferred curves of the three agents. Inputs: `grid_size`,
`num_seed_pairs` (N; 1 = only seed 1 → seed 2) and `action_set`.

---

## Curriculum Learning

The workflow **Run Curriculum Learning Experiments** (`run_curriculum_learning.yml`) asks whether an agent learns the
20×20 grid better when the goal first lies near the agent's start and is moved away in steps than when it is trained
on the grid as it is. The training steps of a 20×20 run are split over four stages on the same 20×20 grid, every
stage starting from the networks of the stage before (`--load-model`, as in [Transfer Learning](#transfer-learning)):

| Stage | Goal | Starts from | Steps (default) |
|---|---|---|---|
| 1 | at 25 % of the way | scratch | 500,000 |
| 2 | at 50 % of the way | the networks of stage 1 | 500,000 |
| 3 | at 75 % of the way | the networks of stage 2 | 500,000 |
| 4 | in its own cell | the networks of stage 3 | 500,000 |
| reference | in its own cell | scratch | 2,000,000 (the four stages together) |

**Where the goal is put.** "The way" is a shortest path from the agent's start to the goal's own cell (the cell next
to the bottom-right corner), counted in cells; in DoorKey it leads through the door. With
`--goal-distance-fraction F` the goal is moved to the cell at the share F of that path (`GoalDistanceWrapper` in
`src/dqn_common.py`), or to the next free cell of the path if that one holds the key or the door. Nothing else
changes: walls, door, key, the agent's start, the step limit, the reward and the length of the observation are those
of the plain run, so one network fits all stages, and with `--fixed-layout` a seed is one layout in all four stages
and in the reference. In DoorKey the first goals lie in the agent's own room, where neither the key nor the door is
needed; they come in at the stage whose goal lies behind the door, which depends on the layout. For seed 1 of DoorKey
20×20 the path has 45 cells and the goals of the four stages lie 11, 22, 34 and 45 cells from the start, the first in
the agent's room and the other three behind the door; for seed 2 (31 cells) the goal is behind the door from stage 3.

A stage keeps of the stage before what a transferred run keeps (the table above): the Q-network; for the learned
penalty also the critic and the penalty network, whose penalties the actor's reward carries from the first step of
the stage. Stages 2 to 4 start at epsilon 0.3 instead of 1.0 and with an empty replay buffer; in every stage epsilon
decays over 80 % of the stage to 0.1, the settings of a 20×20 grid.

Inputs: `environment` (DoorKey or Empty), `stage_timesteps` (the steps of the four stages, default
`500000,500000,500000,500000`; their sum is the length of the reference) and `num_seeds`. Every stage is a GitHub job
of its own with the 6-hour limit of a job; a stage that is stopped by it saves no networks, so the later stages of
that agent and seed fail. Measured locally on one CPU thread on 20×20, the learned-penalty agent takes 10 to 15 ms
per step outside the penalty network's turns and about 40 ms inside them: a 500,000-step stage of that agent takes
about 3 hours, and its 2,000,000-step reference about 11, so that reference is stopped near half of its steps and
its curve ends there. A stage waits for all runs of the stage before, so the whole workflow takes about four times
the learned-penalty agent's stage.

---

## Project Structure

```
Capabilities_In_Reinforcement_Learning/
├── src/
│   ├── dqn_common.py             # Shared DQN/DDQN trainer (configuration, wrappers, network, buffer, training loop, penalty network and transition table)
│   ├── dqn_vanilla.py            # Entry point: trains standard DQN (no double, no shaping)
│   ├── ddqn_baseline.py          # Entry point: trains Double DQN baseline (no shaping)
│   ├── ddqn_reward_shaping.py    # Entry point: trains Double DQN with stuck penalty
│   ├── ddqn_learned_penalty.py   # Entry point: Double DQN with a learned penalty (a critic that is a baseline agent of its own, a penalty network that decides each transition's penalty, an actor on the shaped reward)
│   ├── random_agent.py           # Entry point: runs a random action baseline
│   ├── dqn_vqvae_masked.py       # Double DQN with a VQ-VAE self-loop penalty (classic-control tasks)
│   ├── dqn_atari_vqvae_masked.py # Atari Double DQN (18 actions) with a VQ-VAE penalty for redundant actions
│   ├── dqn_atari_baseline.py     # Standard Atari Double DQN baseline (minimal action space)
│   ├── dqn_atari_learned_penalty.py  # Atari Double DQN (18 actions) with the learned penalty on raw frames or VQ-VAE codes, and its baseline
│   ├── dqn_minatar_learned_penalty.py  # MinAtar Double DQN with the learned penalty (s'_a from a copy of the game, no VQ-VAE), and its baseline
│   ├── plot_comparison.py        # Training curves: original return, shaped return, goal rate
│   ├── plot_state_action_freq.py # Evaluation heatmaps: visited cells and preferred actions
│   ├── plot_training_action_freq.py  # JSON report of the irrelevant actions taken during training
│   ├── plot_q_values.py          # Draws the Q-values of two agents as heatmaps & a bar chart (learned penalty: the action it takes is written in the cell)
│   ├── plot_learned_penalty.py   # The learned penalty over training (stuck, moving and greedily chosen transitions, its loss), penalty maps on the grid; stuck rate and episode length of every agent
│   ├── plot_game_learned_penalty.py # Atari and MinAtar: return and episode length of every agent, the return of every seed; the penalty network's outputs, shares and loss
│   ├── plot_penalty_snapshot.py  # MiniGrid and MinAtar: one snapshot from the middle of training, states of one episode drawn on the grid, each with the penalty of every action
│   ├── plot_transfer_learning.py # Transfer learning: every agent on a target layout, started from a run on another layout against started from scratch
│   ├── plot_curriculum_learning.py # Curriculum learning: every agent over the four goal distances against trained from scratch
│   ├── statistical_analysis.py   # Paired Wilcoxon test: reward shaping vs baseline across seeds
│   └── architecture_diagram.py   # Draws the architecture figure of the VQ-VAE agent
├── .github/workflows/
│   ├── run_experiments.yml       # Baseline vs reward shaping on both envs
│   ├── run_learned_penalty_experiments.yml   # Baseline vs manual penalty vs learned penalty
│   ├── run_large_minigrid_experiments.yml    # The same three agents on DoorKey NxN, PutNextLocal, UnlockPickup, Maze 4 / 9 Rooms of a chosen size
│   ├── run_transfer_learning.yml             # Transfer learning: the three agents moved to another seed of the same or of the other environment (Empty, DoorKey)
│   ├── run_curriculum_learning.yml           # Curriculum learning: the three agents on 20x20 with the goal moved away from the start in four stages, against from scratch
│   ├── run_q_value_visualization.yml         # Visualizing Q values: baseline vs reward shaping
│   ├── run_atari_learned_penalty.yml         # Atari: baseline vs learned penalty on raw frames and/or VQ-VAE codes
│   └── run_minatar_learned_penalty.yml       # MinAtar: baseline vs learned penalty
├── hpc/ozstar/                   # SLURM scripts for the Atari runs
├── requirements.txt              # Python dependencies (MiniGrid)
├── requirements_atari.txt        # Python dependencies of the Atari trainers (gymnasium 1.x, ale-py, opencv)
├── requirements_minatar.txt      # Python dependencies of the MinAtar trainer
├── README.md                     # This file
├── TECHNICAL.md                  # Detailed technical reference
├── results/                      # Training output (CSV logs, model weights, configs); not committed
└── plots/                        # Plots committed by the workflows, one timestamped folder per run
    ├── architecture/             # draw.io diagrams: reward_shaping.drawio (the reward-shaped agent), learned_penalty_actor_critic.drawio (critic, penalty network, actor and their schedule), architecture.drawio (VQ-VAE agent)
    ├── plots_learned_penalty_<env>_<grid>_<timestamp>/
    │   ├── reward_comparison/    # Training curves (per seed & mean over seeds) + evaluation heatmaps
    │   ├── visualizing_q_values_manual_penalty/    # Q-value heatmaps: baseline vs reward shaping
    │   ├── visualizing_q_values_learned_penalty/   # Q-value heatmaps: baseline vs learned penalty (the actor)
    │   ├── action_freq/          # Irrelevant-action report
    │   └── learned_penalty/      # The learned penalty over training and on the grid (penalty maps); stuck rate and episode length of every agent
    ├── plots_transfer_learning_<grid>_<action set>_actions_<timestamp>/       # Transfer learning: transferred against from scratch, per agent and kind of transfer
    ├── plots_curriculum_learning_<environment>_<timestamp>/                   # Curriculum learning: the four stages against the run from scratch, per agent
    ├── plots_atari_learned_penalty_<game>_<timestamp>/   # Atari: return, episode length, penalty outputs, shares and loss
    └── plots_minatar_learned_penalty_<game>_<timestamp>/ # MinAtar: the same figures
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
| Run Atari Learned-Penalty Experiments | Double DQN baseline (18 actions), learned penalty on raw frames and/or VQ-VAE codes | the learned penalty on one Atari game; inputs: game, state space, seeds, steps (jobs stop after 6 hours; long runs go to `hpc/ozstar/`) |
| Run MinAtar Learned-Penalty Experiments | Double DQN baseline, learned penalty | the learned penalty on one MinAtar game without a VQ-VAE; inputs: game, seeds, steps (1M by default) |
| Run Transfer Learning Experiments | Double DQN baseline, reward shaping, learned penalty, each from scratch and from its run on another layout | whether a trained agent learns another seed of Empty or DoorKey, or the other environment, faster and more stably; inputs: grid size, number of seed pairs, action set |
| Run Curriculum Learning Experiments | Double DQN baseline, reward shaping, learned penalty, each on 20×20 with the goal at 25 %, 50 %, 75 % and 100 % of the way from the agent's start one after the other, and on 20×20 from scratch | whether the steps of a 20×20 run are better spent on a curriculum that moves the goal away from the start; inputs: environment, steps of the four stages, number of seeds |

### Locally

Training length and, for the DQN agents, exploration are set by the grid size in the environment name.

```powershell
# Train the agents on one environment
python src/ddqn_baseline.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout
python src/ddqn_reward_shaping.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout
python src/ddqn_learned_penalty.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 1 --fixed-layout

# Transfer learning: the same agent on another layout (seed 2), started from the networks of its seed-1 run
python src/ddqn_learned_penalty.py --env-id MiniGrid-DoorKey-6x6-v0 --seed 2 --fixed-layout --exp-name ddqn_learned_penalty_from_DoorKey --load-model "results/<folder of the seed-1 run>/q_net.pt"

# Curriculum learning: the goal a quarter of the way from the agent's start, then half of the way from the networks of that run
python src/ddqn_baseline.py --env-id MiniGrid-DoorKey-20x20-v0 --seed 1 --fixed-layout --total-timesteps 500000 --goal-distance-fraction 0.25 --exp-name ddqn_baseline_curriculum_stage1
python src/ddqn_baseline.py --env-id MiniGrid-DoorKey-20x20-v0 --seed 1 --fixed-layout --total-timesteps 500000 --goal-distance-fraction 0.5 --exp-name ddqn_baseline_curriculum_stage2 --load-model "results/<folder of the stage-1 run>/q_net.pt"

# Training curves
python src/plot_comparison.py --env-id MiniGrid-DoorKey-6x6-v0

# Learned penalty: its curves over training, and the Q-values with the actions the agent takes
python src/plot_learned_penalty.py --env-id MiniGrid-DoorKey-6x6-v0
python src/plot_q_values.py --env-id MiniGrid-DoorKey-6x6-v0 --compare ddqn_baseline ddqn_learned_penalty --label-a "Baseline DDQN" --label-b "LP-DDQN (learned penalty)"

# Atari (needs requirements_atari.txt): the baseline and the two learned-penalty agents, then their plots
python src/dqn_atari_learned_penalty.py --env-id ALE/DemonAttack-v5 --agent ddqn_baseline --seed 1 --total-timesteps 100000
python src/dqn_atari_learned_penalty.py --env-id ALE/DemonAttack-v5 --agent ddqn_learned_penalty --state-space raw --seed 1 --total-timesteps 100000
python src/dqn_atari_learned_penalty.py --env-id ALE/DemonAttack-v5 --agent ddqn_learned_penalty --state-space vqvae --seed 1 --total-timesteps 100000
python src/plot_game_learned_penalty.py --env-id ALE/DemonAttack-v5

# MinAtar (needs requirements_minatar.txt): the baseline and the learned-penalty agent, then their plots
python src/dqn_minatar_learned_penalty.py --game breakout --agent ddqn_baseline --seed 1
python src/dqn_minatar_learned_penalty.py --game breakout --agent ddqn_learned_penalty --seed 1
python src/plot_game_learned_penalty.py --env-id minatar_breakout
```

---

## Outputs

### Results Directory
Each training run creates a timestamped folder under `results/`:
```
results/MiniGrid-DoorKey-6x6-v0__ddqn_learned_penalty__1__1718300000/
├── config.json           # All hyperparameters used
├── episodes.csv          # Per-episode: original return, shaped return, length, goal reached, epsilon
├── metrics.csv           # Per-interval: TD loss, Q-values, stuck rate, mean penalty; learned penalty: the penalty size for stuck, moving and greedily chosen transitions, its loss, the critic's TD loss, Q-value and goal rate
├── critic_net.pt         # Learned penalty only: the critic, a baseline agent trained beside the actor (q_net.pt is then the actor)
├── q_net.pt              # Saved Q-network weights
├── state_action_counts*.npy   # How often each action was taken in each cell, direction and task stage
├── penalty_net.pt        # Learned penalty only: the trained penalty network
├── penalty_snapshot.npz  # Learned penalty only: a picture of the state, and the scores and penalties of all its actions, for up to 30 steps of one episode from the middle of training
└── transition_table.npz  # Learned penalty only: what every action did in every state the agent visited
```

### Learned-Penalty Plots
Paths are relative to the run folder `plots/plots_learned_penalty_<env>_<grid>_<timestamp>/`.
- `learned_penalty/learned_penalty_values.png` — the mean penalty size (0 to 1; the penalty is -1 times it) of the agent's recent transitions that changed nothing, for its recent moving transitions and for those it chose greedily, over training; the dashed lines mark the end of the warm-up and the end of the turns. The greedy curve should stay low if the actor avoids what the network penalises.
- `learned_penalty/learned_penalty_loss.png` — the loss of the penalty network.
- `learned_penalty/stuck_rate_by_agent.png`, `episode_length_by_agent.png` — the share of steps that changed nothing and the episode length of the three agents over training.
- `learned_penalty/<env>_penalty_map_seed<k>[_stage].png` — the trained network on every action the agent tried in every state, drawn on the grid: one mark per action (arrow = forward, bar = forward blocked, triangle = turn, diamond = pickup, square = toggle), coloured by the penalty size (rescaled inside each state, as in training); one panel per facing direction, one figure per task stage (DoorKey: `initial`, `key_picked`, `door_opened`). This shows which transitions are penalised where.
- `learned_penalty/<env>_penalty_snapshot_seed<k>.png` — one snapshot from the middle of training, for the lowest seed only: up to 8 different states of the first episode the actor starts in the second half of training, each drawn as a picture of the grid (MinAtar: the observation, one colour per object) with one bar per action under it: the penalty size after the rescaling inside the state, with the raw score of the penalty network written beside it. The action the actor took is marked in blue (`(random)` in the title when it was not the greedy one); `not tried yet` is an action whose next state was not known yet.
- `visualizing_q_values_learned_penalty/q_values/...` — `max_a Q(s, a)` of the baseline and the learned-penalty agent for every free cell and facing direction, with the argmax action written in the cell.
- `reward_comparison/<env>_test_seed<k>_q_values.png` — visited cells and actions of evaluation episodes.

### Transfer-Learning Plots
In `plots/plots_transfer_learning_<grid>_<action set>_actions_<timestamp>/`, one panel per kind of transfer (DoorKey → DoorKey,
Empty → Empty, DoorKey → Empty, Empty → DoorKey), mean over the seed pairs:
- `transfer_goal_rate.png`, `transfer_episodic_return.png` — goal rate and original return on the target over training, per agent: transferred (solid) and from scratch on the same target seeds (dashed).
- `transfer_gain.png` — per kind of transfer and agent, transferred against from scratch: the difference in the mean goal rate over training (the area under the goal-rate curve), and the steps saved until the goal rate first reaches 0.9 (a run that never reaches it counts as the whole training length). One dot per seed pair.
- `transfer_learned_penalty.png` — the penalty size the learned-penalty agent's network gives the transitions that change nothing and the moving ones, on the target: transferred against from scratch. If the network brought from the source rates the two kinds apart from step 0, the learned penalty itself has transferred.
- `transfer_summary.csv` — one row per run: the goal rate in the first tenth of training (the head start), the mean goal rate over training, the steps until the goal rate first reaches 0.9, the goal rate of all episodes after that (below 0.9: the agent lost the goal again), and the goal rate in the last quarter.

### Curriculum-Learning Plots
In `plots/plots_curriculum_learning_<environment>_<timestamp>/`, over all training steps (the four stages one after
the other, their starts marked by dotted lines), mean over the seeds:
- `curriculum_goal_rate.png`, `curriculum_episodic_return.png` — one panel per agent: goal rate and original return of the curriculum (in every stage for the goal of that stage) and of the run from scratch (grey, dashed). Only the last stage has the goal of the reference.
- `curriculum_target_goal.png` — the goal rate with the goal in its own cell only, all agents in one panel: the last stage of the curriculum (solid) and the run from scratch (dashed).
- `curriculum_learned_penalty.png` — the penalty size the learned-penalty agent's network gives the transitions that change nothing and the moving ones, over the stages and from scratch: whether the network carried from stage to stage still separates the two kinds.
- `curriculum_summary.csv` — one row per run (agent, seed, stage or reference, goal distance): steps, last logged step (far below the steps: the run was stopped by the time limit), number of episodes, goal rate of all episodes and of those in the last quarter of the run.

### Atari and MinAtar Learned-Penalty Plots
In `plots/plots_atari_learned_penalty_<game>_<timestamp>/` or `plots/plots_minatar_learned_penalty_<game>_<timestamp>/`,
mean over seeds with a one-standard-deviation band:
- `episodic_return.png`, `episode_length.png` — moving averages over 20 episodes, one curve per agent.
- `episodic_return_per_seed.png` — the same return curves before averaging: one panel per seed, one curve per agent, all panels on the same axes.
- `learned_penalty_values.png` — one panel per learned-penalty agent: the network's output for a transition that changes nothing (Atari: the zero input; MinAtar: the mean over the transitions made that changed nothing), for the transitions the agent made, for the actions whose outcome equals NOOP's (the true no-ops of the state) and for the other actions; MinAtar also for the transitions chosen greedily. On Atari the penalty is 1 above the dotted 0.5 line; on MinAtar the penalty is -1 times the output. The no-op curve should rise and the other one stay low if the network learns the rule.
- `learned_penalty_shares.png` — at greedy choices: the share of actions with NOOP's outcome, and on Atari the share held back and the share of choices the penalty changed.
- `learned_penalty_loss.png` — the loss of the penalty network.
- `minatar_<game>_penalty_snapshot_seed<k>.png` (MinAtar only) — the snapshot from the middle of training described above, for the lowest seed.

---

## Key Design Decisions

1. **Exploration grows with the grid size, and stays high for most of the decay:** On 6×6 and 8×8 grids epsilon decays to 0.01 over the first half of training; on 10×10 grids more slowly, over 80% of training, down to 0.1. In every environment the decay follows a square root, `(1 - progress) ** 0.5`, which keeps epsilon above a straight line all the way, because the goals are found by exploration, not by the half-trained Q-values.

2. **FullyObsWrapper:** MiniGrid's default 7×7 partial view makes it a POMDP. Since our networks have no memory (no LSTM/attention), they cannot solve POMDPs. Full observability converts it to a standard MDP.

3. **Direction appended to observation:** The flattened grid image is followed by the agent's facing direction as a one-hot vector, because knowing which way you face is crucial for deciding whether to turn or move forward.

4. **Environment reward for logging, shaped reward for learning:** A penalty, manual or learned, is only added to the reward the agent learns from. The comparison plots use the original environment reward, ensuring fair comparison; the shaped return is logged separately.

5. **Task-specific action subsets:** Removing irrelevant actions (like `drop` in Empty) shrinks the action space and accelerates learning.

6. **DQN vs DDQN:** A DQN entry-point script chooses the TD target: `dqn_vanilla.py` uses standard DQN (`max_a Q_target`), the `ddqn_*.py` scripts use Double DQN (online selects, target evaluates). This allows direct comparison of Q-value overestimation.

7. **Fixed replay buffer:** The buffer holds 30,000 transitions for every grid size.

8. **One place for hyperparameters:** every constant is set once, in the configuration section of the trainer (`src/dqn_common.py`), and not through command-line arguments or workflow inputs.

9. **Learned penalty with a separate critic:** The learned-penalty agent keeps a critic that is a complete baseline agent: its own copy of the environment, its own actions, its own replay buffer and the original reward only, so that no penalty, right or wrong, and no behaviour of the actor can damage the values the penalty network is judged by. The actor has its own environment and replay buffer, bootstraps from its own target network and never receives the critic's weights; its buffer stores the shaped reward and is emptied whenever its penalties change. For the first 25% of training there is no penalty; then the penalty network and the actor train in turns of 5,000 steps until 75%, each frozen during the other's turn.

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
