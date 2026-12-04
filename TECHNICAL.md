# Technical Reference

This document explains how the code in this repository works: the reinforcement-learning setting, the environments,
how states and actions become vectors, the DQN / Double DQN agent, the penalties that discourage useless actions
("masking"), the policy-gradient (REINFORCE) agents, and the GitHub workflows that run the experiments. The
[README](README.md) gives the short overview and the commands.

The MiniGrid hyperparameters of the DQN agents live in the configuration section at the top of
[`src/dqn_common.py`](src/dqn_common.py). The settings that only the policy-gradient agents have live in the one at
the top of [`src/pg_common.py`](src/pg_common.py), which imports the shared ones from `dqn_common.py`. The values
quoted here are copies of those constants.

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
10. [Policy-gradient agents](#10-policy-gradient-agents)
11. [GitHub workflows and the HPC launcher](#11-github-workflows-and-the-hpc-launcher)
12. [Outputs](#12-outputs)
13. [File map](#13-file-map)

---

## 1. The question the project asks

An agent wastes much of its exploration on actions that do nothing useful in the state it is in: walking into a
wall, "picking up" when nothing is in front of it, two buttons that have the same effect. The project studies how an
agent can learn which actions are useless in which state, and how to steer it away from them.

In the DQN experiments the steering is done through a **penalty**. With the manual rule a useless transition
receives a negative reward, so its Q-value drops and the greedy policy stops choosing it; the learned penalty is
instead subtracted from the Q-values at the moment the agent chooses its action. The policy-gradient agents have no
Q-values; there the shaping changes the weight an action gets in the policy-gradient loss. The agents differ in
where the penalty comes from:

| Source of the penalty | Agent | Script |
|---|---|---|
| none | Double DQN baseline | `src/ddqn_baseline.py` |
| a fixed rule: the observation did not change | reward-shaped Double DQN | `src/ddqn_reward_shaping.py` |
| a second network that reads the change $s - s'$ of a transition, trained by a policy gradient on the original reward with the Q-network as critic; it filters the Q-values instead of entering the reward | learned-penalty Double DQN | `src/ddqn_learned_penalty.py` |
| a VQ-VAE: the discrete code of the state did not change | VQ-VAE "masked" agents | `src/dqn_vqvae_masked.py`, `src/dqn_atari_vqvae_masked.py` |
| none | policy-gradient (REINFORCE) baseline | `src/pg_baseline.py` |
| a fixed rule: the observation did not change | reward-shaped policy gradient | `src/pg_reward_shaping.py` |

---

## 2. Reinforcement-learning background

**Markov decision process.** At every step the agent is in a state $s$, takes an action $a$, receives a reward $r$
and moves to a next state $s'$. The return is the discounted sum of rewards
$G = r_0 + \gamma r_1 + \gamma^2 r_2 + \dots$ with discount factor $\gamma$ (0.95 for the DQN agents on MiniGrid;
the policy-gradient agents sum the rewards without a discount).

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

**Policy gradient (REINFORCE)** (the `pg_*.py` scripts). Instead of learning $Q$, a network gives the probability
$\pi_\theta(a \mid s)$ of every action directly, and the agent samples its actions from it. For an episode of $T$
steps, the gradient of the expected sum of rewards $J$ is estimated by

$$\nabla_\theta J \approx \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, \sum_{k=t}^{T-1} r_k$$

The inner sum is the reward-to-go of step $t$: an action is weighted by the rewards that followed it, because the
rewards received before it cannot have been caused by it. A step along this gradient raises the probability of an
action whose reward-to-go was positive and lowers it when the reward-to-go was negative. There is no replay buffer,
no target network and no epsilon; [section 10](#10-policy-gradient-agents) gives the details.

**Terminated versus truncated.** An episode ends either because the goal was reached (`terminated`) or because the
step limit was hit (`truncated`). Only `terminated` is stored in the buffer: when an episode is cut by the step limit,
$s'$ is an ordinary state and the target must still bootstrap from it. The policy-gradient agents do not bootstrap:
for them both kinds of ending close the episode, and the rewards are summed up to its last step.

---

## 3. Environments

The main experiments use two [MiniGrid](https://minigrid.farama.org/) grid worlds, each at three sizes.

| Environment | Task | Agent actions |
|---|---|---|
| `MiniGrid-Empty-Random-{6x6, 8x8, 10x10}-v0` | An empty room. Reach the goal in the bottom-right corner; the agent starts at a random cell. | left, right, forward |
| `MiniGrid-DoorKey-{6x6, 8x8, 10x10}-v0` | A wall with a locked door splits the room. Pick up the key, open the door, reach the goal. | left, right, forward, pickup, toggle |

MiniGrid ships only some of these sizes. `dqn_common.py` registers the missing ones
(`Empty-Random-8x8`, `Empty-Random-10x10`, `DoorKey-10x10`) with gymnasium when it is imported. `pg_common.py`
imports it and builds its environment with the same `make_env`.

**Grid size.** The size counts the outer wall ring, so a 6×6 grid has a 4×4 interior. Coordinates $(x, y)$ start at
the top-left corner; $x$ grows to the right and $y$ grows downwards.

**Fixed layout.** With `--fixed-layout` the environment is reset with the same seed at the start of every episode,
so the walls, the key, the door and the agent's start cell are identical in every episode of a run. Different seeds
give different layouts. All four GitHub workflows use this flag. Without it the layout changes every episode.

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
[section 7](#7-the-agents). The shaped policy-gradient agent changes the weight of an action instead, also only for
learning; see [section 10](#10-policy-gradient-agents).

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

The Q-network has one output per agent action: 3 in Empty, 5 in DoorKey. `--action-set full` gives all seven. The
policy network of the policy-gradient agents has the same outputs, one logit per agent action.

The agent's **direction** is a number 0–3: 0 = East (right), 1 = South (down), 2 = West (left), 3 = North (up).
`left` lowers it by one and `right` raises it by one, modulo 4.

Several actions can leave the state unchanged: `forward` into a wall or the closed door, `pickup` with nothing in
front, `toggle` with no door in front. These are the "useless" transitions the penalties target.

---

## 5. States and their vector representations

The Q-network reads a dense observation vector, built as follows. The policy network of the policy-gradient agents
reads the same vector, and the penalty network of the learned-penalty agent reads the difference of two of them
([section 8](#8-the-learned-penalty)).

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
observation (112 / 196 / 304) -> Linear(256) -> ReLU -> Linear(256) -> ReLU -> Linear(number of actions)
```

The policy network of the policy-gradient agents ([section 10](#10-policy-gradient-agents)) has the same layers;
its outputs are action logits instead of Q-values.

**Fixed hyperparameters of the DQN agents:**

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

The policy-gradient scripts call the same `parse_args`, so they train for the same number of steps. They have no
epsilon, and the two epsilon columns do not apply to them.

**One step of the loop** (`train` in `dqn_common.py`):

1. Compute $\epsilon$ and choose an action epsilon-greedily from $Q_\theta$ (the learned-penalty agent first subtracts
   its penalties, [section 8.2](#82-choosing-an-action)).
2. Count the (cell, direction, action, stage) visit for the frequency plots.
3. Step the environment and note whether the observation changed.
4. Compute the penalty of the transition, depending on the agent ([section 7](#7-the-agents)).
5. Store the transition in the replay buffer.
6. At the end of an episode, write one row to `episodes.csv` and reset the environment.
7. Every 10 steps, after the first 2,000: sample a batch, build the TD target, take one Adam step on the TD loss
   (the learned-penalty agent skips this during a turn of the penalty network, [section 8.3](#83-training-the-penalty-network-a-policy-gradient-with-the-q-values-held-fixed)).
8. Every 264 steps: copy $Q_\theta$ into the target network.
9. Every 1,000 steps: write one row to `metrics.csv`.

**Reproducibility.** `--seed` seeds Python, NumPy, PyTorch and the environment's action sampler. The same seed also
fixes the layout when `--fixed-layout` is set. The policy-gradient agents sample their actions with PyTorch's
random generator, which the same seed fixes.

---

## 7. The agents

All DQN agents share the loop above. An entry script only chooses the TD target and the penalty type. The two
policy-gradient agents have their own loop in `pg_common.py` ([section 10](#10-policy-gradient-agents)).

| Script | TD target | Penalty |
|---|---|---|
| `random_agent.py` | – | – (uniformly random actions; the performance floor) |
| `dqn_vanilla.py` | standard DQN | none |
| `ddqn_baseline.py` | Double DQN | none |
| `ddqn_reward_shaping.py` | Double DQN | `PENALTY` $= -1$ added to the reward whenever the observation did not change |
| `ddqn_learned_penalty.py` | Double DQN | none in the reward; the learned penalty $\rho(s, s'_a) \in \{0, 1\}$ is subtracted from the Q-values when the action is chosen ([section 8](#8-the-learned-penalty)) |
| `pg_baseline.py` | – (REINFORCE, [section 10](#10-policy-gradient-agents)) | none |
| `pg_reward_shaping.py` | – (REINFORCE) | `PENALTY` $= -1$ added to the reward whenever the observation did not change |

**Two returns are logged for every episode.**

- `episodic_return`: the sum of the original reward only. Agents are compared on this.
- `shaped_episodic_return`: the sum of original reward plus penalty, which is what the agent is trained on. It
  equals `episodic_return` for agents without a penalty in the reward (this includes `ddqn_learned_penalty.py`
  and `pg_baseline.py`).

**The manual ("stuck") penalty.** `ddqn_reward_shaping.py` compares the observation before and after the step. If
they are identical, the action had no effect, and $-1$ is added to the stored reward. It needs no knowledge of the
environment, but it can only detect transitions that change nothing at all.

---

## 8. The learned penalty

`ddqn_learned_penalty.py` replaces the fixed rule of the manual penalty by a second network. It differs from the
reward-shaped agent in three ways:

- The Q-network is trained on the **original** reward only, exactly as the baseline. A learned penalty is a number
  that keeps changing while it is learned; mixed into the reward, it would stop the Q-network from ever settling on
  the expected original return.
- The penalty acts when the agent chooses its action: it is subtracted from the Q-values, as a filter on top of them.
- The penalty network is trained by a policy gradient on the original reward, with the Q-network as critic, in
  turns with the Q-network.

The code is in [`src/dqn_common.py`](src/dqn_common.py): the classes `TransitionPenaltyNetwork` and
`TransitionTable`, the function `penalties_of_all_actions`, and the learned-penalty branches of `train`.

### 8.1 The penalty network and the transition table

**The penalty network** (`TransitionPenaltyNetwork`) reads the change that a transition made to the observation and
gives one number in (0, 1); rounded, it is the penalty of that transition:

```
observation of s - observation of s' (112 / 196 / 304) -> Linear(256) -> ReLU -> Linear(256) -> ReLU -> Linear(1) -> sigmoid = output in (0, 1)
```

$$q_\eta(s, s') = \sigma\big(\text{logit}_\eta(s - s')\big) \in (0, 1), \qquad \rho_\eta(s, s') = \operatorname{round}\big(q_\eta(s, s')\big) \in \{0, 1\}$$

- The input is the difference of two observation vectors of [section 5.1](#51-observation-vector-input-of-the-q-network).
  It is all zeros exactly when the action changed nothing, which is what the manual penalty tests for; a move or a
  turn changes a few entries.
- The network has one output and never sees an action: it rates changes, it does not choose.
- The penalty is the output rounded: 1 when the output is above 0.5 (the action is held back), else 0. A penalty
  of 1 outweighs any difference between Q-values, which lie in $[-0.2, 1]$ (the discounted return of $-0.01$ per
  step for ever is $-0.2$; the step onto the goal is worth $1$). The rounding matters: the Q-values of the actions
  of one state differ by only 0.01 to 0.05, so an unrounded penalty would flip the choice with every small
  difference the network makes between two ordinary moves. (That is what happened in a first version with the
  unrounded output: the penalties of stuck and of moving transitions never separated, yet they changed the
  greedy choice in 40 to 90 % of the steps and made the agent far worse than the baseline.) Rounding has a zero
  gradient everywhere; the straight-through estimator is used: the value passed on is the rounded penalty, the
  gradient is that of the output $q_\eta$.
- The hidden layers start as the Q-network's do. The output layer starts with zero weights and the bias
  `PENALTY_INITIAL_LOGIT` $= -2$, so every output starts at $\sigma(-2) = 0.12$ whatever its input, and every
  penalty at 0: the untrained network leaves the agent's choices as they are.

**The transition table** (`TransitionTable`). The penalty of an action needs the state $s'_a$ it leads to, which is
not known before the action is taken. The agent therefore remembers what every action did in every state it visited:
after every step, the pair (observation of $s$, $a$) is mapped to the observation of $s'$. MiniGrid is deterministic,
so a transition seen once is known for good. An action the agent has never taken in a state has no entry; its penalty
is then 0, the most hopeful value, so that it is not held back from being tried. With a fixed layout the table holds
at most (number of states) × (number of actions) entries. It is saved as `transition_table.npz`, so that the plots
can rebuild the agent's choices.

### 8.2 Choosing an action

$$a = \arg\max_a \big[\, Q_\theta(s, a) - \rho_\eta(s, s'_a) \,\big]$$

with the same epsilon-greedy exploration as every other DQN agent. The Q-values judge the actions by the original
return; the penalties hold back the actions whose last outcome the penalty network rates badly. The reward stored in
the replay buffer and the TD target are the original ones, as for the baseline.

### 8.3 Training the penalty network: a policy gradient with the Q-values held fixed

argmax has no gradient. For training, the choice is read as a policy: the softmax of the same numbers,

$$\pi_\eta(a \mid s) = \operatorname{softmax}_a\big(Q_\theta(s, \cdot) - \rho_\eta(s, s'_\cdot)\big)$$

The Q-values are plain numbers in it (stop-gradient): this loss never reaches the Q-network, and the only way the
penalty network can raise the probability of an action is to lower its penalty, or to raise the penalties of the
other actions of that state.

**The objective** is the original return, and the Q-network is the critic that judges every step. At the end of an
episode of $T$ steps (in penalty turns only, see below) every step gets as its advantage the one-step TD error of the
original reward:

$$A_t = r_t + \gamma \, V_\theta(s_{t+1}) - V_\theta(s_t), \qquad V_\theta(s) = \max_a Q_\theta(s, a)$$

with $V_\theta(s_{t+1}) = 0$ after the step onto the goal (an episode cut by the step limit goes on from $s_T$, as
for the TD target). The advantage is about 0 for a step that did what the Q-network expected, and negative for a
step that did worse. A step that changes nothing has $s_{t+1} = s_t$, so its advantage is
$-0.01 - (1 - \gamma) \, V_\theta(s_t)$: negative in every state worth more than $-0.2$, whatever the Q-network's
errors are. (A first version used REINFORCE's Monte-Carlo return $G_t$ with $V_\theta(s_t)$ as baseline. Early in a
run the Q-network overestimates the poor policy by about 0.6, so every step had a strongly negative advantage and the
penalties random-walked; the one-step error cancels that bias because both of its value terms come from the same
network.)

**The step** is one Adam step (learning rate `PENALTY_LR`, gradient clipped to norm 10) on the policy-gradient
loss, averaged over the steps of the episode so that long and short episodes count the same:

$$L_{\text{penalty}}(\eta) = -\frac{1}{T} \sum_{t=0}^{T-1} A_t \, \log \pi_\eta(a_t \mid s_t)$$

**What it does to one penalty.** The derivative of $\log \pi_\eta(a_t \mid s_t)$ with respect to the output
$q_\eta$ of an action $a$ (through the straight-through estimator) is $-\big(1[a = a_t] - \pi_\eta(a \mid s_t)\big)$.
A step with a negative advantage therefore raises the output of the action that was taken and lowers the outputs of
the other actions of that state; a positive advantage does the opposite. Every transition that changes nothing has
the same input (all zeros) and so the same output, which collects the pushes of every stuck step; once it passes
0.5, every such action is held back at once. In the penalty turns the penalty network takes one step at the end of
every episode, so the gradient is a sum over one episode only.

**Turns.** Both networks change the agent's choice. If both were trained at once, a change of the choice could not
be credited to either of them. So they are trained in turns:

1. Until the agent has reached the goal once, only the Q-network is trained, as in the baseline: until then every
   original reward is negative and nothing tells good actions from bad ones. The penalty network keeps its starting
   weights, which do not change the choices.
2. From the first goal on, while $\epsilon$ decays, the two networks take turns of `TURN_EPISODES` $= 10$ episodes
   each, the penalty network first. In a penalty turn the Q-network takes no gradient step and the penalty network
   takes one policy-gradient step at the end of every episode. In a Q-network turn the Q-network takes its usual
   step every 10 environment steps and the penalty network is frozen.
3. Once $\epsilon$ has reached its end value, the penalty network is frozen for good and the Q-network trains at
   every step again, as the baseline does.

The agent keeps acting, exploring and filling the replay buffer in both kinds of turn. During the decay the
Q-network therefore gets about half the gradient steps of the baseline.

**Why the penalty network stops learning with the exploration.** Its information comes from the random actions:
a stuck action that is tried gets a negative advantage, which raises the shared output of all transitions that
change nothing. A greedy step only repeats what the Q-network already believes, and its advantage is the
Q-network's own small error. A policy gradient is maximised by a deterministic policy, and in return terms a
sideways or backward move is as bad as a stuck one; so if training went on, the small consistent pushes would in
time flag every alternative of the greedy path as well (in a test run without this rule the network ended with
almost every move flagged, which leaves the choice to the Q-values again). The decay phase is long enough to learn
the stuck rule, and the network is then kept.

### 8.4 What is recorded

`metrics.csv` has four extra columns for this agent, every 1,000 steps:

| Column | Content |
|---|---|
| `penalty_stuck` | the network's output $q_\eta$ for the all-zero input: every transition that changes nothing has this output, and the penalty is 1 when it is above 0.5 |
| `penalty_move` | the mean output $q_\eta$ of the agent's recent transitions that changed the observation |
| `penalty_changed_action_share` | the share of the recent greedy choices in which $\arg\max_a [Q - \rho]$ differed from $\arg\max_a Q$ |
| `penalty_loss` | the loss of the latest policy-gradient step |

The run folder also holds `penalty_net.pt` and `transition_table.npz`. `plot_learned_penalty.py` draws the four
columns over training; `plot_q_values.py` and `plot_state_action_freq.py` load the two files to show the choices
the agent makes, $\arg\max_a [Q(s, a) - \rho(s, s'_a)]$, rather than the argmax of its Q-values alone.

---

## 9. Masking

"Masking" in this project means discouraging the actions that are useless in a state. Two mechanisms exist in the
code, and only the first one removes actions outright.

**Hard restriction of the action set.** `MiniGridActionSubsetWrapper` removes the actions a task never needs
(`drop` and `done` everywhere; `pickup` and `toggle` in Empty). This is decided per environment by hand and does not
depend on the state.

**Soft masking through the reward.** No action is ever forbidden in a particular state. A useless transition
instead receives a negative penalty, which lowers the Q-value of that action in that state until the greedy policy
stops choosing it (the learned penalty is subtracted from the Q-values at the moment of choice instead). The three
penalty sources differ in how they decide that a transition is useless:

| Method | Rule | Works on |
|---|---|---|
| Manual stuck penalty | the observation is unchanged | MiniGrid |
| Learned penalty | a network reads the change $s - s'$ and is trained by a policy gradient on the original reward; it filters the Q-values ([section 8](#8-the-learned-penalty)) | MiniGrid |
| VQ-VAE penalty | the discrete code of the state is unchanged | classic control, Atari |

The policy-gradient agents of [section 10](#10-policy-gradient-agents) use the manual stuck penalty only.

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

In all penalised agents the logs report the original reward; the penalty changes only the reward used for
learning.

---

## 10. Policy-gradient agents

The two policy-gradient agents do not learn Q-values: they learn the policy itself, with REINFORCE. The trainer
is [`src/pg_common.py`](src/pg_common.py). The entry scripts call its `train` with a penalty type, and this is the
only difference between the agents:

| Script | `penalty_type` | Penalty added to the reward the policy learns from |
|---|---|---|
| `pg_baseline.py` | `"none"` | none: the policy maximises the original reward |
| `pg_reward_shaping.py` | `"stuck"` | `PENALTY` $= -1$ whenever the observation did not change ($s - s' = 0$) |

The environment, its reward, the action subset and the observation vector are those of sections 3 to 5.

**Policy network** (`PolicyNetwork`): the layers of the Q-network
([section 6](#6-the-q-network-and-the-training-loop))

```
observation (112 / 196 / 304) -> Linear(256) -> ReLU -> Linear(256) -> ReLU -> Linear(number of actions) = one logit per action
```

The outputs are logits, not Q-values. The policy is their softmax:

$$\pi_\theta(a \mid s) = \operatorname{softmax}\big(\text{logits}_\theta(s)\big)_a$$

**Choosing an action.** Every action is sampled from $\pi_\theta(\cdot \mid s)$, at every step of training. There
is no epsilon and no argmax: the agent explores because its actions are drawn at random from the policy.

**The shaped reward.** The agent learns from whole episodes. Let an episode have $T$ steps, with state $s_t$,
action $a_t$, next state $s_{t+1}$ and original reward $r_t$ at step $t = 0, \dots, T-1$. Every step also gets a
penalty $p_t$, which is zero or negative:

| Agent | $p_t$ |
|---|---|
| `pg_baseline.py` | $0$ |
| `pg_reward_shaping.py` | $-1$ if the observation of $s_{t+1}$ equals that of $s_t$, else $0$ |

The shaped reward of a step is $r_t + p_t$. The $-1$ is the constant `PENALTY` of `dqn_common.py`, the same number
as for the DQN agents.

**The weight of an action.** $w_t$ is the number that multiplies $\log \pi_\theta(a_t \mid s_t)$ in the loss. It is
the shaped reward-to-go: the sum of the shaped rewards from step $t$ to the end of the episode,

$$w_t = \sum_{k=t}^{T-1} (r_k + p_k)$$

For `pg_baseline.py` every $p_k$ is 0 and $w_t$ is the reward-to-go of the original reward.

**The estimator.** One gradient step uses $N = 8$ finished episodes (`EPISODES_PER_UPDATE`), all sampled with the
current policy. With $T_i$ the length of episode $i$ and $s_t^{(i)}$, $a_t^{(i)}$, $w_t^{(i)}$ its states, actions
and weights, the policy gradient is estimated by

$$\nabla_\theta J \approx \frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{T_i-1} w_t^{(i)} \, \nabla_\theta \log \pi_\theta\big(a_t^{(i)} \mid s_t^{(i)}\big)$$

The optimizer minimises, so the loss is minus that sum, with the log-probability in place of its gradient:

$$L(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{T_i-1} w_t^{(i)} \, \log \pi_\theta\big(a_t^{(i)} \mid s_t^{(i)}\big)$$

The weights are plain numbers: no gradient flows through them. The sum is divided by the number of episodes $N$,
not by the number of steps.

**The objective behind each weight.** The estimator estimates the gradient of the expected sum of the shaped
reward:

$$J(\theta) = \mathbb{E}_{\pi_\theta}\left[\, \sum_{t=0}^{T-1} (r_t + p_t) \,\right]$$

For `pg_baseline.py` this is the expected sum of the original reward. The environment itself is unchanged, and the
logs report the original reward for both agents.

**What the method leaves out.** The estimator is the plain reward-to-go formula. On purpose it has none of the
usual additions:

- **No baseline.** Nothing is subtracted from $w_t$ (no value network and no batch mean), so the weights enter the
  loss exactly as defined above.
- **No discount.** $R_t$ is a plain sum; the $\gamma$ of the DQN agents is not used. The sum is finite because
  every episode ends at the step limit at the latest.
- **No entropy bonus.** The loss has no entropy term. The entropy of the policy is only logged.
- **No replay buffer.** The estimator holds only for episodes sampled with the current policy, so the steps of the
  $N$ episodes are used for one gradient step and then discarded.
- **No target network and no bootstrapping.** The weights are built from the rewards actually received, never from
  an estimate of the value of a next state. An episode that is cut by the step limit is therefore treated like any
  other: its sums stop at its last step.

### 10.1 Settings, training loop and logs

**Settings.** The first two are decided in the configuration section of `pg_common.py`. The others are shared
with the DQN agents and decided in `dqn_common.py`.

| Setting | Value |
|---|---|
| Learning rate (Adam), `POLICY_LEARNING_RATE` | 0.001 |
| Episodes per gradient step $N$, `EPISODES_PER_UPDATE` | 8 |
| Penalty, `PENALTY` (`pg_reward_shaping.py`) | -1.0 |
| Hidden layers, `HIDDEN_SIZE` | 2 layers of 256 units |
| Gradient clipping, `MAX_GRADIENT_NORM` | norm 10 |
| Interval of `metrics.csv`, `LOG_INTERVAL` | 1,000 steps |
| Training steps (`parse_args`) | 200,000 on 6×6, 500,000 on 8×8, 1,000,000 on 10×10 |

**One step of the loop** (`train` in `pg_common.py`):

1. Sample an action from $\pi_\theta(\cdot \mid s)$. No gradient is kept at this point.
2. Count the (cell, direction, action, stage) visit for the frequency plots.
3. Step the environment and note whether the observation changed.
4. Set the penalty $p_t$ of the step: 0, or the manual rule.
5. Append $s_t$, $a_t$, $r_t$ and $p_t$ to the lists of the episode in progress.
6. At the end of an episode: compute $w_t$ for all its steps, add the steps and their weights to the batch, write
   one row to `episodes.csv` and reset the environment.
7. After every 8 finished episodes: compute $\log \pi_\theta(a_t \mid s_t)$ for every step of the batch, this time
   with its gradient, take one Adam step on $L$ with the gradient clipped to norm 10, and empty the batch.
8. Every 1,000 steps: write one row to `metrics.csv`.

Training stops after the fixed number of environment steps. The episode in progress at that moment, and finished
episodes that still wait for a full batch, are not used.

**What is logged.** Each run writes its folder ([section 12](#12-outputs)) with these files:

| File | Content |
|---|---|
| `config.json` | the settings of `parse_args` without the two epsilon settings, and `hidden_size`, `policy_learning_rate`, `episodes_per_update`, `penalty` and `penalty_type` (`none` or `stuck`) |
| `episodes.csv` | one row per episode: `global_step`; `episodic_return`, the sum of the original reward; `shaped_episodic_return` $= w_0$, the sum of the original reward and the penalties (equal to `episodic_return` for `pg_baseline.py`); `episodic_length` $= T$; `goal_reached`, 1 when the last reward of the episode was positive |
| `metrics.csv` | one row per 1,000 steps: `global_step`; `policy_loss`, the loss $L$ of the latest gradient step; `entropy`, the entropy of $\pi_\theta(\cdot \mid s_t)$ averaged over the steps of that batch ($\ln$ of the number of actions for a uniform policy, 0 for a deterministic one); `mean_weight`, the mean of $w_t$ over that batch; `stuck_rate`, the share of the last 1,000 steps with an unchanged observation; `mean_penalty`, the mean penalty of the last 1,000 steps |
| `policy_net.pt` | the trained policy network |
| `state_action_counts.npy`, `state_action_counts_last_half.npy`, `state_action_counts_last_quarter.npy` | how often each action was taken in each (cell, direction, stage): whole training, last half, last quarter |

`policy_loss`, `entropy` and `mean_weight` are `nan` in the rows written before the first gradient step.

---

## 11. GitHub workflows and the HPC launcher

The four workflows in `.github/workflows/` are started by hand (`workflow_dispatch`) from the Actions tab.

**Inputs, common to all four:**

| Input | Meaning | Default |
|---|---|---|
| `grid_size` | 6x6, 8x8 or 10x10; applied to both environments | 6x6 |
| `num_seeds` | seeds 1 … N are run | 3 |
| `max_steps` | episode step limit; -1 keeps MiniGrid's own | -1 |

Training length and exploration follow from the grid size inside `dqn_common.py`; they are not workflow inputs.
The policy-gradient scripts take their training length from the same place and have no exploration schedule.

**Structure, common to all four:**

1. `seeds`: turns `num_seeds` into the list of seeds.
2. `train`: one job per (agent, environment, seed), all in parallel, each run with `--fixed-layout`. Every job
   uploads its `results/` folder as an artifact, kept for 14 days.
3. `plot`: downloads the artifacts of this run only, draws the plots, and commits the `plots/` folder to `main`.
   Each run writes a new folder named with a timestamp.

| Workflow | Agents trained | Plots written to |
|---|---|---|
| `run_experiments.yml` | Double DQN baseline, reward shaping | `plots/plots_<env>_<grid>_<timestamp>/` |
| `run_learned_penalty_experiments.yml` | Double DQN baseline, reward shaping, learned penalty | `plots/plots_learned_penalty_<env>_<grid>_<timestamp>/` |
| `run_policy_gradient_experiments.yml` | policy-gradient baseline, manual penalty (no DQN agent) | `plots/plots_policy_gradient_<env>_<grid>_<timestamp>/` |
| `run_q_value_visualization.yml` | Double DQN baseline, reward shaping | `plots/visualizing_q_values_<grid>_<timestamp>/<env>/` |

The policy-gradient workflow is `run_experiments.yml` with the two REINFORCE agents in place of the DQN agents: the
same environments, seeds, training length and fixed layout. Its results hold no DQN run, so every plot it writes
shows the two policy-gradient agents only, labelled "Baseline PG" and "RS-PG (manual penalty)".

**Plot folders:**

| Folder | Script | Content |
|---|---|---|
| `reward_comparison/` | `plot_comparison.py`, `plot_state_action_freq.py` | original return, shaped return, goal rate and TD loss over training, per seed and as the mean over seeds; evaluation heat maps of visited cells and preferred actions (the learned-penalty agent acts by $\arg\max_a [Q - \rho]$ in them, as in training) |
| `visualizing_q_values*/` | `plot_q_values.py` | $\max_a Q(s, a)$ of two agents for every cell, facing direction and task stage; for the learned-penalty agent the action written in a cell is the one it takes, $\arg\max_a [Q(s, a) - \rho(s, s'_a)]$ |
| `action_freq/` | `plot_training_action_freq.py` | JSON report of the useless actions taken during training |
| `learned_penalty/` | `plot_learned_penalty.py` | the learned penalty over training: the network's output for a transition that changes nothing and for the moving transitions, with the 0.5 line above which the penalty is 1 (`learned_penalty_values.png`), how often it changed the agent's action (`learned_penalty_changed_action_share.png`), its loss (`learned_penalty_loss.png`); the stuck rate and episode length of all agents (`stuck_rate_by_agent.png`, `episode_length_by_agent.png`) |
| run folder root | `statistical_analysis.py` (`run_experiments.yml` only) | paired Wilcoxon signed-rank test, reward shaping against the baseline |

**Plot folders of the policy-gradient workflow.** The same scripts are run on the two policy-gradient agents:

| Folder | Script | Content |
|---|---|---|
| `reward_comparison/` | `plot_comparison.py` | original return, shaped return, goal rate, policy loss and policy entropy over training, per seed and as the mean over seeds; a figure is skipped when no run logged its metric, so no TD-loss figure is written |
| `reward_comparison/` | `plot_learned_penalty.py` | stuck rate and episode length of the two agents over training (`stuck_rate_by_agent.png`, `episode_length_by_agent.png`); no learned-penalty agent runs here, so the penalty figures are not drawn |
| `reward_comparison/` | `plot_state_action_freq.py --sample-actions` | heat maps of visited cells and actions of one evaluation episode per agent (`<env>_test_seed<k>_sampled.png`); the network is loaded from `policy_net.pt`, and with `--sample-actions` every action is sampled from the softmax of its outputs, as in training, instead of the argmax |
| `visualizing_policy_manual_penalty/` | `plot_q_values.py --policy` | the manual-penalty agent next to the baseline: the most likely action and its probability $\max_a \pi(a \mid s)$ of the two agents for every cell, facing direction and task stage, and a bar chart of the mean of that probability; with `--policy` the script loads `policy_net.pt` and applies a softmax to the outputs, and the colour scale is fixed from 1 / number of actions (uniform policy) to 1 (deterministic policy) |
| `action_freq/` | `plot_training_action_freq.py` | JSON report of the useless actions taken during training; `rs_pg_improvement` in it is measured against `pg_baseline` |

**Atari on OzSTAR.** The Atari runs are too long for GitHub Actions. `hpc/ozstar/submit_atari_matrix.py` submits one
SLURM GPU job per (game, agent, seed) for `ALE/DemonAttack-v5`, `ALE/BeamRider-v5`, `ALE/MsPacman-v5` and
`ALE/Qbert-v5`; see [`hpc/ozstar/README.md`](hpc/ozstar/README.md).

---

## 12. Outputs

Each training run writes a folder `results/<env_id>__<agent>__<seed>__<timestamp>/`:

| File | Content |
|---|---|
| `config.json` | every setting of the run |
| `episodes.csv` | one row per episode: step, original return, shaped return, length, goal reached, epsilon (no epsilon column for the policy-gradient agents) |
| `metrics.csv` | one row per 1,000 steps: TD loss, mean and maximum Q-value, share of steps with an unchanged observation, mean penalty; for the learned penalty also the network's output for a transition that changes nothing and its mean output for the moving transitions, the share of greedy choices the penalty changed and its loss ([section 8.4](#84-what-is-recorded)); for the policy-gradient agents instead: policy loss, entropy of the policy, mean weight, share of steps with an unchanged observation and mean penalty ([section 10](#10-policy-gradient-agents)) |
| `q_net.pt` | the trained Q-network (DQN agents) |
| `policy_net.pt` | policy-gradient agents only, in place of `q_net.pt`: the trained policy network |
| `state_action_counts*.npy` | how often each action was taken in each (cell, direction, stage): whole training, last half, last quarter |
| `penalty_net.pt` | learned penalty only: the trained penalty network |
| `transition_table.npz` | learned penalty only: the transition table, what every action did in every state the agent visited (the observations of $s$ and $s'$ of every (state, action) pair taken) |

`results/` is not committed to the repository. The workflows commit only the `plots/` folder.

---

## 13. File map

| File | Role |
|---|---|
| `src/dqn_common.py` | configuration, environment wrappers, Q-network, replay buffer and training loop of the DQN / Double DQN MiniGrid agents, with the penalty network and the transition table of the learned penalty; the policy-gradient scripts (`src/pg_*.py`) use its environment, network size, penalty settings and argument parser |
| `src/dqn_vanilla.py`, `src/ddqn_baseline.py`, `src/ddqn_reward_shaping.py`, `src/ddqn_learned_penalty.py` | entry scripts: each calls `train` with a TD target and a penalty type |
| `src/random_agent.py` | random-action baseline |
| `src/pg_common.py` | configuration, policy network and REINFORCE training loop (reward-to-go) of the policy-gradient MiniGrid agents |
| `src/pg_baseline.py`, `src/pg_reward_shaping.py` | entry scripts: each calls `train` of `pg_common.py` with a penalty type (none; the manual stuck penalty) |
| `src/dqn_vqvae_masked.py` | Double DQN with a VQ-VAE self-loop penalty on classic-control tasks |
| `src/dqn_atari_vqvae_masked.py`, `src/dqn_atari_baseline.py` | Atari agents |
| `src/plot_*.py`, `src/statistical_analysis.py` | plots and the significance test |
| `src/architecture_diagram.py` | draws the architecture figure of the VQ-VAE agent |
| `src/continuous_to_discrete_state*.ipynb` | notebooks exploring VQ-VAE discretisation |
| `.github/workflows/` | the four workflows of [section 11](#11-github-workflows-and-the-hpc-launcher) |
| `hpc/ozstar/` | SLURM scripts for the Atari runs |
