"""A table that replaces the fixed stuck penalty by one learned penalty for every transition s -> s' the agent has
made, and the rule that trains it on the true environment reward: a meta-gradient through the agent's TD step."""

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

# every hyperparameter used here is defined in the configuration section of dqn_common.py
from dqn_common import (BUFFER_SIZE, GAMMA, HIDDEN_SIZE, LEARNING_RATE, MAX_GRADIENT_NORM, PENALTY, PENALTY_LR,
                        PENALTY_META_TEMPERATURE, PENALTY_START, TARGET_NETWORK_FREQUENCY, TRAIN_FREQUENCY, QNetwork)


class DiscreteStateSpace:
    """Enumerates the MiniGrid states of one environment: maps a state to its index in 0 .. size - 1."""

    def __init__(self, env, env_id):
        self.width = int(env.unwrapped.width)
        self.height = int(env.unwrapped.height)
        # DoorKey: the state is s = (x, y, direction, key picked, door opened).
        # Empty has no key and no door: the state is s = (x, y, direction).
        self.with_key_door = "DoorKey" in env_id
        # number of states N = W * H cells, times 4 directions, times 4 (key picked, door opened) combinations
        self.size = self.width * self.height * 4 * (4 if self.with_key_door else 1)

    def index(self, x, y, direction, has_key=False, door_open=False):
        # the cell is x * H + y; each cell has 4 consecutive indices, one per direction
        state_index = (int(x) * self.height + int(y)) * 4 + int(direction)
        if self.with_key_door:
            # two more binary digits: key picked, then door opened
            state_index = (state_index * 2 + int(bool(has_key))) * 2 + int(bool(door_open))
        return state_index

    def decode(self, state_index):
        """The inverse of index(): a state index -> (x, y, direction, has_key, door_open)."""
        state_index = int(state_index)
        has_key, door_open = False, False
        if self.with_key_door:
            door_open = state_index % 2 == 1            # the last binary digit
            has_key = (state_index // 2) % 2 == 1       # the digit before it
            state_index = state_index // 4
        direction = state_index % 4
        cell = state_index // 4                         # x * H + y
        return cell // self.height, cell % self.height, direction, has_key, door_open


class TransitionPenaltyHead(nn.Module):
    """One learnable logit for every transition s -> s' that the agent has made at least once."""

    def __init__(self, num_states, num_actions):
        super().__init__()
        # An action leads from s to one next state, so the agent cannot make more than num_states * num_actions
        # different transitions.  That many slots are reserved, instead of one for each of the
        # num_states * num_states pairs; a slot is given to a transition the first time the agent makes it.
        max_transitions = num_states * num_actions
        # Every penalty starts at PENALTY_START.  The penalty is PENALTY * sigmoid(logit), so the starting logit is
        # the inverse sigmoid of the score PENALTY_START / PENALTY:  logit = log(score / (1 - score)).
        start_score = PENALTY_START / PENALTY                                   # 0.001 for a start of -0.001 and a cap of -1
        start_logit = math.log(start_score / (1.0 - start_score))               # about -6.9
        # A slot that no transition uses yet never gets a gradient, so it keeps this starting value.
        self.transition_logits = nn.Parameter(torch.full((max_transitions,), start_logit))
        self.bias = nn.Parameter(torch.zeros(1))                # b, shared by all transitions
        self.slot_of_transition = {}                            # (s, s') -> slot, for the transitions made so far
        # (s, s') of every slot, -1 while the slot is unused.  A buffer is saved with the weights (penalty_net.pt),
        # which is how plot_learned_penalty.py knows which transition a logit belongs to.
        self.register_buffer("transition_states", torch.full((max_transitions, 2), -1, dtype=torch.long))

    def slot(self, state_index, next_state_index):
        """Slot of the transition s -> s'.  A transition made for the first time gets the next free slot."""
        transition = (state_index, next_state_index)
        if transition not in self.slot_of_transition:
            new_slot = len(self.slot_of_transition)
            self.slot_of_transition[transition] = new_slot
            self.transition_states[new_slot, 0] = state_index
            self.transition_states[new_slot, 1] = next_state_index
        return self.slot_of_transition[transition]

    def logits(self, slots):
        """logit(s, s') = transition_logits[slot of (s, s')] + b.  `slots` is an index tensor or one index."""
        # The action is not an input: the Q-network credits the shaped reward r - rho to the action it took.
        return self.transition_logits[slots] + self.bias[0]


# ============================================================================
# Training the head: it maximises the true reward through the agent's TD step
# ============================================================================

class MetaGradientPenaltyTrainer:
    """Trains the head to maximise the TRUE reward, although the agent learns from r - rho (rho: the learned penalty)."""

    def __init__(self, penalty_head, observation_dim, num_actions, device):
        self.penalty_head = penalty_head
        self.device = device
        # eps is far below Adam's default of 1e-8.  A penalty near PENALTY_START sits where the sigmoid is almost flat,
        # so its logit receives gradients of about 1e-10; with the default eps Adam shrinks such steps to almost nothing.
        self.head_optimizer = torch.optim.Adam(penalty_head.parameters(), lr=PENALTY_LR, eps=1e-15)

        # The head's slot of every transition in the replay buffer, stored at the transition's buffer position.  The
        # buffer keeps the true reward, so a sampled batch can be shaped by the head as it is now, not as it was then.
        self.buffer_transition_slots = np.zeros(BUFFER_SIZE, dtype=np.int64)

        # Q_true: a critic of the agent's size, trained by Double DQN on the TRUE reward
        self.true_q_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE).to(device)
        self.true_target_net = copy.deepcopy(self.true_q_net)
        self.true_q_optimizer = torch.optim.Adam(self.true_q_net.parameters(), lr=LEARNING_RATE)
        # Q_true's target network is refreshed as often as the agent's, counted in updates instead of env steps
        self.target_sync_updates = max(1, TARGET_NETWORK_FREQUENCY // TRAIN_FREQUENCY)

        self.num_updates = 0
        self.last_head_loss = float("nan")
        self.last_true_q_loss = float("nan")

    def record_transition(self, buffer_position, transition_slot):
        self.buffer_transition_slots[buffer_position] = transition_slot

    def penalties(self, buffer_indices):
        """Current penalty rho(s, s') of the transitions at these buffer positions, shape (batch,).  Differentiable in the head."""
        transition_slots = torch.as_tensor(self.buffer_transition_slots[buffer_indices], device=self.device)
        # rho = |PENALTY| * sigmoid(logit) lies in (0, |PENALTY|).  PENALTY is negative, hence the minus sign: rho is positive.
        return -PENALTY * torch.sigmoid(self.penalty_head.logits(transition_slots))

    def update(self, q_net, target_net, observations, actions, true_rewards, next_observations, terminated, buffer_indices, double_dqn):
        """One step of the true-reward critic, then one meta-gradient step of the head, on one replay batch."""

        # 1. Q_true: a separate critic, trained by plain Double DQN on the true reward
        with torch.no_grad():
            best_next_actions = self.true_q_net(next_observations).argmax(dim=1, keepdim=True)                      # (batch, 1)
            true_next_q_values = self.true_target_net(next_observations).gather(1, best_next_actions).squeeze(1)    # (batch,)
            true_td_target = true_rewards + GAMMA * true_next_q_values * (1.0 - terminated)
        true_q_values_taken = self.true_q_net(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        true_q_loss = F.mse_loss(true_q_values_taken, true_td_target)
        self.true_q_optimizer.zero_grad()
        true_q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.true_q_net.parameters(), MAX_GRADIENT_NORM)
        self.true_q_optimizer.step()
        self.last_true_q_loss = float(true_q_loss.item())
        if self.num_updates % self.target_sync_updates == 0:
            self.true_target_net.load_state_dict(self.true_q_net.state_dict())

        # 2. The true reward depends on the penalty only through the agent's learning, so the gradient is taken
        #    through one simulated TD step of the agent (theta: agent weights, rho: penalty).  The step is written
        #    functionally so that theta' stays differentiable in the head:
        #        theta' = theta - lr * grad_theta L_TD(theta; r - rho)
        agent_parameters = dict(q_net.named_parameters())                          # theta, by parameter name
        penalties = self.penalties(buffer_indices)                                 # rho, depends on the head
        with torch.no_grad():
            if double_dqn:
                best_next_actions = q_net(next_observations).argmax(dim=1, keepdim=True)
                next_q_values = target_net(next_observations).gather(1, best_next_actions).squeeze(1)
            else:
                next_q_values = target_net(next_observations).max(dim=1).values
        # The target is NOT detached here: rho carries the gradient back to the head.
        td_target = (true_rewards - penalties) + GAMMA * next_q_values * (1.0 - terminated)
        # functional_call runs q_net with the given weights instead of its own; here they are still theta
        q_values_taken = functional_call(q_net, agent_parameters, (observations,)).gather(1, actions.unsqueeze(1)).squeeze(1)
        inner_td_loss = F.mse_loss(q_values_taken, td_target)
        # create_graph=True keeps the graph of this gradient, so theta' can be differentiated with respect to rho
        agent_gradients = torch.autograd.grad(inner_td_loss, list(agent_parameters.values()), create_graph=True)
        updated_agent_parameters = {}                                              # theta'; q_net itself is not changed
        for (name, parameter), gradient in zip(agent_parameters.items(), agent_gradients):
            updated_agent_parameters[name] = parameter - LEARNING_RATE * gradient     # the agent's own learning rate

        # 3. Outer objective: the TRUE value of the softmax policy of the updated Q-values (tau: temperature)
        #        J(eta) = E_s[ sum_a softmax(Q_theta'(s, .) / tau)_a * Q_true(s, a) ]
        updated_q_values = functional_call(q_net, updated_agent_parameters, (observations,))      # (batch, num_actions)
        policy = torch.softmax(updated_q_values / PENALTY_META_TEMPERATURE, dim=1)                # (batch, num_actions)
        with torch.no_grad():
            true_q_values = self.true_q_net(observations)                                         # (batch, num_actions)
        head_loss = -(policy * true_q_values).sum(dim=1).mean()                                   # -J
        head_parameters = list(self.penalty_head.parameters())                                    # eta
        # The gradient of a logit is zero unless its transition is in this batch, so only those logits change.
        head_gradients = torch.autograd.grad(head_loss, head_parameters)
        # autograd.grad returns the gradients instead of filling .grad, so they are handed to Adam by hand
        self.head_optimizer.zero_grad()
        for parameter, gradient in zip(head_parameters, head_gradients):
            parameter.grad = gradient.detach()
        torch.nn.utils.clip_grad_norm_(head_parameters, MAX_GRADIENT_NORM)
        self.head_optimizer.step()                                                                # eta <- eta + head_lr * grad_eta J (Adam)
        self.last_head_loss = float(head_loss.item())
        self.num_updates += 1
