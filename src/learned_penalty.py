"""A small MLP that replaces the fixed stuck penalty by a learned penalty for every transition (s, a, s'), and the
rule that trains it on the true environment reward: a meta-gradient through the agent's TD step."""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

# every hyperparameter used here is defined in the configuration section of dqn_common.py
from dqn_common import (BUFFER_SIZE, GAMMA, HIDDEN_SIZE, LEARNING_RATE, MAX_GRADIENT_NORM, PENALTY, PENALTY_HIDDEN_SIZE,
                        PENALTY_LR, PENALTY_META_TEMPERATURE, TARGET_NETWORK_FREQUENCY, TRAIN_FREQUENCY, QNetwork)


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
        # length of the vector features() returns: one-hot x, one-hot y, one-hot direction, and the two DoorKey flags
        self.feature_dim = self.width + self.height + 4 + (2 if self.with_key_door else 0)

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

    def features(self, state_index):
        """A state as the penalty network sees it: a vector of length feature_dim."""
        x, y, direction, has_key, door_open = self.decode(state_index)
        # x, y and the direction are one-hot, not numbers: a single weight then belongs to one column, one row or one
        # direction, so the network can treat one cell differently from its neighbour, while states that share a
        # column, a row or a direction still share weights.
        features = torch.zeros(self.feature_dim)
        features[x] = 1.0                                           # positions 0 .. W - 1
        features[self.width + y] = 1.0                              # positions W .. W + H - 1
        features[self.width + self.height + direction] = 1.0        # the next 4 positions
        if self.with_key_door:
            features[self.width + self.height + 4] = float(has_key)
            features[self.width + self.height + 5] = float(door_open)
        return features


class PenaltyNetwork(nn.Module):
    """A 3-layer MLP: the features of a transition (s, a, s') -> one logit.  The penalty is PENALTY * sigmoid(logit)."""

    def __init__(self, state_space, num_actions):
        super().__init__()
        self.state_space = state_space
        self.num_actions = num_actions
        # input: features of s, one-hot action a, features of s'
        input_dim = 2 * state_space.feature_dim + num_actions
        # two small hidden layers and one output: input -> hidden -> hidden -> logit
        self.hidden_layer_1 = nn.Linear(input_dim, PENALTY_HIDDEN_SIZE)
        self.hidden_layer_2 = nn.Linear(PENALTY_HIDDEN_SIZE, PENALTY_HIDDEN_SIZE)
        self.output_layer = nn.Linear(PENALTY_HIDDEN_SIZE, 1)
        # Xavier-uniform weights and zero biases.  The starting logits are then scattered around 0, so the starting
        # penalties PENALTY * sigmoid(logit) are scattered around PENALTY / 2 and differ from transition to transition;
        # the sigmoid keeps every penalty between 0 and PENALTY.
        for layer in [self.hidden_layer_1, self.hidden_layer_2, self.output_layer]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

        # The transitions the agent has made so far.  An action leads from s to one next state, so there cannot be more
        # than num_states * num_actions of them; each gets a slot (a row number) the first time the agent makes it.
        # The slots are bookkeeping, not weights: the replay buffer stores a slot per step, and the plots list the
        # penalty of every transition that was made.  Buffers are saved with the weights (penalty_net.pt).
        max_transitions = state_space.size * num_actions
        self.slot_of_transition = {}                            # (s, a, s') -> slot
        self.register_buffer("transitions", torch.full((max_transitions, 3), -1, dtype=torch.long))     # s, a, s' of every slot
        self.register_buffer("transition_features", torch.zeros(max_transitions, input_dim))            # network input of every slot

    def slot(self, state_index, action, next_state_index):
        """Slot of the transition (s, a, s').  A transition made for the first time gets the next free slot."""
        transition = (state_index, action, next_state_index)
        if transition not in self.slot_of_transition:
            new_slot = len(self.slot_of_transition)
            self.slot_of_transition[transition] = new_slot
            self.transitions[new_slot] = torch.tensor(transition)
            action_one_hot = torch.zeros(self.num_actions)
            action_one_hot[action] = 1.0
            # the network input: [features of s, one-hot a, features of s']
            self.transition_features[new_slot] = torch.cat([self.state_space.features(state_index), action_one_hot,
                                                            self.state_space.features(next_state_index)])
        return self.slot_of_transition[transition]

    def logits(self, slots):
        """logit(s, a, s') of the transitions in these slots.  `slots` is an index tensor (batch,) or one index."""
        hidden = torch.relu(self.hidden_layer_1(self.transition_features[slots]))   # (batch, PENALTY_HIDDEN_SIZE)
        hidden = torch.relu(self.hidden_layer_2(hidden))                            # (batch, PENALTY_HIDDEN_SIZE)
        return self.output_layer(hidden).squeeze(-1)                                # (batch, 1) -> (batch,)


# ============================================================================
# Training the penalty network: it maximises the true reward through the agent's TD step
# ============================================================================

class MetaGradientPenaltyTrainer:
    """Trains the penalty network to maximise the TRUE reward, although the agent learns from r - rho (rho: the learned penalty)."""

    def __init__(self, penalty_net, observation_dim, num_actions, device):
        self.penalty_net = penalty_net
        self.device = device
        # eps is far below Adam's default of 1e-8.  The meta-gradient reaches the network through one small step of the
        # agent, so it is tiny (about 1e-8 per weight in a test run); with the default eps Adam would shrink such steps to almost nothing.
        self.penalty_optimizer = torch.optim.Adam(penalty_net.parameters(), lr=PENALTY_LR, eps=1e-15)

        # The network's slot of every transition in the replay buffer, stored at the transition's buffer position.  The
        # buffer keeps the true reward, so a sampled batch can be shaped by the network as it is now, not as it was then.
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
        """Current penalty rho(s, a, s') of the transitions at these buffer positions, shape (batch,).  Differentiable in the network."""
        transition_slots = torch.as_tensor(self.buffer_transition_slots[buffer_indices], device=self.device)
        # rho = |PENALTY| * sigmoid(logit) lies in (0, |PENALTY|).  PENALTY is negative, hence the minus sign: rho is positive.
        return -PENALTY * torch.sigmoid(self.penalty_net.logits(transition_slots))

    def update(self, q_net, target_net, observations, actions, true_rewards, next_observations, terminated, buffer_indices, double_dqn):
        """One step of the true-reward critic, then one meta-gradient step of the penalty network, on one replay batch."""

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
        #    functionally so that theta' stays differentiable in the penalty network:
        #        theta' = theta - lr * grad_theta L_TD(theta; r - rho)
        agent_parameters = dict(q_net.named_parameters())                          # theta, by parameter name
        penalties = self.penalties(buffer_indices)                                 # rho, depends on the penalty network
        with torch.no_grad():
            if double_dqn:
                best_next_actions = q_net(next_observations).argmax(dim=1, keepdim=True)
                next_q_values = target_net(next_observations).gather(1, best_next_actions).squeeze(1)
            else:
                next_q_values = target_net(next_observations).max(dim=1).values
        # The target is NOT detached here: rho carries the gradient back to the penalty network.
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
        penalty_parameters = list(self.penalty_net.parameters())                                  # eta: the weights of the MLP
        # Every weight is shared by all transitions, so this step also moves the penalty of transitions that are not
        # in the batch, including ones the agent has not made yet.
        penalty_gradients = torch.autograd.grad(head_loss, penalty_parameters)
        # autograd.grad returns the gradients instead of filling .grad, so they are handed to Adam by hand
        self.penalty_optimizer.zero_grad()
        for parameter, gradient in zip(penalty_parameters, penalty_gradients):
            parameter.grad = gradient.detach()
        torch.nn.utils.clip_grad_norm_(penalty_parameters, MAX_GRADIENT_NORM)
        self.penalty_optimizer.step()                                                             # eta <- eta + PENALTY_LR * grad_eta J (Adam)
        self.last_head_loss = float(head_loss.item())
        self.num_updates += 1
