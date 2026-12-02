"""A small MLP that replaces the fixed stuck penalty by a learned one: it reads the state s (or the whole transition
s, s', s - s') as the observation vectors the Q-network reads, and gives every action a flag (1 = penalised, 0 = not).
It is trained on the true environment reward by a meta-gradient through the agent's TD step."""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

# every hyperparameter used here is defined in the configuration section of dqn_common.py
from dqn_common import (GAMMA, HIDDEN_SIZE, LEARNING_RATE, MAX_GRADIENT_NORM, PENALTY, PENALTY_HIDDEN_SIZE,
                        PENALTY_LR, PENALTY_META_TEMPERATURE, TARGET_NETWORK_FREQUENCY, TRAIN_FREQUENCY, QNetwork)


class DiscreteStateSpace:
    """Numbers the MiniGrid states of one environment, for the plots: maps a state to its index in 0 .. size - 1."""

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


class PenaltyNetwork(nn.Module):
    """MLP with one output head per action: observations of s and s' (batch, observation_dim) -> logits (batch, num_actions)."""

    def __init__(self, observation_dim, num_actions, with_next_state):
        super().__init__()
        # False: the input is s alone (ddqn_learned_penalty.py).
        # True: the input is the whole transition [s, s', s - s'] (ddqn_learned_penalty_transition.py).
        self.with_next_state = with_next_state
        # s and s' are observation vectors of the Q-network, unchanged.  The action is NOT an input: every action
        # has its own output, so the penalty of an action a is output number a of the network.
        input_dim = 3 * observation_dim if with_next_state else observation_dim
        self.hidden_layer_1 = nn.Linear(input_dim, PENALTY_HIDDEN_SIZE)
        self.hidden_layer_2 = nn.Linear(PENALTY_HIDDEN_SIZE, PENALTY_HIDDEN_SIZE)
        self.output_layer = nn.Linear(PENALTY_HIDDEN_SIZE, num_actions)
        # Xavier-uniform weights and zero biases.  The starting logits are then scattered around 0, so the starting
        # probabilities sigmoid(logit) are scattered around 0.5: about half of the (state, action) pairs start penalised.
        for layer in [self.hidden_layer_1, self.hidden_layer_2, self.output_layer]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, observations, next_observations):
        network_input = observations.float()                                # (batch, observation_dim): s
        if self.with_next_state:
            next_observations = next_observations.float()
            # s, s' and their difference s - s', which is all zeros exactly when the action changed nothing
            network_input = torch.cat([network_input, next_observations, network_input - next_observations], dim=1)   # (batch, 3 * observation_dim)
        hidden = torch.relu(self.hidden_layer_1(network_input))             # (batch, PENALTY_HIDDEN_SIZE)
        hidden = torch.relu(self.hidden_layer_2(hidden))                    # (batch, PENALTY_HIDDEN_SIZE)
        return self.output_layer(hidden)                                    # (batch, num_actions): one logit per action

    def probabilities_and_flags(self, observations, next_observations):
        """For every action: sigmoid(logit) in (0, 1), and that number rounded to the flag 0 or 1.  Both (batch, num_actions).
        With s' in the input, only the head of the action that led from s to s' is meaningful."""
        probabilities = torch.sigmoid(self(observations, next_observations))
        rounded = torch.round(probabilities)        # 1 where the probability is above 0.5 (logit above 0), else 0
        # Rounding has a zero gradient everywhere, which alone would make the network untrainable.  Straight-through
        # estimator: the VALUE of `flags` is `rounded` (the bracket is exactly 0), its GRADIENT is that of `probabilities`.
        flags = rounded + (probabilities - probabilities.detach())
        return probabilities, flags


# ============================================================================
# Training the penalty network: it maximises the true reward through the agent's TD step
# ============================================================================

class MetaGradientPenaltyTrainer:
    """Trains the penalty network to maximise the TRUE reward, although the agent learns from r - rho (rho: the learned penalty)."""

    def __init__(self, penalty_net, observation_dim, num_actions, device):
        self.penalty_net = penalty_net
        # eps is far below Adam's default of 1e-8.  The meta-gradient reaches the network through one small step of the
        # agent, so it is tiny (about 1e-8 per weight in a test run); with the default eps Adam would shrink such steps to almost nothing.
        self.penalty_optimizer = torch.optim.Adam(penalty_net.parameters(), lr=PENALTY_LR, eps=1e-15)

        # Q_true: a critic of the agent's size, trained by Double DQN on the TRUE reward
        self.true_q_net = QNetwork(observation_dim, num_actions, HIDDEN_SIZE).to(device)
        self.true_target_net = copy.deepcopy(self.true_q_net)
        self.true_q_optimizer = torch.optim.Adam(self.true_q_net.parameters(), lr=LEARNING_RATE)
        # Q_true's target network is refreshed as often as the agent's, counted in updates instead of env steps
        self.target_sync_updates = max(1, TARGET_NETWORK_FREQUENCY // TRAIN_FREQUENCY)

        self.num_updates = 0
        self.last_head_loss = float("nan")
        self.last_true_q_loss = float("nan")

    def penalties(self, observations, actions, next_observations):
        """Current penalty rho of each transition (s, a, s'), shape (batch,): |PENALTY| if the flag is 1, else 0.  Differentiable in the network."""
        _, flags = self.penalty_net.probabilities_and_flags(observations, next_observations)     # (batch, num_actions)
        flags_taken = flags.gather(1, actions.unsqueeze(1)).squeeze(1)          # (batch,): the head of the action that was taken
        # PENALTY is negative, hence the minus sign: rho is positive.
        return -PENALTY * flags_taken

    def update(self, q_net, target_net, observations, actions, true_rewards, next_observations, terminated, double_dqn):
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
        penalties = self.penalties(observations, actions, next_observations)       # rho, depends on the penalty network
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
        # Only the head of the action taken gets a gradient from a sample, but the hidden layers are shared by all
        # states and actions, so this step also moves the flags of pairs that are not in the batch.
        penalty_gradients = torch.autograd.grad(head_loss, penalty_parameters)
        # autograd.grad returns the gradients instead of filling .grad, so they are handed to Adam by hand
        self.penalty_optimizer.zero_grad()
        for parameter, gradient in zip(penalty_parameters, penalty_gradients):
            parameter.grad = gradient.detach()
        torch.nn.utils.clip_grad_norm_(penalty_parameters, MAX_GRADIENT_NORM)
        self.penalty_optimizer.step()                                                             # eta <- eta + PENALTY_LR * grad_eta J (Adam)
        self.last_head_loss = float(head_loss.item())
        self.num_updates += 1
