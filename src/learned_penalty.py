"""A one-layer head that replaces the fixed stuck penalty by a learned penalty for every transition s -> s', and
the two rules that train it: a meta-gradient through the agent's TD step, or hindsight loop-erasure labels."""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

MAX_GRADIENT_NORM = 10.0


class DiscreteStateSpace:
    """Enumerates the MiniGrid states of one environment: maps a state to its index in 0 .. size - 1."""

    def __init__(self, env, env_id, mode):
        self.mode = mode        # --penalty-state: "position_dir", "position" or "full"
        self.width = int(env.unwrapped.width)
        self.height = int(env.unwrapped.height)
        # True for "position_dir" and "full": the facing direction is part of the state, s = (x, y, direction).
        # False for "position": s = (x, y), so a turn and a wall bump are the same self-transition for the head.
        self.with_direction = mode != "position"
        # True only for "full" on DoorKey: the state is then s = (x, y, direction, key picked, door opened)
        self.with_key_door = mode == "full" and "DoorKey" in env_id
        # number of states N = W * H cells, times 4 directions, times 4 (key picked, door opened) combinations
        self.size = self.width * self.height * (4 if self.with_direction else 1) * (4 if self.with_key_door else 1)

    def index(self, x, y, direction=0, has_key=False, door_open=False):
        state_index = int(x) * self.height + int(y)                 # the cell: 0 .. W * H - 1
        if self.with_direction:
            state_index = state_index * 4 + int(direction)          # 4 consecutive indices per cell, one per direction
        if self.with_key_door:
            # two more binary digits: key picked, then door opened
            state_index = (state_index * 2 + int(bool(has_key))) * 2 + int(bool(door_open))
        return state_index


class TransitionPenaltyHead(nn.Module):
    """One-layer perceptron over the enumerated states: one-hot(s) -> one logit per next state, read at the observed s'."""

    def __init__(self, num_states, rank):
        super().__init__()
        self.rank = rank
        if rank <= 0:
            # full table: logit(s, s') = W[s, s'] + b, with W in R^{N x N}
            self.table = nn.Parameter(torch.zeros(num_states, num_states))        # W[s, s']
        else:
            # low-rank table: logit(s, s') = U[s] . V[s'] + b, with U, V in R^{N x rank}
            self.u = nn.Parameter(0.1 * torch.randn(num_states, rank))            # U[s]
            self.v = nn.Parameter(0.1 * torch.randn(num_states, rank))            # V[s']
        self.bias = nn.Parameter(torch.zeros(1))                                  # b, shared by all transitions

    def logits(self, state_indices, next_state_indices):
        """logit(s, s') for each pair.  The arguments are two equal-length index tensors, or two single indices."""
        # The action is not an input: the Q-network credits the shaped reward r - penalty to the action it took.
        if self.rank <= 0:
            return self.table[state_indices, next_state_indices] + self.bias[0]
        # row-wise dot product U[s] . V[s']: (batch, rank) * (batch, rank) -> (batch,)
        return (self.u[state_indices] * self.v[next_state_indices]).sum(dim=-1) + self.bias[0]


# ============================================================================
# meta: the head maximises the true reward through the agent's TD step
# ============================================================================

class MetaGradientPenaltyTrainer:
    """Trains the head to maximise the TRUE reward, although the agent learns from r - penalty."""

    def __init__(self, penalty_head, observation_dim, num_actions, device, args):
        from dqn_common import QNetwork      # imported here because dqn_common imports this module

        self.penalty_head = penalty_head
        self.device = device
        self.penalty_scale = args.penalty_scale
        self.temperature = args.penalty_meta_temperature     # tau of the softmax policy in the objective J
        self.gamma = args.gamma
        self.agent_learning_rate = args.learning_rate        # lr of the simulated TD step of the agent

        # Random start: with logits around 0 the first penalties are about penalty_scale / 2.
        with torch.no_grad():
            if args.penalty_rank <= 0:
                penalty_head.table.normal_(0.0, args.penalty_init_std)
            penalty_head.bias.zero_()
        self.head_optimizer = torch.optim.Adam(penalty_head.parameters(), lr=args.penalty_lr)

        # (s, s') of every transition in the replay buffer, stored at the transition's buffer position.  The buffer
        # keeps the true reward, so a sampled batch can be shaped by the head as it is now, not as it was then.
        self.buffer_state_indices = np.zeros(args.buffer_size, dtype=np.int64)
        self.buffer_next_state_indices = np.zeros(args.buffer_size, dtype=np.int64)

        # Q_true: a critic of the agent's size, trained by Double DQN on the TRUE reward
        self.true_q_net = QNetwork(observation_dim, num_actions, args.hidden_size).to(device)
        self.true_target_net = copy.deepcopy(self.true_q_net)
        self.true_q_optimizer = torch.optim.Adam(self.true_q_net.parameters(), lr=args.learning_rate)
        # Q_true's target network is refreshed as often as the agent's, counted in updates instead of env steps
        self.target_sync_updates = max(1, args.target_network_frequency // max(1, args.train_frequency))

        self.num_updates = 0
        self.last_head_loss = float("nan")
        self.last_true_q_loss = float("nan")

    def record_transition(self, buffer_position, state_index, next_state_index):
        self.buffer_state_indices[buffer_position] = state_index
        self.buffer_next_state_indices[buffer_position] = next_state_index

    def penalties(self, buffer_indices):
        """Current penalty rho(s, s') of the transitions at these buffer positions, shape (batch,).  Differentiable in the head."""
        state_indices = torch.as_tensor(self.buffer_state_indices[buffer_indices], device=self.device)
        next_state_indices = torch.as_tensor(self.buffer_next_state_indices[buffer_indices], device=self.device)
        # rho = penalty_scale * sigmoid(logit) lies in (0, penalty_scale), so it never exceeds penalty_scale
        return self.penalty_scale * torch.sigmoid(self.penalty_head.logits(state_indices, next_state_indices))

    def update(self, q_net, target_net, observations, actions, true_rewards, next_observations, terminated, buffer_indices, double_dqn):
        """One step of the true-reward critic, then one meta-gradient step of the head, on one replay batch."""

        # 1. Q_true: a separate critic, trained by plain Double DQN on the true reward
        with torch.no_grad():
            best_next_actions = self.true_q_net(next_observations).argmax(dim=1, keepdim=True)                      # (batch, 1)
            true_next_q_values = self.true_target_net(next_observations).gather(1, best_next_actions).squeeze(1)    # (batch,)
            true_td_target = true_rewards + self.gamma * true_next_q_values * (1.0 - terminated)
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
        td_target = (true_rewards - penalties) + self.gamma * next_q_values * (1.0 - terminated)
        # functional_call runs q_net with the given weights instead of its own; here they are still theta
        q_values_taken = functional_call(q_net, agent_parameters, (observations,)).gather(1, actions.unsqueeze(1)).squeeze(1)
        inner_td_loss = F.mse_loss(q_values_taken, td_target)
        # create_graph=True keeps the graph of this gradient, so theta' can be differentiated with respect to rho
        agent_gradients = torch.autograd.grad(inner_td_loss, list(agent_parameters.values()), create_graph=True)
        updated_agent_parameters = {}                                              # theta'; q_net itself is not changed
        for (name, parameter), gradient in zip(agent_parameters.items(), agent_gradients):
            updated_agent_parameters[name] = parameter - self.agent_learning_rate * gradient

        # 3. Outer objective: the TRUE value of the softmax policy of the updated Q-values (tau: temperature)
        #        J(eta) = E_s[ sum_a softmax(Q_theta'(s, .) / tau)_a * Q_true(s, a) ]
        updated_q_values = functional_call(q_net, updated_agent_parameters, (observations,))      # (batch, num_actions)
        policy = torch.softmax(updated_q_values / self.temperature, dim=1)                        # (batch, num_actions)
        with torch.no_grad():
            true_q_values = self.true_q_net(observations)                                         # (batch, num_actions)
        head_loss = -(policy * true_q_values).sum(dim=1).mean()                                   # -J
        head_parameters = list(self.penalty_head.parameters())                                    # eta
        # allow_unused: a head parameter that did not enter this batch's penalties gets None instead of an error
        head_gradients = torch.autograd.grad(head_loss, head_parameters, allow_unused=True)
        # autograd.grad returns the gradients instead of filling .grad, so they are handed to Adam by hand
        self.head_optimizer.zero_grad()
        for parameter, gradient in zip(head_parameters, head_gradients):
            parameter.grad = None if gradient is None else gradient.detach()
        torch.nn.utils.clip_grad_norm_(head_parameters, MAX_GRADIENT_NORM)
        self.head_optimizer.step()                                                                # eta <- eta + head_lr * grad_eta J (Adam)
        self.last_head_loss = float(head_loss.item())
        self.num_updates += 1


# ============================================================================
# hindsight: cross-entropy on loop-erasure labels of each episode
# ============================================================================

def hindsight_labels(states, next_states):
    """Loop erasure: wasted[t] = 1 for every step inside a closed loop of the trajectory, 0 for the steps that survive."""
    # states / next_states: hashable FULL states (x, y, direction, key, door) of each transition, in order
    wasted = np.zeros(len(states), dtype=np.float32)
    path_states = [states[0]]               # states on the current loop-erased path, from the start state onwards
    path_steps = []                         # path_steps[i] is the step that leads from path_states[i] to path_states[i + 1]
    position_on_path = {states[0]: 0}       # state -> its position in path_states
    for step in range(len(states)):
        next_state = next_states[step]
        # The trajectory re-enters a state that is already on the path, so a loop closes here.
        # A step that changes nothing (next_state == state) is a loop of length one.
        if next_state in position_on_path:
            loop_start = position_on_path[next_state]
            # every step since that state's last visit is wasted: A -> B -> C -> A marks all three steps
            for loop_step in path_steps[loop_start:]:
                wasted[loop_step] = 1.0
            wasted[step] = 1.0
            # cut the path back to the re-entered state
            for erased_state in path_states[loop_start + 1:]:
                del position_on_path[erased_state]
            path_states = path_states[:loop_start + 1]
            path_steps = path_steps[:loop_start]
        else:
            path_steps.append(step)
            path_states.append(next_state)
            position_on_path[next_state] = len(path_states) - 1
    return wasted


class HindsightPenaltyTrainer:
    """Trains the head once per episode with binary cross-entropy against the loop-erasure labels of hindsight_labels."""

    def __init__(self, penalty_head, device, args):
        self.penalty_head = penalty_head
        self.device = device
        # the scores start low, near sigmoid(penalty_init_logit): the default -2 gives 0.12
        with torch.no_grad():
            penalty_head.bias.fill_(args.penalty_init_logit)
        self.head_optimizer = torch.optim.Adam(penalty_head.parameters(), lr=args.penalty_lr)

        # transitions of the current episode
        self.state_indices = []             # head index of s
        self.next_state_indices = []        # head index of s'
        self.full_states = []               # (x, y, direction, key, door) of s, for the loop test
        self.next_full_states = []

        self.last_head_loss = float("nan")
        self.last_wasted_fraction = float("nan")

    def remember_transition(self, state_index, next_state_index, full_state, next_full_state):
        self.state_indices.append(state_index)
        self.next_state_indices.append(next_state_index)
        self.full_states.append(full_state)
        self.next_full_states.append(next_full_state)

    def end_episode(self, reached_goal):
        """One cross-entropy step on this episode's transitions against their hindsight labels."""
        if not self.state_indices:
            return
        # wasted[t] = 1 for a step that changed nothing or was part of a closed loop, 0 for a step on the loop-erased path
        wasted = hindsight_labels(self.full_states, self.next_full_states)
        self.last_wasted_fraction = float(wasted.mean())
        # A step outside every loop is known to be useful only when the episode reached the goal;
        # in a failed episode such steps get no label.
        has_label = np.logical_or(wasted == 1.0, bool(reached_goal))        # (episode length,) boolean
        if has_label.any():
            state_indices = torch.as_tensor(np.asarray(self.state_indices)[has_label], device=self.device)
            next_state_indices = torch.as_tensor(np.asarray(self.next_state_indices)[has_label], device=self.device)
            targets = torch.as_tensor(wasted[has_label], device=self.device)                                # 1 = wasted, 0 = useful
            head_loss = F.binary_cross_entropy_with_logits(self.penalty_head.logits(state_indices, next_state_indices), targets)
            self.head_optimizer.zero_grad()
            head_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.penalty_head.parameters(), MAX_GRADIENT_NORM)
            self.head_optimizer.step()
            self.last_head_loss = float(head_loss.item())
        self.state_indices.clear()
        self.next_state_indices.clear()
        self.full_states.clear()
        self.next_full_states.clear()
