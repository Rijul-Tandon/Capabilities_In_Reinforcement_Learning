# How many supervised steps does the penalty network need to learn "size 1 where s' = s, 0 elsewhere", and how large
# are its scores then?  Trained on the pairs of a random half of the states of a saved transition table, tested on
# the pairs of the other half.
# usage: python pretrain_updates_test.py <repository src folder> <transition_table.npz> [more tables]
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, sys.argv[1])
from dqn_common import BATCH_SIZE, HIDDEN_SIZE, LEARNING_RATE, MAX_GRADIENT_NORM, TransitionPenaltyNetwork     # noqa: E402

for table_path in sys.argv[2:]:
    table = np.load(table_path)
    observations, actions, next_observations = table["observations"], table["actions"], table["next_observations"]
    labels = (observations == next_observations).all(axis=1).astype(np.float32)
    num_actions = int(actions.max()) + 1
    # split by STATE, so that the test pairs belong to states the network never saw
    state_keys = [observation.tobytes() for observation in observations]
    unique_keys = sorted(set(state_keys))
    for seed in (1, 2):
        random = np.random.default_rng(seed)
        train_keys = set(random.choice(len(unique_keys), size=len(unique_keys) // 2, replace=False).tolist())
        key_number = {key: number for number, key in enumerate(unique_keys)}
        in_train = np.array([key_number[key] in train_keys for key in state_keys])
        torch.manual_seed(seed)
        penalty_net = TransitionPenaltyNetwork(observations.shape[1], num_actions, HIDDEN_SIZE)
        optimizer = torch.optim.Adam(penalty_net.parameters(), lr=LEARNING_RATE)
        train_rows = np.where(in_train)[0]
        print(f"{table_path[-110:]}\n  seed {seed}: {len(labels)} pairs ({int(labels.sum())} change nothing), {in_train.sum()} train pairs, {(~in_train).sum()} test pairs")
        for update in range(1, 2001):
            rows = train_rows[random.integers(0, len(train_rows), size=BATCH_SIZE)]
            scores = penalty_net(torch.tensor(observations[rows]), torch.tensor(next_observations[rows]), F.one_hot(torch.tensor(actions[rows]), num_actions).float())
            loss = F.binary_cross_entropy_with_logits(scores, torch.tensor(labels[rows]))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(penalty_net.parameters(), MAX_GRADIENT_NORM)
            optimizer.step()
            if update in (25, 50, 100, 200, 500, 1000, 2000):
                with torch.no_grad():
                    all_scores = penalty_net(torch.tensor(observations), torch.tensor(next_observations), F.one_hot(torch.tensor(actions), num_actions).float()).numpy()
                correct = (all_scores > 0) == (labels > 0.5)
                sizes = 1 / (1 + np.exp(-all_scores))
                slopes = sizes * (1 - sizes)
                print(f"    {update:5d} updates: train accuracy {correct[in_train].mean():.3f}, test accuracy {correct[~in_train].mean():.3f}; "
                      f"scores of 'changes nothing' {all_scores[labels > 0.5].min():6.1f} to {all_scores[labels > 0.5].max():5.1f}, of 'changes the state' {all_scores[labels < 0.5].min():6.1f} to {all_scores[labels < 0.5].max():5.1f}; "
                      f"slope below 0.01 in {np.mean(slopes < 0.01):.2f} of the pairs, median slope {np.median(slopes):.4f}")
