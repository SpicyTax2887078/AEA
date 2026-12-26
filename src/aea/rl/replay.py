"""Replay memory for transitions with ragged sets of next legal actions."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transition:
    action: np.ndarray
    reward: float
    next_actions: np.ndarray | None


class Replay:
    def __init__(self, seed, capacity=4000):
        self.items = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def append(self,transition):
        self.items.append(transition)

    def sample(self,size):
        indices = self.rng.choice(len(self.items),size,replace=False)
        return [self.items[i] for i in indices]

    def __len__(self):
        return len(self.items)
