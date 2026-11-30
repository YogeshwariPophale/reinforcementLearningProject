"""Replay memory, including future-goal HER relabeling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class EpisodeTransition:
    observation: np.ndarray
    action: int
    reward: float
    next_observation: np.ndarray
    terminated: bool
    achieved_goal: np.ndarray
    next_achieved_goal: np.ndarray
    desired_goal: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.data = deque(maxlen=capacity)

    def add(self, transition: EpisodeTransition):
        self.data.append(transition)

    def extend_episode(self, episode, *, future_k=0, env=None, rng=None):
        rng = rng or np.random.default_rng()
        for i, item in enumerate(episode):
            self.add(item)
            if future_k and env is not None:
                future_indices = rng.integers(i, len(episode), size=future_k)
                for j in future_indices:
                    future_goal = episode[int(j)].next_achieved_goal.copy()
                    obs = env.goal_observation(item.achieved_goal, future_goal)
                    next_obs = env.goal_observation(item.next_achieved_goal, future_goal)
                    success = bool(np.array_equal(item.next_achieved_goal, future_goal))
                    self.add(EpisodeTransition(
                        obs, item.action, env.compute_reward(item.next_achieved_goal, future_goal),
                        next_obs, success, item.achieved_goal.copy(),
                        item.next_achieved_goal.copy(), future_goal,
                    ))

    def sample(self, batch_size: int, rng=None):
        if len(self.data) < batch_size:
            return None
        rng = rng or np.random.default_rng()
        indices = rng.choice(len(self.data), size=batch_size, replace=False)
        items = [self.data[int(i)] for i in indices]
        return {
            "observations": np.stack([x.observation for x in items]),
            "actions": np.asarray([x.action for x in items], dtype=np.int64),
            "rewards": np.asarray([x.reward for x in items], dtype=np.float32),
            "next_observations": np.stack([x.next_observation for x in items]),
            "terminated": np.asarray([x.terminated for x in items], dtype=np.float32),
            "next_achieved_goals": np.stack([x.next_achieved_goal for x in items]),
            "desired_goals": np.stack([x.desired_goal for x in items]),
        }

    def __len__(self):
        return len(self.data)
