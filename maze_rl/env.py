"""Sparse-reward goal-conditioned grid maze."""

from __future__ import annotations

import numpy as np


class MazeEnv:
    ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))

    def __init__(self, size=9, max_steps=100, *, goal_reward=10.0, step_penalty=-1.0,
                 walls=None, include_walls_in_observation=False):
        if size < 5:
            raise ValueError("size must be at least 5")
        self.size, self.max_steps = size, max_steps
        self.goal_reward, self.step_penalty = float(goal_reward), float(step_penalty)
        default_walls = {(1,2),(2,2),(3,2),(5,2),(6,2),(2,4),(3,4),(4,4),(5,4),(6,4),(1,6),(2,6),(4,6),(5,6),(6,6)}
        self.walls = set(default_walls if walls is None else map(tuple, walls))
        self.include_walls_in_observation = include_walls_in_observation
        self.default_walls = set(self.walls)
        if any(not (0 <= r < size and 0 <= c < size) for r, c in self.walls):
            raise ValueError("wall coordinates must be inside the maze")
        self._rng = np.random.default_rng()

    def _valid_cells(self):
        return [(r,c) for r in range(self.size) for c in range(self.size) if (r,c) not in self.walls]

    def _is_connected(self):
        free=set(self._valid_cells())
        if not free: return False
        seen={next(iter(free))}; stack=list(seen)
        while stack:
            r,c=stack.pop()
            for dr,dc in self.ACTIONS:
                nxt=(r+dr,c+dc)
                if nxt in free and nxt not in seen:
                    seen.add(nxt); stack.append(nxt)
        return seen==free

    def reset(self, seed=None, *, start=None, goal=None, walls=None,
              extra_wall_count=0):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if walls is not None:
            self.walls = set(map(tuple, walls))
        elif extra_wall_count:
            candidates = [(r,c) for r in range(1,self.size-1) for c in range(1,self.size-1)
                          if (r,c) not in self.default_walls]
            for _ in range(200):
                self.walls=set(self.default_walls)
                self.walls.update(candidates[int(i)] for i in self._rng.choice(
                    len(candidates), size=min(extra_wall_count,len(candidates)), replace=False))
                if self._is_connected(): break
            else:
                self.walls=set(self.default_walls)
        else:
            self.walls = set(self.default_walls)
        cells = self._valid_cells()
        pair = self._rng.choice(len(cells), 2, replace=False)
        start = cells[int(pair[0])] if start is None else tuple(start)
        goal = cells[int(pair[1])] if goal is None else tuple(goal)
        if start not in cells or goal not in cells or start == goal:
            raise ValueError("start and goal must be distinct free cells")
        self.position, self.goal = np.array(start), np.array(goal)
        self.steps = 0
        return self._observation(), {"achieved_goal": self.position.copy(), "desired_goal": self.goal.copy()}

    def _normalize(self, pos):
        return np.asarray(pos, dtype=np.float32) / (self.size - 1)

    def _observation(self):
        return self.goal_observation(self.position,self.goal)

    def goal_observation(self, achieved_goal, desired_goal):
        parts=[self._normalize(achieved_goal),self._normalize(desired_goal)]
        if self.include_walls_in_observation:
            mask=np.zeros((self.size,self.size),dtype=np.float32)
            for r,c in self.walls: mask[r,c]=1.0
            parts.append(mask.ravel())
        return np.concatenate(parts).astype(np.float32)

    def step(self, action):
        if not 0 <= int(action) < len(self.ACTIONS):
            raise ValueError("action must be one of 0, 1, 2, 3")
        candidate = self.position + np.asarray(self.ACTIONS[int(action)])
        if (0 <= candidate[0] < self.size and 0 <= candidate[1] < self.size
                and tuple(candidate) not in self.walls):
            self.position = candidate
        self.steps += 1
        success = bool(np.array_equal(self.position, self.goal))
        truncated = self.steps >= self.max_steps and not success
        reward = self.goal_reward if success else self.step_penalty
        return self._observation(), reward, success, truncated, {
            "success": success, "achieved_goal": self.position.copy(),
            "desired_goal": self.goal.copy(),
            "distance": int(np.abs(self.position-self.goal).sum()),
        }

    def compute_reward(self, achieved_goal, desired_goal):
        return self.goal_reward if np.array_equal(achieved_goal, desired_goal) else self.step_penalty
