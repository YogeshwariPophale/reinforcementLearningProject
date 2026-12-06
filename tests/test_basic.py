"""Sanity checks for the maze environment, HER relabeling and pair bookkeeping.

Run from the repository root:  python -m unittest discover tests
"""

import unittest

import numpy as np

from maze_rl.env import MazeEnv
from maze_rl.heldout import training_pairs
from maze_rl.replay import EpisodeTransition, ReplayBuffer


class EnvTests(unittest.TestCase):
    def test_goal_gives_plus_ten_and_terminates(self):
        env = MazeEnv(9, 100)
        env.reset(start=(0, 0), goal=(0, 1))
        _, reward, terminated, truncated, _ = env.step(1)  # move right
        self.assertEqual(reward, 10.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)

    def test_other_steps_cost_minus_one(self):
        env = MazeEnv(9, 100)
        env.reset(start=(0, 0), goal=(0, 8))
        _, reward, terminated, _, _ = env.step(2)  # move down
        self.assertEqual(reward, -1.0)
        self.assertFalse(terminated)

    def test_walls_and_borders_block_movement(self):
        env = MazeEnv(9, 100)
        env.reset(start=(0, 0), goal=(0, 8))
        env.step(0)  # up: outside the grid
        self.assertEqual(tuple(env.position), (0, 0))
        env.reset(start=(1, 1), goal=(0, 8))
        env.step(1)  # right into the wall at (1, 2)
        self.assertEqual(tuple(env.position), (1, 1))

    def test_episode_truncates_at_step_limit(self):
        env = MazeEnv(9, 5)
        env.reset(start=(0, 0), goal=(8, 8))
        for _ in range(5):
            _, _, terminated, truncated, _ = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_fixed_maze_has_15_walls_and_66_free_cells(self):
        env = MazeEnv(9, 100)
        self.assertEqual(len(env.walls), 15)
        self.assertEqual(len(env._valid_cells()), 66)

    def test_free_cells_are_connected(self):
        self.assertTrue(MazeEnv(9, 100)._is_connected())


class HerTests(unittest.TestCase):
    def test_relabeled_final_transition_is_a_success(self):
        env = MazeEnv(9, 100)
        env.reset(start=(0, 0), goal=(8, 8))
        episode, obs = [], env._observation()
        for action in (1, 1):  # two moves right, goal never reached
            before = env.position.copy()
            nxt, reward, terminated, _, _ = env.step(action)
            episode.append(EpisodeTransition(
                obs, action, reward, nxt, terminated, before,
                env.position.copy(), env.goal.copy()))
            obs = nxt
        buffer = ReplayBuffer(100)
        buffer.extend_episode(episode, future_k=4, env=env, rng=np.random.default_rng(0))
        self.assertEqual(len(buffer), 2 + 2 * 4)
        relabeled = [t for t in buffer.data if t.terminated]
        self.assertTrue(relabeled)
        for t in relabeled:
            self.assertEqual(t.reward, 10.0)
            self.assertTrue(np.array_equal(t.next_achieved_goal, t.desired_goal))
        # The original transitions keep the original goal and a -1 reward.
        self.assertEqual(buffer.data[0].reward, -1.0)


class PairTests(unittest.TestCase):
    def test_training_pairs_are_reproducible_and_valid(self):
        first = training_pairs(0, 50)
        self.assertEqual(first, training_pairs(0, 50))
        free = set(MazeEnv(9, 100)._valid_cells())
        for start, goal in first:
            self.assertIn(start, free)
            self.assertIn(goal, free)
            self.assertNotEqual(start, goal)


if __name__ == "__main__":
    unittest.main()
