"""Training and evaluation loops with reproducible per-run artifacts."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from .agents import DQNAgent
from .env import MazeEnv
from .replay import EpisodeTransition, ReplayBuffer
from .planner import ShortestPathPlanner


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluation_pairs(env, episodes, seed):
    """The fixed list of (start, goal) pairs used for evaluation."""
    pairs = []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        pairs.append((tuple(env.position.tolist()), tuple(env.goal.tolist())))
    return pairs


def evaluate(agent, env, episodes, seed):
    successes, successful_lengths = [], []
    # Fixed evaluation seed yields the same start/goal sequence per method.
    # Materialize the evaluation pairs once, so every method sees the same set.
    pairs = evaluation_pairs(env, episodes, seed)
    for start, goal in pairs:
        obs, _ = env.reset(start=start, goal=goal)
        done = False
        length = 0
        success = False
        while not done:
            action = agent.act(obs, explore=False)
            obs, _, terminated, truncated, info = env.step(action)
            length += 1
            success = terminated
            done = terminated or truncated
        successes.append(float(success))
        if success:
            successful_lengths.append(length)
    return {"success_rate": float(np.mean(successes)),
            "mean_success_steps": float(np.mean(successful_lengths)) if successful_lengths else None}


def evaluate_threshold_interactions(agent, env, episodes, seed, threshold):
    """Count interactions required to meet threshold on a fixed evaluation batch."""
    successes = 0
    interactions = 0
    for ep in range(episodes):
        _, _ = env.reset(seed=seed + ep)
        start, goal = tuple(env.position.tolist()), tuple(env.goal.tolist())
        obs, _ = env.reset(start=start, goal=goal)
        done = False
        success = False
        while not done:
            action = agent.act(obs, explore=False)
            obs, _, terminated, truncated, _ = env.step(action)
            interactions += 1
            success = terminated
            done = terminated or truncated
        successes += int(success)
        if (ep + 1) >= int(np.ceil(episodes * threshold)) and successes / (ep + 1) >= threshold:
            return interactions
    return None


def make_heldout_layouts(size, count, seed, wall_count):
    """Create reproducible connected layouts distinct from the training layout."""
    layouts = []
    rng = np.random.default_rng(seed)
    fixed = MazeEnv(size)
    candidates = [(r, c) for r in range(1, size - 1) for c in range(1, size - 1)
                  if (r, c) not in fixed.walls]
    attempts = 0
    while len(layouts) < count and attempts < count * 100:
        attempts += 1
        selected = rng.choice(len(candidates), size=min(wall_count, len(candidates)), replace=False)
        walls = set(fixed.walls) | {candidates[int(i)] for i in selected}
        env = MazeEnv(size, walls=walls)
        free = env._valid_cells()
        if len(free) < 2:
            continue
        seen = {free[0]}; stack = [free[0]]
        while stack:
            r, c = stack.pop()
            for dr, dc in env.ACTIONS:
                nxt = (r + dr, c + dc)
                if nxt in free and nxt not in seen:
                    seen.add(nxt); stack.append(nxt)
        layout = tuple(sorted(walls))
        if len(seen) == len(free) and layout not in [tuple(sorted(x)) for x in layouts]:
            layouts.append(walls)
    if len(layouts) < count:
        raise RuntimeError("could not generate enough connected held-out layouts")
    return layouts


def evaluate_layouts(agent, config, count, episodes, seed):
    layouts = make_heldout_layouts(config["maze_size"], count, seed,
                                    config.get("heldout_extra_walls", 4))
    per_layout = []
    for index, walls in enumerate(layouts):
        env = MazeEnv(config["maze_size"], config["max_episode_steps"],
                      goal_reward=config["goal_reward"], step_penalty=config["step_penalty"],
                      walls=walls)
        result = evaluate(agent, env, episodes, seed + index * 10_000)
        result["layout"] = index
        per_layout.append(result)
    return {"success_rate": float(np.mean([x["success_rate"] for x in per_layout])),
            "mean_success_steps": float(np.mean([x["mean_success_steps"] for x in per_layout if x["mean_success_steps"] is not None])) if any(x["mean_success_steps"] is not None for x in per_layout) else None,
            "per_layout": per_layout}


def benchmark_planner(config, layouts=5, episodes=20, seed=91000):
    """Benchmark the fully informed shortest-path reference on held-out mazes."""
    policy=ShortestPathPlanner()
    summary=[]
    for layout_id,walls in enumerate(make_heldout_layouts(config["maze_size"],layouts,seed,config.get("heldout_extra_walls",4))):
        env=MazeEnv(config["maze_size"],config["max_episode_steps"],goal_reward=config["goal_reward"],step_penalty=config["step_penalty"],walls=walls)
        successes=[]; lengths=[]
        for ep in range(episodes):
            env.reset(seed=seed+layout_id*10000+ep); done=False; steps=0; success=False
            while not done:
                action=policy.act(env)
                if action is None: break
                _,_,terminated,truncated,_=env.step(action); steps+=1; success=terminated; done=terminated or truncated
            successes.append(float(success))
            if success: lengths.append(steps)
        summary.append({"layout":layout_id,"success_rate":float(np.mean(successes)),"mean_success_steps":float(np.mean(lengths)) if lengths else None})
    return {"success_rate":float(np.mean([x["success_rate"] for x in summary])),"per_layout":summary}


def train(agent_name, seed, config, output_root):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = dict(config, agent=agent_name)
    env = MazeEnv(cfg["maze_size"], cfg["max_episode_steps"],
                  goal_reward=cfg["goal_reward"], step_penalty=cfg["step_penalty"])
    agent = DQNAgent(cfg, seed)
    replay = ReplayBuffer(cfg["replay_capacity"])
    run_dir = Path(output_root) / agent_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    eval_env = MazeEnv(cfg["maze_size"], cfg["max_episode_steps"],
                       goal_reward=cfg["goal_reward"], step_penalty=cfg["step_penalty"])
    metrics_path = run_dir / "metrics.jsonl"
    env_steps = 0
    # Optional: keep the evaluation start/goal pairs out of training so the
    # evaluation set is genuinely held out (default off to match saved runs).
    excluded_pairs = set()
    if cfg.get("exclude_eval_pairs_from_training"):
        excluded_pairs = set(evaluation_pairs(eval_env, cfg["eval_episodes"], 70_000))
    with metrics_path.open("w", encoding="utf-8") as metrics:
        for episode_idx in range(cfg["train_episodes"]):
            curriculum = max(1, cfg.get("training_wall_curriculum_episodes", 1))
            wall_fraction = min(1.0, episode_idx / curriculum)
            extra_walls = int(round(cfg.get("training_extra_walls", 0) * wall_fraction))
            obs, info = env.reset(seed=seed * 100_000 + episode_idx,
                                  extra_wall_count=extra_walls)
            while excluded_pairs and (tuple(env.position.tolist()),
                                      tuple(env.goal.tolist())) in excluded_pairs:
                obs, info = env.reset(extra_wall_count=extra_walls)
            episode = []
            done = False
            losses = []
            total_reward = 0.0
            while not done:
                action = agent.act(obs)
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                intrinsic = agent.intrinsic_reward(next_info["achieved_goal"])
                stored_reward = reward + (cfg["rnd_bonus_scale"] * intrinsic
                                          if agent_name == "rnd" else 0.0)
                episode.append(EpisodeTransition(
                    obs.copy(), action, stored_reward, next_obs.copy(), terminated,
                    info["achieved_goal"].copy(), next_info["achieved_goal"].copy(),
                    info["desired_goal"].copy(),
                ))
                obs, info = next_obs, next_info
                total_reward += reward
                env_steps += 1
                done = terminated or truncated
                if env_steps >= cfg["warmup_steps"] and env_steps % cfg["train_frequency"] == 0:
                    loss = agent.update(replay.sample(cfg["batch_size"], agent.rng))
                    if loss is not None:
                        losses.append(loss)
            replay.extend_episode(episode, future_k=(cfg["her_future_k"] if agent_name == "her" else 0),
                                  env=env, rng=agent.rng)
            row = {"episode": episode_idx + 1, "env_steps": env_steps,
                   "success": bool(episode[-1].terminated), "episode_steps": len(episode),
                   "extrinsic_return": total_reward,
                   "loss": float(np.mean(losses)) if losses else None}
            if (episode_idx + 1) % cfg["eval_interval"] == 0 or episode_idx == 0:
                row.update({f"eval_{k}": v for k, v in evaluate(
                    agent, eval_env, cfg["eval_episodes"], seed=70_000).items()})
                row["interactions_to_threshold"] = evaluate_threshold_interactions(
                    agent, eval_env, cfg["eval_episodes"], 70_000,
                    cfg["success_threshold"])
                if cfg.get("heldout_layout_count", 0):
                    row["heldout_layout_eval"] = evaluate_layouts(
                        agent, cfg, cfg["heldout_layout_count"],
                        cfg["heldout_layout_episodes"], cfg["heldout_layout_seed"])
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
    torch.save(agent.online.state_dict(), run_dir / "q_network.pt")
    return run_dir
