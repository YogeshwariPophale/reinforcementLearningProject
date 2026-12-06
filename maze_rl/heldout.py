"""Re-evaluate saved checkpoints on start/goal pairs never seen in training.

The 30-pair evaluation set used during training is sampled from the same pool
as the training start/goal pairs, so some of those pairs also appear in
training. This module rebuilds the exact training pairs for each seed from the
training seeds, then evaluates the saved greedy policy on every remaining
(unseen) start/goal pair, overall and by shortest-path distance.

It needs only numpy: weights are read with torch if available, otherwise
directly from the checkpoint file.
"""

from __future__ import annotations

import json
import pickle
import zipfile
from collections import deque
from pathlib import Path

import numpy as np

from .env import MazeEnv

BUCKETS = (("short (1-5)", 1, 5), ("medium (6-10)", 6, 10), ("long (11+)", 11, 10**6))


def load_weights(path):
    """Return the Q-network state dict as numpy arrays."""
    try:
        import torch
        state = torch.load(path, map_location="cpu", weights_only=True)
        return {k: v.detach().cpu().numpy() for k, v in state.items()}
    except ImportError:
        return _load_without_torch(path)


def _load_without_torch(path):
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        root = names[0].split("/")[0]
        storages = {}

        class _Storage:
            def __init__(self, dtype):
                self.dtype = dtype

        def rebuild(storage, offset, size, stride, *_):
            data = storages[storage.key]
            flat = np.frombuffer(data, dtype=storage.dtype)
            out = np.lib.stride_tricks.as_strided(
                flat[offset:], shape=tuple(size),
                strides=tuple(s * flat.itemsize for s in stride))
            return np.array(out)

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name == "_rebuild_tensor_v2":
                    return rebuild
                if name == "FloatStorage":
                    return lambda: _Storage(np.float32)
                if module == "collections" and name == "OrderedDict":
                    from collections import OrderedDict
                    return OrderedDict
                raise pickle.UnpicklingError(f"unsupported object {module}.{name}")

            def persistent_load(self, pid):
                _, storage_type, key, _, _ = pid
                storage = storage_type()
                storage.key = key
                storages[key] = zf.read(f"{root}/data/{key}")
                return storage

        return {k: np.asarray(v) for k, v in
                _Unpickler(zf.open(f"{root}/data.pkl")).load().items()}


def make_policy(weights):
    w0, b0 = weights["layers.0.weight"], weights["layers.0.bias"]
    w1, b1 = weights["layers.2.weight"], weights["layers.2.bias"]
    w2, b2 = weights["layers.4.weight"], weights["layers.4.bias"]

    def act(obs):
        h = np.maximum(w0 @ obs + b0, 0.0)
        h = np.maximum(w1 @ h + b1, 0.0)
        return int(np.argmax(w2 @ h + b2))
    return act


def training_pairs(seed, episodes, size=9, max_steps=100):
    """Exact start/goal pairs the training loop drew for this seed."""
    env = MazeEnv(size, max_steps)
    pairs = set()
    for ep in range(episodes):
        env.reset(seed=seed * 100_000 + ep)
        pairs.add((tuple(int(x) for x in env.position), tuple(int(x) for x in env.goal)))
    return pairs


def shortest_distances(env):
    """BFS distance from every free cell to every free cell."""
    dist = {}
    for source in env._valid_cells():
        seen = {source: 0}
        queue = deque([source])
        while queue:
            r, c = queue.popleft()
            for dr, dc in env.ACTIONS:
                nxt = (r + dr, c + dc)
                if nxt in seen or nxt in env.walls:
                    continue
                if 0 <= nxt[0] < env.size and 0 <= nxt[1] < env.size:
                    seen[nxt] = seen[(r, c)] + 1
                    queue.append(nxt)
        dist[source] = seen
    return dist


def rollout(env, act, start, goal):
    obs, _ = env.reset(start=start, goal=goal)
    for step in range(1, env.max_steps + 1):
        obs, _, terminated, truncated, _ = env.step(act(obs))
        if terminated:
            return True, step
        if truncated:
            break
    return False, env.max_steps


def evaluate_run(run_dir, config):
    seed = int(Path(run_dir).name.split("_")[1])
    env = MazeEnv(config["maze_size"], config["max_episode_steps"],
                  goal_reward=config["goal_reward"], step_penalty=config["step_penalty"])
    seen = training_pairs(seed, config["train_episodes"], config["maze_size"],
                          config["max_episode_steps"])
    dist = shortest_distances(env)
    cells = env._valid_cells()
    unseen = [(s, g) for s in cells for g in cells if s != g and (s, g) not in seen]
    act = make_policy(load_weights(Path(run_dir) / "q_network.pt"))
    rows = []
    for start, goal in unseen:
        ok, steps = rollout(env, act, start, goal)
        rows.append((dist[start][goal], ok, steps))
    result = {"seed": seed, "pairs_total": len(cells) * (len(cells) - 1),
              "pairs_seen_in_training": len(seen), "pairs_unseen": len(unseen),
              "success_rate": float(np.mean([r[1] for r in rows])),
              "by_distance": {}}
    for label, low, high in BUCKETS:
        sel = [r for r in rows if low <= r[0] <= high]
        if sel:
            result["by_distance"][label] = {
                "pairs": len(sel), "success_rate": float(np.mean([r[1] for r in sel]))}
    return result


def run(results_dir, config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    root = Path(results_dir)
    summary = {}
    for method_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        runs = [evaluate_run(d, config) for d in sorted(method_dir.glob("seed_*"))
                if (d / "q_network.pt").exists()]
        if not runs:
            continue
        rates = [r["success_rate"] for r in runs]
        summary[method_dir.name] = {
            "runs": runs,
            "mean_success_rate": float(np.mean(rates)),
            "sample_sd": float(np.std(rates, ddof=1)) if len(rates) > 1 else None,
            "seeds_meeting_threshold": int(sum(x >= config["success_threshold"] for x in rates)),
        }
    (root / "unseen_pair_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
