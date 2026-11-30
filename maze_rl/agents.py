"""DQN, HER-DQN, and RND-DQN training implementation."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .networks import QNetwork, RNDNetwork


class DQNAgent:
    def __init__(self, config, seed=0):
        self.cfg = config
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(config["device"] if config["device"] != "auto"
                                   else ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        observation_size=4+(config["maze_size"]**2 if config.get("include_walls_in_observation", False) else 0)
        self.online = QNetwork(observation_size=observation_size, hidden_size=config["hidden_size"]).to(self.device)
        self.target = copy.deepcopy(self.online).to(self.device)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config["learning_rate"])
        self.loss_fn = nn.SmoothL1Loss()
        self.steps = 0
        self.rnd = None
        if config.get("agent") == "rnd":
            self.rnd_target = RNDNetwork(feature_size=config["rnd_feature_size"]).to(self.device)
            self.rnd_predictor = RNDNetwork(feature_size=config["rnd_feature_size"]).to(self.device)
            self.rnd_target.eval()
            for p in self.rnd_target.parameters():
                p.requires_grad_(False)
            self.rnd_optimizer = torch.optim.Adam(self.rnd_predictor.parameters(),
                                                  lr=config["rnd_learning_rate"])
            self.rnd_error_mean = 0.0
            self.rnd_error_var = 1.0
            self.rnd_error_count = 1e-4

    def act(self, observation, *, explore=True):
        if explore:
            eps = max(self.cfg["epsilon_end"], self.cfg["epsilon_start"] -
                      (self.cfg["epsilon_start"] - self.cfg["epsilon_end"])
                      * self.steps / max(1, self.cfg["epsilon_decay_steps"]))
            if self.rng.random() < eps:
                return int(self.rng.integers(4))
        with torch.no_grad():
            x = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online(x).argmax(dim=1).item())

    def intrinsic_reward(self, next_achieved_goal):
        if not hasattr(self, "rnd_predictor"):
            return 0.0
        x = torch.as_tensor(next_achieved_goal, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            err = (self.rnd_predictor(x) - self.rnd_target(x)).pow(2).mean()
        value = float(err.item())
        self.rnd_error_count += 1.0
        delta = value - self.rnd_error_mean
        self.rnd_error_mean += delta / self.rnd_error_count
        self.rnd_error_var += delta * (value - self.rnd_error_mean)
        variance = self.rnd_error_var / self.rnd_error_count
        return value / (variance**0.5 + 1e-8)

    def update(self, batch):
        if batch is None:
            return None
        device = self.device
        obs = torch.as_tensor(batch["observations"], dtype=torch.float32, device=device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.int64, device=device).unsqueeze(1)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=device)
        nxt = torch.as_tensor(batch["next_observations"], dtype=torch.float32, device=device)
        terminated = torch.as_tensor(batch["terminated"], dtype=torch.float32, device=device)
        with torch.no_grad():
            td_target = rewards + self.cfg["gamma"] * (1.0 - terminated) * self.target(nxt).max(1).values
        q = self.online(obs).gather(1, actions).squeeze(1)
        loss = self.loss_fn(q, td_target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        if hasattr(self, "rnd_predictor"):
            states = torch.as_tensor(batch["next_achieved_goals"], dtype=torch.float32, device=device)
            with torch.no_grad():
                targets = self.rnd_target(states)
            prediction_loss = (self.rnd_predictor(states) - targets).pow(2).mean()
            self.rnd_optimizer.zero_grad(set_to_none=True)
            prediction_loss.backward()
            self.rnd_optimizer.step()
        self.steps += 1
        if self.steps % self.cfg["target_update_interval"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())
