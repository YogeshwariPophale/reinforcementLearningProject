"""PyTorch networks shared by the agents."""

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, observation_size=4, action_count=4, hidden_size=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(observation_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, x):
        return self.layers(x)


class RNDNetwork(nn.Module):
    def __init__(self, input_size=2, feature_size=64, hidden_size=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, feature_size),
        )

    def forward(self, x):
        return self.layers(x)
