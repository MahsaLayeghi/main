"""A moderately-sized MLP for benchmarking. Fixed architecture — do not modify."""
import torch.nn as nn


class BenchMLP(nn.Module):
    def __init__(self, in_features: int = 512, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.net(x)
