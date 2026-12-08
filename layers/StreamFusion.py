import torch
import torch.nn as nn


class StreamFusion(nn.Module):
    """Fuse seasonal and trend predictions with a shared nonlinear projection."""

    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, y_seasonal, y_trend):
        stacked = torch.stack([y_seasonal, y_trend], dim=-1)
        return self.net(stacked).squeeze(-1)
