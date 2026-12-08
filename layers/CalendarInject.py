import torch
import torch.nn as nn


class MarkDropout(nn.Module):
    """Drop calendar features and whole calendar histories during training."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x_mark):
        """
        Apply feature-level and per-sample masks to calendar histories.
        """
        if x_mark is None:
            return None
        if not self.training or self.drop_prob <= 0.0:
            return x_mark

        out = x_mark

        feat_mask = (
            torch.rand(
                1, 1, out.size(-1),
                device=out.device,
                dtype=out.dtype,
            )
            >= self.drop_prob
        )
        out = out * feat_mask

        sample_mask = (
            torch.rand(
                out.size(0), 1, 1,
                device=out.device,
                dtype=out.dtype,
            )
            >= self.drop_prob
        )
        out = out * sample_mask

        return out
