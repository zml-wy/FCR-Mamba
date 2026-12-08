import math

import torch
import torch.nn as nn


class EMADecomp(nn.Module):
    """Split time series into EMA trends and seasonal residuals."""

    def __init__(
        self,
        alpha=0.3,
        learnable=False,
        per_channel=False,
        n_channels=None,
        alpha_min=0.05,
        alpha_max=0.95,
    ):
        super().__init__()
        self.learnable = learnable
        self.per_channel = per_channel
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max

        if learnable:
            init_logit = self._alpha_to_logit(alpha, alpha_min, alpha_max)
            if per_channel:
                if n_channels is None:
                    raise ValueError("per_channel=True requires n_channels")
                self.alpha_logit = nn.Parameter(
                    torch.full((n_channels,), init_logit)
                )
            else:
                self.alpha_logit = nn.Parameter(torch.tensor(init_logit))
        else:
            self.register_buffer("alpha", torch.tensor(float(alpha)))

    @staticmethod
    def _alpha_to_logit(alpha, alpha_min=0.05, alpha_max=0.95):
        """Map the target EMA coefficient to its bounded parameter logit."""
        alpha = float(alpha)
        alpha = min(max(alpha, alpha_min + 1e-4), alpha_max - 1e-4)
        scaled = (alpha - alpha_min) / (alpha_max - alpha_min)
        return math.log(scaled / (1.0 - scaled))

    def get_alpha(self):
        """Return the effective EMA coefficient as a scalar or per-variate tensor."""
        if not self.learnable:
            return self.alpha.item()
        a = self._effective_alpha(
            device=self.alpha_logit.device,
            dtype=self.alpha_logit.dtype,
        )
        if self.per_channel:
            return a.detach().cpu()
        return a.item()

    def _effective_alpha(self, device=None, dtype=None, n_channels=None):
        if not self.learnable:
            alpha = self.alpha
        else:
            alpha = torch.sigmoid(self.alpha_logit)
            alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * alpha

        if device is not None:
            alpha = alpha.to(device=device)
        if dtype is not None:
            alpha = alpha.to(dtype=dtype)

        if self.learnable and self.per_channel:
            if n_channels is not None and alpha.shape[0] != n_channels:
                raise ValueError(
                    f"EMA has {alpha.numel()} coefficients for {n_channels} input variates"
                )
            alpha = alpha.view(1, -1)

        return alpha

    def forward(self, x):
        """
        x: (B, L, C)
        returns: seasonal, trend  each (B, L, C)
        """
        _, L, C = x.shape
        if L == 1:
            trend = x.clone()
            return x - trend, trend

        alpha = self._effective_alpha(
            device=x.device, dtype=x.dtype, n_channels=C if self.per_channel else None
        )
        one_minus = 1.0 - alpha

        # Keep the recurrence differentiable when alpha is learnable.
        trend_steps = [x[:, 0]]
        for t in range(1, L):
            trend_steps.append(
                alpha * x[:, t] + one_minus * trend_steps[-1]
            )
        trend = torch.stack(trend_steps, dim=1)

        seasonal = x - trend
        return seasonal, trend
