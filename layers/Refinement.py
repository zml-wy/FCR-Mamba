import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossVariableAttention(nn.Module):
    """Learn cross-variate interactions or apply fixed interaction controls."""

    def __init__(
        self,
        d_model,
        n_heads=4,
        dropout=0.1,
        max_full_attn_vars=64,
        interaction="learned",
        num_vars=None,
        random_neighbors=8,
        random_seed=2024,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        if interaction not in {"learned", "uniform", "random_neighbors"}:
            raise ValueError(f"Unsupported refinement interaction: {interaction}")
        if interaction == "random_neighbors" and (num_vars is None or num_vars <= 0):
            raise ValueError("random_neighbors refinement requires a positive num_vars")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.max_full_attn_vars = max_full_attn_vars
        self.interaction = interaction
        self.random_neighbors = max(1, int(random_neighbors))
        self.random_seed = int(random_seed)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

        if interaction == "random_neighbors":
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.random_seed)
            indices = self._build_random_neighbors(num_vars, self.random_neighbors, generator)
        else:
            indices = torch.empty(0, 0, dtype=torch.long)
        self.register_buffer("random_neighbor_indices", indices, persistent=True)

    @staticmethod
    def _build_random_neighbors(num_vars, num_neighbors, generator):
        if num_vars == 1:
            return torch.zeros(1, 1, dtype=torch.long)

        num_neighbors = min(num_neighbors, num_vars - 1)
        base = torch.arange(num_vars).unsqueeze(1)
        sampled = torch.randint(
            0, num_vars - 1, (num_vars, num_neighbors), generator=generator
        )
        return sampled + (sampled >= base).long()

    def _reshape_heads(self, x, B, T, N):
        return x.reshape(B * T, N, self.n_heads, self.d_k).transpose(1, 2)

    def _full_attention(self, q, k, v, B, T, N):
        logits = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(self.dropout(attn), v)
        out = out.transpose(1, 2).reshape(B * T, N, self.d_model)
        return self.out_proj(out).reshape(B, T, N, self.d_model)

    def _linear_attention(self, q, k, v, B, T, N):
        # The kernelized contractions are linear in the number of tokens.
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        kv = torch.matmul(k.transpose(-2, -1), v)
        k_sum = k.sum(dim=-2, keepdim=True)
        out = torch.matmul(q, kv)
        normalizer = torch.matmul(q, k_sum.transpose(-2, -1)).clamp(min=1e-6)
        out = out / normalizer
        out = out.transpose(1, 2).reshape(B * T, N, self.d_model)
        return self.out_proj(out).reshape(B, T, N, self.d_model)

    def _uniform_interaction(self, v, B, T, N):
        mixed = v.mean(dim=-2, keepdim=True).expand_as(v)
        out = mixed.transpose(1, 2).reshape(B * T, N, self.d_model)
        return self.out_proj(out).reshape(B, T, N, self.d_model)

    def _random_neighbor_interaction(self, v, B, T, N):
        indices = self.random_neighbor_indices
        if indices.shape[0] != N:
            # Calendar covariates are appended as extra tokens at runtime on
            # some datasets. Rebuild the fixed topology deterministically so
            # every forward pass still uses the same random-neighbor control.
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.random_seed + N)
            indices = self._build_random_neighbors(
                N, self.random_neighbors, generator
            )
        indices = indices.to(v.device)
        mixed = v[:, :, indices, :].mean(dim=3)
        out = mixed.transpose(1, 2).reshape(B * T, N, self.d_model)
        return self.out_proj(out).reshape(B, T, N, self.d_model)

    def forward(self, x):
        """
        x: (B, T, N, D)
        returns: (B, T, N, D)
        """
        B, T, N, D = x.shape
        x_flat = x.reshape(B * T, N, D)

        q = self._reshape_heads(self.q_proj(x_flat), B, T, N)
        k = self._reshape_heads(self.k_proj(x_flat), B, T, N)
        v = self._reshape_heads(self.v_proj(x_flat), B, T, N)

        if self.interaction == "uniform":
            out = self._uniform_interaction(v, B, T, N)
        elif self.interaction == "random_neighbors":
            out = self._random_neighbor_interaction(v, B, T, N)
        elif N <= self.max_full_attn_vars:
            out = self._full_attention(q, k, v, B, T, N)
        else:
            out = self._linear_attention(q, k, v, B, T, N)
        return out


class CrossVariableRefinement(nn.Module):
    """Apply pre-normalized cross-variate interactions with a residual connection."""

    def __init__(
        self,
        d_model,
        n_heads=4,
        dropout=0.1,
        max_full_attn_vars=64,
        interaction="learned",
        num_vars=None,
        random_neighbors=8,
        random_seed=2024,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.cross_attn = CrossVariableAttention(
            d_model,
            n_heads,
            dropout,
            max_full_attn_vars,
            interaction,
            num_vars,
            random_neighbors,
            random_seed,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.cross_attn(self.norm(x)))


class VariableWiseFFN(nn.Module):
    """Apply the same feed-forward network independently to each token."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, N, D = x.shape
        h = x.reshape(B * T, N, D)
        h = h + self.dropout(self.fc2(self.act(self.fc1(self.norm(h)))))
        return h.reshape(B, T, N, D)


class RefinementBlock(nn.Module):
    """Refine tokens with cross-variate attention and a variate-wise feed-forward network."""

    def __init__(
        self,
        d_model,
        n_heads=4,
        d_ff=None,
        dropout=0.1,
        max_full_attn_vars=64,
        interaction="learned",
        num_vars=None,
        random_neighbors=8,
        random_seed=2024,
    ):
        super().__init__()
        d_ff = d_ff or d_model * 4
        self.cross_refine = CrossVariableRefinement(
            d_model,
            n_heads,
            dropout,
            max_full_attn_vars,
            interaction,
            num_vars,
            random_neighbors,
            random_seed,
        )
        self.ffn = VariableWiseFFN(d_model, d_ff, dropout)

    def forward(self, x):
        x = self.cross_refine(x)
        x = self.ffn(x)
        return x
