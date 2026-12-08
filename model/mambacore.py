"""Bidirectional selective state-space encoder for variate tokens."""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn


@lru_cache(maxsize=1)
def _cuda_scan():
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "CUDA selective scan requires mamba-ssm built for the installed PyTorch and CUDA versions."
        ) from exc
    return selective_scan_fn


def _reference_scan(u, delta, a, b, c, d, *, delta_bias, delta_softplus):
    """Evaluate the real-valued Mamba recurrence with PyTorch autograd."""
    delta = delta + delta_bias[:, None]
    if delta_softplus:
        delta = F.softplus(delta)
    state = u.new_zeros(u.shape[0], *a.shape)
    outputs = []
    for sample, step, drive, readout in zip(
        u.unbind(-1), delta.unbind(-1), b.unbind(-1), c.unbind(-1)
    ):
        decay = torch.exp(step.unsqueeze(-1) * a)
        excitation = (step * sample).unsqueeze(-1) * drive.unsqueeze(1)
        state = decay * state + excitation
        outputs.append((state * readout.unsqueeze(1)).sum(dim=-1) + sample * d)
    return torch.stack(outputs, dim=-1)


def selective_scan(u, delta, a, b, c, d, *, delta_bias, delta_softplus):
    """Dispatch a scan to the fused CUDA kernel or the CPU recurrence."""
    scan = _cuda_scan() if u.is_cuda else _reference_scan
    return scan(u, delta, a, b, c, d, delta_bias=delta_bias, delta_softplus=delta_softplus)


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class BiMamba(nn.Module):
    """Scan variate tokens in both directions using shared state-space parameters."""

    def __init__(
        self,
        d_model=96,
        expand=2,
        d_state=16,
        d_conv=3,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.1,
        conv_bias=True,
        bias=False,
        merge_mode="gate",
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = math.ceil(self.d_model / 6) if d_state == "auto" else d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.merge_mode = merge_mode

        # Each direction has its own input and gate projections.
        self.in_proj_fwd = nn.Linear(
            self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs
        )
        self.in_proj_bwd = nn.Linear(
            self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs
        )

        # Share the depthwise convolution between directions.
        self.dwconv = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            bias=conv_bias,
            **factory_kwargs,
        )

        self.act = nn.SiLU()

        # Regularize the selective parameters before each scan.
        self.ssm_dropout = nn.Dropout(dropout)

        # Share the state-space projections, transition, and skip across directions.
        x_proj = nn.Linear(
            self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs
        )
        self.x_proj_weight = nn.Parameter(x_proj.weight)  # (dt_rank + d_state*2, d_inner)
        del x_proj

        dt_proj = self._dt_init(
            self.dt_rank,
            self.d_inner,
            dt_scale,
            dt_init,
            dt_min,
            dt_max,
            dt_init_floor,
            **factory_kwargs,
        )
        self.dt_projs_weight = nn.Parameter(dt_proj.weight)
        self.dt_projs_bias = nn.Parameter(dt_proj.bias)
        self.dt_projs_bias._no_reinit = True
        del dt_proj

        A = torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device)
        A = A.expand(self.d_inner, -1).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        del A

        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True

        self.selective_scan = selective_scan

        # Learn the relative contribution of the two directions by default.
        if merge_mode == "gate":
            self.fuse_gate = nn.Sequential(
                nn.Linear(self.d_inner * 2, self.d_inner),
                nn.Sigmoid(),
            )
        elif merge_mode == "sum":
            self.fuse_gate = None
        elif merge_mode == "concat":
            self.fuse_proj = nn.Linear(self.d_inner * 2, self.d_inner)
            self.fuse_gate = None
        else:
            raise ValueError(f"Unknown merge_mode: {merge_mode}")

        self.out_proj = nn.Identity()
        if self.d_inner != self.d_model:
            self.out_proj = nn.Linear(
                self.d_inner, self.d_model, bias=bias, **factory_kwargs
            )
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _dt_init(
        dt_rank,
        d_inner,
        dt_scale=1.0,
        dt_init="random",
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        **factory_kwargs,
    ):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    def _scan_one_direction(self, x: torch.Tensor, direction: str) -> torch.Tensor:
        """Scan the token axis and return states in the original token order."""
        B, DI, H, W = x.shape

        if direction == "backward":
            x = torch.flip(x, dims=[-1])

        # Flatten the spatial dimensions for the selective scan.
        xs = x.view(B, DI, -1)  # (B, DI, L)

        # Project the step sizes, input coefficients, and readout coefficients.
        x_dbl = torch.einsum("b d l, c d -> b c l", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=1
        )
        dts = self.ssm_dropout(dts)
        Bs = self.ssm_dropout(Bs)
        Cs = self.ssm_dropout(Cs)

        dts = torch.einsum("b r l, d r -> b d l", dts, self.dt_projs_weight)

        xs = xs.float()
        dts = dts.float().contiguous()
        As = -torch.exp(self.A_log.float())  # (DI, d_state)
        Bs = Bs.float()
        Cs = Cs.float()
        Ds = self.D.float()
        dt_bias = self.dt_projs_bias.float()

        y = self.selective_scan(
            xs,
            dts,
            As,
            Bs,
            Cs,
            Ds,
            delta_bias=dt_bias,
            delta_softplus=True,
        )  # (B, DI, L)

        y = y.view(B, DI, H, W)

        if direction == "backward":
            y = torch.flip(y, dims=[-1])

        return y

    def forward(self, x: torch.Tensor, **kwargs):
        """Encode a tensor shaped (batch, 1, tokens, embedding width)."""
        _, H, W, _ = x.size()

        # Forward scan.
        xz_f = self.in_proj_fwd(x)
        x_f, z_f = xz_f.chunk(2, dim=-1)
        x_f = torch.permute(x_f, (0, 3, 1, 2)).contiguous()
        x_f = self.dwconv(x_f)[..., :H, :W]
        x_f = self.act(x_f)
        y_f = self._scan_one_direction(x_f, direction="forward")
        y_f = torch.permute(y_f, (0, 2, 3, 1)).contiguous()
        z_f = self.act(z_f)
        out_f = y_f * z_f  # (B, H, W, d_inner)

        # Backward scan.
        xz_b = self.in_proj_bwd(x)
        x_b, z_b = xz_b.chunk(2, dim=-1)
        x_b = torch.permute(x_b, (0, 3, 1, 2)).contiguous()
        x_b = self.dwconv(x_b)[..., :H, :W]
        x_b = self.act(x_b)
        y_b = self._scan_one_direction(x_b, direction="backward")
        y_b = torch.permute(y_b, (0, 2, 3, 1)).contiguous()
        z_b = self.act(z_b)
        out_b = y_b * z_b  # (B, H, W, d_inner)

        # Merge directions and restore the embedding width.
        if self.merge_mode == "gate":
            gate = self.fuse_gate(torch.cat([out_f, out_b], dim=-1))  # (B, H, W, d_inner)
            out = out_f * gate + out_b * (1.0 - gate)
        elif self.merge_mode == "sum":
            out = out_f + out_b
        else:  # concat
            out = self.fuse_proj(torch.cat([out_f, out_b], dim=-1))

        out = self.out_proj(out)
        out = self.drop(out)
        return out


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class MambaformerLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        drop_path_rate: float = 0.1,
        norm_layer: nn.Module = nn.LayerNorm,
        ssm_d_state: int = 16,
        ssm_expand: int = 1,
        ssm_conv: int = 3,
        ssm_drop_rate: float = 0.1,
        bi_merge_mode: str = "gate",  # "gate" / "sum" / "concat"
        mlp_ratio: float = 4.0,
        mlp_act_layer: nn.Module = nn.GELU,
        mlp_drop_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__()

        self.mamba_branch = ssm_expand > 0

        if self.mamba_branch:
            self.norm = norm_layer(hidden_dim)
            self.mamba = BiMamba(
                d_model=hidden_dim,
                expand=ssm_expand,
                d_state=ssm_d_state,
                d_conv=ssm_conv,
                dropout=ssm_drop_rate,
                merge_mode=bi_merge_mode,
                **kwargs,
            )

        self.mlp_branch = mlp_ratio > 0

        if self.mlp_branch:
            self.norm2 = norm_layer(hidden_dim)
            mlp_hidden_dim = int(hidden_dim * mlp_ratio)
            self.mlp = Mlp(
                in_features=hidden_dim,
                hidden_features=mlp_hidden_dim,
                act_layer=mlp_act_layer,
                drop=mlp_drop_rate,
            )

        if self.mamba_branch or self.mlp_branch:
            self.drop_path_ly = DropPath(drop_path_rate)

    def forward(self, input: torch.Tensor):
        # input: (b, h, w, c)

        x = input

        if self.mamba_branch:
            x = x + self.drop_path_ly(self.mamba(self.norm(input)))  # SSM

        if self.mlp_branch:
            x = x + self.drop_path_ly(self.mlp(self.norm2(x)))  # FFN

        return x


class Mambaformer(nn.Module):
    """Stack bidirectional state-space blocks at one embedding width."""

    def __init__(
        self,
        dim,
        depth,
        expand=2,
        ssm_drop_rate=0.1,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        ssm_d_state=16,
        ssm_conv=3,
        bi_merge_mode="gate",
        mlp_ratio=0,
        mlp_drop_rate=0.1,
        **kwargs,
    ):
        super().__init__()

        self.blocks = nn.ModuleList(
            [
                MambaformerLayer(
                    dim,
                    ssm_expand=expand,
                    ssm_d_state=ssm_d_state,
                    ssm_conv=ssm_conv,
                    ssm_drop_rate=ssm_drop_rate,
                    bi_merge_mode=bi_merge_mode,
                    mlp_ratio=mlp_ratio,
                    mlp_drop_rate=mlp_drop_rate,
                    drop_path_rate=(
                        drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
                    ),
                    norm_layer=norm_layer,
                    **kwargs,
                )
                for i in range(depth)
            ]
        )

    def forward(self, x):
        # x: (b, h, w, c), l: seq_len

        for blk in self.blocks:
            x = blk(x)  # (b, h, w, c)

        return x


class MambaForSeriesForecasting(nn.Module):
    """Encode the residual-stream tokens before contextual refinement."""

    def __init__(
        self,
        dims=(768,),
        depths=(4,),
        ssm_expand=2,
        ssm_d_state=16,
        ssm_conv=3,
        ssm_drop_rate=0.1,
        bi_merge_mode="gate",
        mlp_ratio=4,
        mlp_drop_rate=0.1,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.num_layers = len(depths)

        # stochastic depth decay rule
        dpr = torch.linspace(0, drop_path_rate, sum(depths) + 1)[1:].tolist()

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = Mambaformer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                expand=ssm_expand,
                ssm_d_state=ssm_d_state,
                ssm_conv=ssm_conv,
                ssm_drop_rate=ssm_drop_rate,
                bi_merge_mode=bi_merge_mode,
                mlp_ratio=mlp_ratio,
                mlp_drop_rate=mlp_drop_rate,
                drop_path_rate=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
            )
            self.layers.append(layer)

        self.norm = norm_layer(dims[-1])

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # x: (b, h, w, c)

        for layer in self.layers:
            x = layer(x)  # b h w c

        x = self.norm(x)  # b h w c

        return x
