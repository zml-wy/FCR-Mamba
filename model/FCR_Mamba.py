"""FCR-Mamba for multivariate time-series forecasting."""

import torch
import torch.nn as nn

from layers.CalendarInject import MarkDropout
from layers.Embed import SeriesEmbedding
from layers.EMADecomp import EMADecomp
from layers.RevIN import RevIN
from layers.Refinement import RefinementBlock
from layers.StreamFusion import StreamFusion
from model.mambacore import MambaForSeriesForecasting


def _parse_kernel_sizes(kernels):
    if isinstance(kernels, str):
        kernels = [k.strip() for k in kernels.split(",") if k.strip()]
    parsed = tuple(int(k) for k in kernels)
    if not parsed:
        raise ValueError("temporal_kernels must contain at least one kernel size")
    for k in parsed:
        if k <= 0 or k % 2 == 0:
            raise ValueError("temporal_kernels must be positive odd integers")
    return parsed


class TemporalFeatureExtractor(nn.Module):
    """
    Multi-scale temporal extractor before SeriesEmbedding compresses the time axis.

    It keeps the seasonal tensor shape unchanged: (B, L, N) -> (B, L, N).
    """

    def __init__(
        self,
        num_vars,
        dropout=0.1,
        kernels=(3, 5, 7),
        gate_init=-4.0,
        max_residual_scale=0.05,
    ):
        super().__init__()
        self.kernels = _parse_kernel_sizes(kernels)
        self.max_residual_scale = float(max_residual_scale)

        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    in_channels=num_vars,
                    out_channels=num_vars,
                    kernel_size=k,
                    padding=k // 2,
                    groups=num_vars,
                ),
                nn.GELU(),
            )
            for k in self.kernels
        ])
        self.scale_mix = nn.Sequential(
            nn.Conv1d(
                in_channels=num_vars * len(self.kernels),
                out_channels=num_vars,
                kernel_size=1,
                groups=num_vars,
            ),
            nn.Dropout(dropout),
        )
        self.residual_gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x):
        # x: (B, L, N)
        h = x.transpose(1, 2)
        feats = [branch(h) for branch in self.branches]
        h = torch.stack(feats, dim=2).flatten(1, 2)
        h = self.scale_mix(h).transpose(1, 2)
        scale = self.max_residual_scale * torch.sigmoid(self.residual_gate)
        return x + scale * h


class TrendLayer(nn.Module):
    """Project and smooth each variate in the trend stream."""

    def __init__(self, in_len, out_len, pool_kernel=3):
        super().__init__()
        self.proj = nn.Linear(in_len, out_len)
        self.norm = nn.LayerNorm(out_len)
        if pool_kernel > 1:
            self.pool = nn.AvgPool1d(
                kernel_size=pool_kernel,
                stride=1,
                padding=pool_kernel // 2,
            )
        else:
            self.pool = None

    def forward(self, x):
        # x: (B, N, L)
        x = self.norm(self.proj(x))
        if self.pool is not None:
            x = self.pool(x)
        return x


class TrendHead(nn.Module):
    """Map the trend of each variate to the prediction horizon."""

    def __init__(self, seq_len, pred_len, n_layers=2, pool_kernel=3):
        super().__init__()
        if n_layers <= 1:
            self.stages = nn.ModuleList([
                nn.Linear(seq_len, pred_len),
            ])
        else:
            hidden = max(pred_len, seq_len // 2)
            self.stages = nn.ModuleList([
                TrendLayer(seq_len, hidden, pool_kernel),
                nn.Linear(hidden, pred_len),
            ])

    def forward(self, x):
        """
        x: (B, L, N)
        returns: (B, T, N)
        """
        h = x.permute(0, 2, 1)
        for stage in self.stages:
            h = stage(h)
        return h.permute(0, 2, 1)


class Model(nn.Module):
    """Decompose each series over time, then refine residual tokens across variates."""

    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.use_norm = config.use_norm
        self.use_mark = config.use_mark
        self.mark_drop_prob = getattr(config, "mark_drop_prob", 0.0)
        self.d_model = config.d_model
        self.refine_layers = getattr(config, 'refine_layers', 2)
        self.use_refinement = getattr(config, 'use_refinement', True)
        if self.use_refinement and self.refine_layers <= 0:
            self.refine_layers = 0
            self.use_refinement = False
        self.ema_alpha = getattr(config, 'ema_alpha', 0.3)
        self.learnable_ema = getattr(config, 'learnable_ema', True)
        self.ema_per_channel = getattr(config, 'ema_per_channel', False)
        self.use_decomp = getattr(config, 'use_decomp', True)
        self.use_trend = getattr(config, 'use_trend', True)
        if not self.use_decomp:
            self.use_trend = False
        self.max_full_attn_vars = getattr(config, 'refine_max_full_attn', 64)
        self.refine_interaction = getattr(config, 'refine_interaction', 'learned')
        self.refine_layer_fusion = getattr(config, 'refine_layer_fusion', 'learned')
        if self.refine_layer_fusion not in {'learned', 'uniform', 'last', 'first_last'}:
            raise ValueError(
                f"Unsupported refine_layer_fusion: {self.refine_layer_fusion}"
            )
        self.refine_random_neighbors = getattr(config, 'refine_random_neighbors', 8)
        self.refine_random_seed = getattr(config, 'seed', 2024)
        self.use_temporal_extractor = getattr(config, 'use_temporal_extractor', True)
        self.temporal_kernels = _parse_kernel_sizes(
            getattr(config, 'temporal_kernels', (3, 5, 7))
        )
        self.temporal_gate_init = getattr(config, 'temporal_gate_init', -4.0)
        self.temporal_max_scale = getattr(config, 'temporal_max_scale', 0.05)
        self.temporal_low_dim_threshold = getattr(
            config, 'temporal_low_dim_threshold', 400
        )
        self.temporal_low_dim_max_scale = getattr(
            config, 'temporal_low_dim_max_scale', 1.0
        )
        self.temporal_low_dim_gate_init = getattr(
            config, 'temporal_low_dim_gate_init', -2.0
        )
        if config.enc_in <= self.temporal_low_dim_threshold:
            self.temporal_max_scale = self.temporal_low_dim_max_scale
            self.temporal_gate_init = self.temporal_low_dim_gate_init

        if self.use_norm:
            self.revin_layer = RevIN(config.enc_in, affine=config.revin_affine)

        if self.use_decomp:
            self.decomp = EMADecomp(
                alpha=self.ema_alpha,
                learnable=self.learnable_ema,
                per_channel=self.ema_per_channel,
                n_channels=config.enc_in if self.ema_per_channel else None,
            )
        else:
            self.decomp = None

        self.mark_dropout = MarkDropout(drop_prob=self.mark_drop_prob)

        if self.use_temporal_extractor:
            self.temporal_extractor = TemporalFeatureExtractor(
                num_vars=config.enc_in,
                dropout=config.dropout,
                kernels=self.temporal_kernels,
                gate_init=self.temporal_gate_init,
                max_residual_scale=self.temporal_max_scale,
            )
        else:
            self.temporal_extractor = nn.Identity()

        self.seasonal_embedding = SeriesEmbedding(
            config.seq_len,
            config.d_model,
            config.dropout,
        )
        self.seasonal_embed_norm = nn.LayerNorm(config.d_model)

        self.seasonal_mamba = MambaForSeriesForecasting(
            dims=[config.d_model],
            depths=[config.e_layers],
            ssm_expand=config.ssm_expand,
            ssm_drop_rate=config.dropout,
            bi_merge_mode=getattr(config, 'bi_merge_mode', 'gate'),
            mlp_ratio=config.r_ff,
            mlp_drop_rate=config.dropout,
            drop_path_rate=config.dropout,
        )
        self.seasonal_mamba_norm = nn.LayerNorm(config.d_model)

        if self.use_refinement:
            self.seasonal_refinement = nn.ModuleList([
                RefinementBlock(
                    d_model=config.d_model,
                    n_heads=getattr(config, 'refine_heads', 4),
                    d_ff=config.d_model * 4,
                    dropout=config.dropout,
                    max_full_attn_vars=self.max_full_attn_vars,
                    interaction=self.refine_interaction,
                    num_vars=config.enc_in,
                    random_neighbors=self.refine_random_neighbors,
                    random_seed=self.refine_random_seed + layer_idx,
                )
                for layer_idx in range(self.refine_layers)
            ])
            self.refine_layer_weights = nn.Parameter(
                torch.ones(self.refine_layers) / self.refine_layers,
                requires_grad=self.refine_layer_fusion == 'learned',
            )
        else:
            self.seasonal_refinement = None
            self.refine_layer_weights = None

        self.seasonal_projector = nn.Sequential(
            nn.Linear(config.d_model, config.d_model * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model * 2, config.pred_len),
        )
        self.seasonal_projector_skip = nn.Linear(config.d_model, config.pred_len)

        if self.use_trend:
            self.trend_head = TrendHead(
                config.seq_len,
                config.pred_len,
                n_layers=getattr(config, 'trend_layers', 2),
                pool_kernel=getattr(config, 'trend_pool_kernel', 3),
            )
        else:
            self.trend_head = None

        self.fusion_mode = getattr(config, 'fusion_mode', 'sum')
        if not self.use_trend and self.fusion_mode in ('mlp', 'sum', 'trend'):
            self.fusion_mode = 'seasonal'
        if self.fusion_mode == 'mlp':
            self.fusion = StreamFusion(
                hidden=getattr(config, 'fusion_hidden', 16),
            )
        else:
            self.fusion = None

        decomposition = "off"
        if self.use_decomp:
            alpha_mode = "learnable" if self.learnable_ema else "fixed"
            decomposition = f"{alpha_mode} EMA alpha={self.ema_alpha}"
        refinement = "off"
        if self.use_refinement:
            refinement = f"{self.refine_layers} layers, {self.refine_interaction}, {self.refine_layer_fusion}"
        temporal = ",".join(map(str, self.temporal_kernels)) if self.use_temporal_extractor else "off"
        calendar = f"dropout={self.mark_drop_prob}" if self.use_mark else "off"
        print(
            f"FCR-Mamba (decomposition={decomposition}, temporal kernels={temporal}, "
            f"refinement={refinement}, fusion={self.fusion_mode}, calendar={calendar})"
        )

    def _seasonal_forecast(self, seasonal, x_mark_enc, num_vars):
        """Variable-direction Mamba on seasonal residuals."""
        seasonal = self.temporal_extractor(seasonal)

        emb = self.seasonal_embed_norm(
            self.seasonal_embedding(seasonal, x_mark_enc)
        )
        enc = emb.unsqueeze(1)

        enc = self.seasonal_mamba(enc)
        enc = self.seasonal_mamba_norm(enc)

        if self.use_refinement:
            refine_outputs = []
            enc_for_refine = enc
            for refine_layer in self.seasonal_refinement:
                enc_for_refine = refine_layer(enc_for_refine)
                refine_outputs.append(enc_for_refine)

            stacked = torch.stack(refine_outputs, dim=0)
            weights = self._refine_fusion_weights(stacked.device, stacked.dtype)
            enc = (weights.view(self.refine_layers, 1, 1, 1, 1) * stacked).sum(dim=0)

        enc = enc.squeeze(1)

        pred = self.seasonal_projector(enc) + self.seasonal_projector_skip(enc)
        pred = pred.transpose(1, 2)[:, :, :num_vars]
        return pred

    def _refine_fusion_weights(self, device, dtype):
        if self.refine_layer_fusion == 'learned':
            return torch.softmax(self.refine_layer_weights, dim=0)
        if self.refine_layer_fusion == 'uniform':
            return torch.full(
                (self.refine_layers,),
                1.0 / self.refine_layers,
                device=device,
                dtype=dtype,
            )
        if self.refine_layer_fusion == 'last':
            weights = torch.zeros(self.refine_layers, device=device, dtype=dtype)
            weights[-1] = 1.0
            return weights
        if self.refine_layer_fusion == 'first_last':
            weights = torch.zeros(self.refine_layers, device=device, dtype=dtype)
            weights[0] = 0.5
            weights[-1] += 0.5
            return weights
        raise RuntimeError(f"Unknown refine_layer_fusion: {self.refine_layer_fusion}")

    def _fuse_streams(self, y_seasonal, y_trend):
        if self.fusion_mode == 'mlp':
            return self.fusion(y_seasonal, y_trend)
        if self.fusion_mode == 'sum':
            return y_seasonal + y_trend
        if self.fusion_mode == 'seasonal':
            return y_seasonal
        if self.fusion_mode == 'trend':
            return y_trend
        raise ValueError(f"Unknown fusion_mode: {self.fusion_mode}")

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        num_vars = x_enc.shape[-1]

        if self.use_norm:
            x_enc = self.revin_layer(x_enc, "norm")

        if not self.use_mark:
            x_mark_enc = None
        elif x_mark_enc is not None:
            x_mark_enc = self.mark_dropout(x_mark_enc)

        if self.use_decomp:
            seasonal, trend = self.decomp(x_enc)
        else:
            seasonal = x_enc
            trend = None

        y_seasonal = self._seasonal_forecast(seasonal, x_mark_enc, num_vars)
        if self.use_trend:
            y_trend = self.trend_head(trend)[:, :, :num_vars]
        else:
            y_trend = torch.zeros_like(y_seasonal)

        enc_out = self._fuse_streams(y_seasonal, y_trend)

        if self.use_norm:
            enc_out = self.revin_layer(enc_out, "denorm")

        return enc_out

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        """Forecast from encoder history with optional calendar covariates."""
        return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
