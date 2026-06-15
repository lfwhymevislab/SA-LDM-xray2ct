import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ldm.modules.view_fusion.fusion_base_modules import MLP as ProjectMLP


class DeepSetFeat(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        pool: str = "max",
        fusion: str = "concatenation",
        use_num: bool = False,
        **kwargs,
    ):
        super().__init__()
        if pool != "max":
            raise ValueError("The release aggregation path keeps only pool='max' for view scoring.")
        if fusion != "concatenation":
            raise ValueError("The release aggregation path keeps only fusion='concatenation' for view scoring.")
        if use_num:
            raise ValueError("The release aggregation path does not use set cardinality features.")

        self.mlp_elt_1 = ProjectMLP([d_in, d_out, d_out], bias=False)
        self.mlp_set = ProjectMLP([d_out, d_out, d_out], bias=False)
        self.mlp_elt_2 = ProjectMLP([d_out * 2, d_out, d_out], bias=False)

    def _pool_single(self, x: torch.Tensor, pool_type: str) -> torch.Tensor:
        if pool_type == "max":
            return torch.max(x, dim=1)[0]
        raise ValueError(f"Unknown pool type '{pool_type}'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, v, n, c = x.shape
        x1 = self.mlp_elt_1(x.view(b * v, n, c)).view(b, v, n, -1)
        x_pool = self._pool_single(x1, "max")
        x_pool = x_pool.unsqueeze(1).expand(-1, v, -1, -1).contiguous()
        x_pool = self.mlp_set(x_pool.view(b * v, n, -1)).view(b, v, n, -1)
        out = torch.cat((x1, x_pool), dim=-1)
        return self.mlp_elt_2(out.view(b * v, n, -1)).view(b, v, n, -1)


class DeepSetFeatV2(nn.Module):
    _POOLING_MODES = ["max", "mean", "std"]

    def __init__(
        self,
        d_in: int,
        d_out: int,
        pool: str = "max",
        fusion: str = "concatenation",
        **kwargs,
    ):
        super().__init__()
        self.pool = pool.split("_")
        if not all(p in self._POOLING_MODES for p in self.pool):
            raise ValueError(f"Unsupported pool='{pool}'")

        self.mlp_elt_1 = ProjectMLP([d_in, d_out, d_out], bias=False)
        self.norm1 = nn.LayerNorm(d_out)

        in_set_mlp = d_out * len(self.pool)
        self.mlp_set = ProjectMLP([in_set_mlp, d_out, d_out], bias=False)
        self.norm2 = nn.LayerNorm(d_out)

        if fusion == "concatenation":
            self.f_fusion = lambda a, b: torch.cat((a, b), dim=-1)
        elif fusion == "both":
            self.f_fusion = lambda a, b: torch.cat((a, a + b), dim=-1)
        else:
            raise ValueError(f"Unknown fusion='{fusion}'")

        in_last_mlp = d_out if fusion == "residual" else d_out * 2
        self.mlp_elt_2 = ProjectMLP([in_last_mlp, d_out, d_out], bias=False)

    def _pool_single(self, x: torch.Tensor, pool_type: str) -> torch.Tensor:
        if pool_type == "max":
            return torch.max(x, dim=1)[0]
        if pool_type == "mean":
            return torch.mean(x, dim=1)
        if pool_type == "std":
            return torch.std(x, dim=1, unbiased=False)
        raise ValueError(f"Unknown pool type '{pool_type}'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, v, n, c = x.shape
        x1 = self.mlp_elt_1(x.view(b * v, n, c)).view(b, v, n, -1)
        x1 = self.norm1(x1)

        x_pool = torch.cat([self._pool_single(x1, p) for p in self.pool], dim=-1)
        x_pool = x_pool.unsqueeze(1).expand(-1, v, -1, -1).contiguous()
        x_pool = self.mlp_set(x_pool.view(b * v, n, -1)).view(b, v, n, -1)
        x_pool = self.norm2(x_pool)

        out = self.f_fusion(x1, x_pool)
        return self.mlp_elt_2(out.view(b * v, n, -1)).view(b, v, n, -1)


class Gating(nn.Module):
    def __init__(self, num_groups: int, weight: bool = True, bias: bool = True):
        super().__init__()
        self.num_groups = num_groups
        self.weight = nn.Parameter(torch.ones(1, num_groups)) if weight else None
        self.bias = nn.Parameter(torch.zeros(1, num_groups)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            x = x * self.weight
        if self.bias is not None:
            x = x + self.bias
        return F.relu(torch.tanh(x))


class SimpleTwoLayerDeepSet(nn.Module):
    def __init__(self, channels: int, version: str = "v3"):
        super().__init__()
        if version != "v3":
            raise ValueError(f"Unsupported deep set version '{version}'")

        self.consensus_layer = DeepSetFeatV2(channels, channels, pool="mean", fusion="concatenation")
        self.difference_layer = DeepSetFeatV2(channels, channels, pool="std", fusion="concatenation")
        self.interaction_layer = DeepSetFeatV2(channels, channels, pool="max", fusion="both")
        self.three_way_fusion = nn.Sequential(
            nn.Linear(channels * 3, channels * 2),
            nn.LayerNorm(channels * 2),
            nn.SiLU(),
            nn.Linear(channels * 2, channels),
            nn.LayerNorm(channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.residual_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        consensus = self.consensus_layer(x)
        difference = self.difference_layer(x)
        interaction = self.interaction_layer(x)
        combined = torch.cat([consensus, difference, interaction], dim=-1)
        b, v, n, _ = combined.shape
        fused = self.three_way_fusion(combined.view(b * v * n, -1)).view(b, v, n, -1)
        return x + self.residual_weight * fused


class ViewPointsAggregation(nn.Module):
    def __init__(
        self,
        in_view_channels: int,
        in_points_channels: int,
        view_embedd_channels: int,
        points_embedd_channels: int,
        nc_inner: int,
        num_groups: int,
        use_points_mlp: bool = True,
        gating: bool = True,
        g_type: str = "max",
        deep_set_feat: Optional[Dict] = None,
        use_prior_head: bool = True,
        fixed_temperature: Optional[float] = None,
        use_points_deepset_local: bool = False,
        points_deepset_pool: str = "max_mean",
        points_deepset_fusion: str = "both",
        use_simple_two_layer: bool = False,
        deep_set_version: str = "v3",
    ):
        super().__init__()

        self.num_groups = num_groups
        self.use_points_mlp = use_points_mlp
        self.use_gate = gating
        self.g_type = g_type
        self.fixed_temperature = fixed_temperature
        self.use_points_deepset_local = use_points_deepset_local
        self.use_simple_two_layer = use_simple_two_layer

        self.view_embedder = nn.Sequential(
            nn.Linear(in_view_channels, view_embedd_channels),
            nn.SiLU(),
            nn.Linear(view_embedd_channels, view_embedd_channels),
        )

        ds_kwargs = dict(pool="max", fusion="concatenation", use_num=False)
        if deep_set_feat is not None:
            ds_kwargs.update(deep_set_feat)
        self.view_encoder = DeepSetFeat(view_embedd_channels, nc_inner, **ds_kwargs)
        self.E_score = nn.Linear(nc_inner, num_groups, bias=True)
        self.prior_head = nn.Linear(view_embedd_channels, num_groups, bias=False) if use_prior_head else None

        if use_points_mlp:
            self.points_encoder = ProjectMLP(
                [in_points_channels, points_embedd_channels, points_embedd_channels], bias=False
            )
            self.out_points_channels = points_embedd_channels
        else:
            self.points_encoder = nn.Identity()
            self.out_points_channels = in_points_channels

        if use_simple_two_layer:
            self.points_local_ds = SimpleTwoLayerDeepSet(self.out_points_channels, version=deep_set_version)
        elif use_points_deepset_local:
            raise ValueError("The release aggregation path keeps only use_simple_two_layer=True.")

        if self.out_points_channels % num_groups != 0:
            raise ValueError(
                f"points channels ({self.out_points_channels}) must be divisible by num_groups ({num_groups})"
            )

        self.G = Gating(num_groups) if gating else None

    def _embed_view(self, view_feature: torch.Tensor) -> torch.Tensor:
        b, v, n, c = view_feature.shape
        return self.view_embedder(view_feature.view(b * v, n, c)).view(b, v, n, -1)

    def _score_views(self, view_feats_deeps: torch.Tensor, view_feats_embed: Optional[torch.Tensor]) -> torch.Tensor:
        b, v, n, h = view_feats_deeps.shape
        logits = self.E_score(view_feats_deeps.view(b * v, n, h)).view(b, v, n, self.num_groups)
        if self.prior_head is not None and view_feats_embed is not None:
            pri = self.prior_head(view_feats_embed.view(b * v, n, -1)).view(b, v, n, self.num_groups)
            logits = logits + pri
        return logits

    def _attention_over_views(self, logits: torch.Tensor) -> torch.Tensor:
        _, v, _, _ = logits.shape
        if self.fixed_temperature is not None and self.fixed_temperature > 0:
            scale = 1.0 / float(self.fixed_temperature)
        else:
            scale = 1.0 / math.sqrt(float(v))
        attn = torch.softmax((logits * scale).permute(0, 2, 1, 3), dim=2)
        return attn.permute(0, 2, 1, 3).contiguous()

    def _apply_attention(self, points_feature: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        b, v, n, c = points_feature.shape
        g = attention.shape[-1]
        if c % g != 0:
            raise ValueError("points channels must be divisible by num_groups")
        cg = c // g
        x = points_feature.view(b, v, n, g, cg)
        a = attention.view(b, v, n, g, 1)
        return (x * a).sum(dim=1).view(b, n, g * cg)

    def _apply_gate(self, pooled: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if not self.use_gate:
            return pooled
        b, _, n, g = logits.shape
        if self.g_type != "max":
            raise NotImplementedError("Only g_type='max' is implemented.")
        max_q = logits.max(dim=1).values
        gate = self.G(max_q.view(-1, g)).view(b, n, g)
        c = pooled.shape[-1]
        cg = c // g
        gate_full = gate.unsqueeze(-1).expand(b, n, g, cg).reshape(b, n, c)
        return pooled * gate_full

    def forward(self, view_feature: torch.Tensor, points_feature: torch.Tensor) -> torch.Tensor:
        points_feature = points_feature.contiguous()
        view_feature = view_feature.contiguous()

        v_embed = self._embed_view(view_feature)
        v_deeps = self.view_encoder(v_embed)
        logits = self._score_views(v_deeps, v_embed)
        attn = self._attention_over_views(logits)

        if self.use_points_mlp:
            b, v, n, c = points_feature.shape
            points_feature = self.points_encoder(points_feature.view(b * v, n, c)).view(b, v, n, -1)

        if self.use_simple_two_layer:
            points_feature = self.points_local_ds(points_feature)

        fused = self._apply_attention(points_feature, attn)
        return self._apply_gate(fused, logits)


ViewPoints_Aggregation = ViewPointsAggregation
