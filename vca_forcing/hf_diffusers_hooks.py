"""HuggingFace Transformers & Diffusers Production Hooks for 8xA100 Cluster Deployment."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .kv_folding import RoPECanonicalizer, TurnModalityTokens, VisualASTClusterBuilder, log_mass_kv_fold
from .pedt import ProgramEquivariantTransport, PushforwardCorrespondence

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


class Qwen2_5_VLFoldedCacheAdapter:
    """Drop-in KV Folding wrapper for `Qwen2_5_VLForConditionalGeneration` on GPUs 0..3."""

    def __init__(
        self,
        head_dim: int = 128,
        mrope_section: Tuple[int, int, int] = (16, 24, 24),
        delta: float = 0.025,
        target_budget: Optional[int] = None,
    ) -> None:
        self.canonicalizer = RoPECanonicalizer(
            head_dim=head_dim, base=1000000.0, mrope_section=mrope_section
        )
        self.cluster_builder = VisualASTClusterBuilder(
            delta=delta, target_budget=target_budget, fold_superseded_ast=True
        )

    def fold_past_key_values(
        self,
        past_key_values: List[Tuple["torch.Tensor", "torch.Tensor"]],
        mrope_positions_3d: "torch.Tensor",
        turns_metadata: List[TurnModalityTokens],
    ) -> Tuple[List[Tuple["torch.Tensor", "torch.Tensor"]], "torch.Tensor"]:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to fold live HuggingFace past_key_values.")

        cids_np, anchor_idx_np, num_clusters = self.cluster_builder.build_clusters(turns_metadata)
        device = past_key_values[0][0].device
        dtype = past_key_values[0][0].dtype

        cids = torch.from_numpy(cids_np).to(device=device, dtype=torch.long)
        anchor_idx = torch.from_numpy(anchor_idx_np).to(device=device, dtype=torch.long)
        if cids.shape[0] == 1 and past_key_values[0][0].shape[0] > 1:
            B = past_key_values[0][0].shape[0]
            cids = cids.expand(B, -1)
            anchor_idx = anchor_idx.expand(B, -1)

        anchor_pos_3d = torch.gather(
            mrope_positions_3d,
            dim=1,
            index=anchor_idx.unsqueeze(-1).expand(-1, -1, 3),
        )

        folded_layers: List[Tuple["torch.Tensor", "torch.Tensor"]] = []
        log_mass_bias_out: Optional["torch.Tensor"] = None

        for k_rot, v in past_key_values:
            k_can = self.canonicalizer.derotate(k_rot, mrope_positions_3d)
            k_bar, v_bar, log_mass_bias = log_mass_kv_fold(k_can, v, cids, num_clusters)
            k_bar_anchored = self.canonicalizer.rotate_anchor(k_bar, anchor_pos_3d)
            folded_layers.append((k_bar_anchored, v_bar))
            log_mass_bias_out = log_mass_bias.to(dtype=dtype)

        assert log_mass_bias_out is not None
        return folded_layers, log_mass_bias_out


class FluxWanPEDTAttentionProcessor:
    """Diffusers-compatible Self-Attention KV & Latent Pushforward Processor for GPUs 4..7."""

    def __init__(
        self,
        latent_grid_hw: Tuple[int, int],
        pedt_controller: ProgramEquivariantTransport,
    ) -> None:
        self.latent_grid_hw = latent_grid_hw
        self.pedt = pedt_controller
        self.mode: str = "record_anchor"
        self.current_step: int = 0
        self.active_correspondence: Optional[PushforwardCorrespondence] = None
        self.kv_bank: Dict[Tuple[str, int], Tuple["torch.Tensor", "torch.Tensor"]] = {}

    def warp_spatial_kv_torch(
        self,
        k_anchor: "torch.Tensor",
        v_anchor: "torch.Tensor",
        k_live: "torch.Tensor",
        v_live: "torch.Tensor",
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for GPU F.grid_sample KV transport.")
        if self.active_correspondence is None:
            return k_live, v_live

        B, H_a, _, D = k_anchor.shape
        H, W = self.latent_grid_hw
        device, dtype = k_anchor.device, k_anchor.dtype

        grid = (
            torch.from_numpy(self.active_correspondence.grid_norm_xy)
            .to(device=device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(B * H_a, -1, -1, -1)
        )
        vis = (
            torch.from_numpy(self.active_correspondence.vis_mask)
            .to(device=device, dtype=dtype)
            .reshape(1, 1, H * W, 1)
        )

        def _warp(tensor_4d: "torch.Tensor") -> "torch.Tensor":
            feat_2d = tensor_4d.reshape(B * H_a, H, W, D).permute(0, 3, 1, 2).float()
            warped = F.grid_sample(
                feat_2d, grid, mode="bilinear", padding_mode="border", align_corners=True
            )
            return warped.permute(0, 2, 3, 1).reshape(B, H_a, H * W, D).to(dtype)

        k_warped = _warp(k_anchor)
        v_warped = _warp(v_anchor)

        k_merged = vis * k_warped + (1.0 - vis) * k_live
        v_merged = vis * v_warped + (1.0 - vis) * v_live
        return torch.cat([k_merged, k_anchor], dim=2), torch.cat([v_merged, v_anchor], dim=2)
