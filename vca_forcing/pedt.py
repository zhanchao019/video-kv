"""Direction 2: Program-Equivariant Diffusion Transport (PEDT, T_{C_0 -> C_t}).

Breaks the 2D screen-space guidance impossibility triangle (CGI plastic appearance leakage
vs. counterfactual edit identity/texture drift) by exploiting the white-box privilege of
executable 3D programs C in P:
1. Canonical Material Surface Coordinates `U_t(x) = (obj_id, u, v)` in Omega;
2. Analytic Bijective Correspondence & Visibility Mask `M_vis(x)`;
3. Exact Rendering-Equation Multiplicative Physical Irradiance Ratio `rho_t(x)`;
4. Variance-Preserving Gaussian Noise Pushforward + Silhouette-Clean KV Pullback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


@dataclass
class CanonicalSurfaceBuffer:
    rgb_proxy: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    object_id: np.ndarray
    canonical_uvw: np.ndarray
    irradiance: np.ndarray

    def downsample(self, target_h: int, target_w: int) -> "CanonicalSurfaceBuffer":
        H, W = self.depth.shape
        ys = np.linspace(0, H - 1, target_h).round().astype(np.int64)
        xs = np.linspace(0, W - 1, target_w).round().astype(np.int64)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")

        sigma_y = max(0.0, 0.5 * (H / target_h - 1.0))
        sigma_x = max(0.0, 0.5 * (W / target_w - 1.0))
        irr_smooth = gaussian_filter(self.irradiance, sigma=(sigma_y, sigma_x, 0.0))
        rgb_smooth = gaussian_filter(self.rgb_proxy, sigma=(sigma_y, sigma_x, 0.0))

        return CanonicalSurfaceBuffer(
            rgb_proxy=rgb_smooth[yy, xx],
            depth=self.depth[yy, xx],
            normal=self.normal[yy, xx],
            object_id=self.object_id[yy, xx],
            canonical_uvw=self.canonical_uvw[yy, xx],
            irradiance=irr_smooth[yy, xx],
        )


@dataclass
class PushforwardCorrespondence:
    src_yx: np.ndarray
    grid_norm_xy: np.ndarray
    vis_mask: np.ndarray
    irradiance_ratio: np.ndarray
    uvw_residual: np.ndarray
    anchor_object_id: np.ndarray
    target_object_id: np.ndarray


def analytic_pushforward_map(
    buf_anchor: CanonicalSurfaceBuffer,
    buf_target: CanonicalSurfaceBuffer,
    uvw_tolerance: float = 0.045,
    irradiance_eps: float = 1e-4,
    ratio_clip: Tuple[float, float] = (0.05, 20.0),
) -> PushforwardCorrespondence:
    H, W = buf_target.depth.shape
    if buf_anchor.depth.shape != (H, W):
        raise ValueError("buf_anchor and buf_target must share grid shape (H, W)")

    src_yx = np.zeros((H, W, 2), dtype=np.float64)
    yy_grid, xx_grid = np.meshgrid(
        np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij"
    )
    src_yx[..., 0] = yy_grid
    src_yx[..., 1] = xx_grid

    vis_mask = np.zeros((H, W), dtype=np.float64)
    uvw_residual = np.full((H, W), np.inf, dtype=np.float64)
    irradiance_ratio = np.ones((H, W, 3), dtype=np.float64)

    bg_both = (buf_target.object_id == 0) & (buf_anchor.object_id == 0)
    vis_mask[bg_both] = 1.0
    uvw_residual[bg_both] = 0.0
    irradiance_ratio[bg_both] = np.clip(
        (buf_target.irradiance[bg_both] + irradiance_eps)
        / (buf_anchor.irradiance[bg_both] + irradiance_eps),
        ratio_clip[0],
        ratio_clip[1],
    )

    unique_objs = np.unique(buf_target.object_id)
    for obj_id in unique_objs:
        if obj_id <= 0:
            continue
        anc_mask = buf_anchor.object_id == obj_id
        tgt_mask = buf_target.object_id == obj_id
        if not np.any(anc_mask) or not np.any(tgt_mask):
            continue

        anc_coords_yx = np.argwhere(anc_mask).astype(np.float64)
        anc_uvw = buf_anchor.canonical_uvw[anc_mask]
        anc_irr = buf_anchor.irradiance[anc_mask]

        tgt_indices = np.argwhere(tgt_mask)
        tgt_uvw = buf_target.canonical_uvw[tgt_mask]
        tgt_irr = buf_target.irradiance[tgt_mask]

        k_neighbors = min(4, len(anc_uvw))
        tree = cKDTree(anc_uvw)
        dists, nn_idx = tree.query(tgt_uvw, k=k_neighbors)
        if k_neighbors == 1:
            dists = dists[:, None]
            nn_idx = nn_idx[:, None]

        min_dist = dists[:, 0]
        matched = min_dist <= uvw_tolerance
        if not np.any(matched):
            continue

        d_m = np.maximum(dists[matched], 1e-8)
        inv_w = 1.0 / (d_m ** 2)
        valid_nb = dists[matched] <= (1.8 * uvw_tolerance)
        inv_w = np.where(valid_nb, inv_w, 0.0)
        w_sum = np.maximum(np.sum(inv_w, axis=1, keepdims=True), 1e-12)
        weights = inv_w / w_sum

        nb_yx = anc_coords_yx[nn_idx[matched]]
        interp_yx = np.sum(weights[:, :, None] * nb_yx, axis=1)

        nb_irr = anc_irr[nn_idx[matched]]
        interp_anc_irr = np.sum(weights[:, :, None] * nb_irr, axis=1)

        matched_tgt_yx = tgt_indices[matched]
        ty, tx = matched_tgt_yx[:, 0], matched_tgt_yx[:, 1]
        src_yx[ty, tx] = interp_yx
        vis_mask[ty, tx] = 1.0
        uvw_residual[ty, tx] = min_dist[matched]
        irradiance_ratio[ty, tx] = np.clip(
            (tgt_irr[matched] + irradiance_eps) / (interp_anc_irr + irradiance_eps),
            ratio_clip[0],
            ratio_clip[1],
        )

    denom_w = max(W - 1, 1)
    denom_h = max(H - 1, 1)
    grid_norm_xy = np.stack(
        [
            2.0 * (src_yx[..., 1] / denom_w) - 1.0,
            2.0 * (src_yx[..., 0] / denom_h) - 1.0,
        ],
        axis=-1,
    )

    return PushforwardCorrespondence(
        src_yx=src_yx,
        grid_norm_xy=grid_norm_xy,
        vis_mask=vis_mask,
        irradiance_ratio=irradiance_ratio,
        uvw_residual=uvw_residual,
        anchor_object_id=buf_anchor.object_id,
        target_object_id=buf_target.object_id,
    )


def _bilinear_sample_2d_np(
    field: np.ndarray,
    src_yx: np.ndarray,
    anchor_obj_id: Optional[np.ndarray] = None,
    target_obj_id: Optional[np.ndarray] = None,
) -> np.ndarray:
    H, W, _ = field.shape
    y = np.clip(src_yx[..., 0], 0.0, H - 1.0)
    x = np.clip(src_yx[..., 1], 0.0, W - 1.0)

    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)

    wy = y - y0
    wx = x - x0

    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx

    if anchor_obj_id is not None and target_obj_id is not None:
        m00 = (anchor_obj_id[y0, x0] == target_obj_id).astype(np.float64)
        m01 = (anchor_obj_id[y0, x1] == target_obj_id).astype(np.float64)
        m10 = (anchor_obj_id[y1, x0] == target_obj_id).astype(np.float64)
        m11 = (anchor_obj_id[y1, x1] == target_obj_id).astype(np.float64)
        mw00, mw01, mw10, mw11 = w00 * m00, w01 * m01, w10 * m10, w11 * m11
        mw_sum = mw00 + mw01 + mw10 + mw11
        has_valid = mw_sum > 1e-8
        safe_sum = np.where(has_valid, mw_sum, 1.0)
        w00 = np.where(has_valid, mw00 / safe_sum, w00)
        w01 = np.where(has_valid, mw01 / safe_sum, w01)
        w10 = np.where(has_valid, mw10 / safe_sum, w10)
        w11 = np.where(has_valid, mw11 / safe_sum, w11)

    return (
        w00[..., None] * field[y0, x0]
        + w01[..., None] * field[y0, x1]
        + w10[..., None] * field[y1, x0]
        + w11[..., None] * field[y1, x1]
    )


def _variance_preserving_noise_warp_np(
    noise_anchor: np.ndarray,
    src_yx: np.ndarray,
    vis_mask: np.ndarray,
    fresh_noise: np.ndarray,
) -> np.ndarray:
    H, W, _ = noise_anchor.shape
    y = np.clip(src_yx[..., 0], 0.0, H - 1.0)
    x = np.clip(src_yx[..., 1], 0.0, W - 1.0)

    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)

    wy = y - y0
    wx = x - x0

    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx

    same_y = y0 == y1
    same_x = x0 == x1
    eff_norm_sq = np.where(
        same_y & same_x,
        1.0,
        np.where(
            same_y,
            (1.0 - wx) ** 2 + wx ** 2,
            np.where(
                same_x,
                (1.0 - wy) ** 2 + wy ** 2,
                w00 ** 2 + w01 ** 2 + w10 ** 2 + w11 ** 2,
            ),
        ),
    )
    norm_factor = np.sqrt(np.maximum(eff_norm_sq, 1e-12))[..., None]

    warped = (
        w00[..., None] * noise_anchor[y0, x0]
        + w01[..., None] * noise_anchor[y0, x1]
        + w10[..., None] * noise_anchor[y1, x0]
        + w11[..., None] * noise_anchor[y1, x1]
    ) / norm_factor

    m = vis_mask[..., None]
    return m * warped + (1.0 - m) * fresh_noise


@dataclass
class TransportedDiffusionState:
    z_init_transported: np.ndarray
    z_step_transported: np.ndarray
    k_context: np.ndarray
    v_context: np.ndarray
    vis_mask: np.ndarray
    disocclusion_fraction: float


def transport_latent_and_kv(
    corr: PushforwardCorrespondence,
    z_noise_anchor: np.ndarray,
    z_step_anchor: np.ndarray,
    k_step_anchor: np.ndarray,
    v_step_anchor: np.ndarray,
    k_step_current: Optional[np.ndarray] = None,
    v_step_current: Optional[np.ndarray] = None,
    lowpass_sigma: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> TransportedDiffusionState:
    H, W, C_lat = z_step_anchor.shape
    gen = rng if rng is not None else np.random.default_rng(42)
    fresh_noise = gen.standard_normal(size=z_noise_anchor.shape).astype(z_noise_anchor.dtype)

    z_init_t = _variance_preserving_noise_warp_np(
        z_noise_anchor.astype(np.float64),
        corr.src_yx,
        corr.vis_mask,
        fresh_noise.astype(np.float64),
    )

    z_warped = _bilinear_sample_2d_np(
        z_step_anchor.astype(np.float64),
        corr.src_yx,
        anchor_obj_id=corr.anchor_object_id,
        target_obj_id=corr.target_object_id,
    )

    rho_rgb = corr.irradiance_ratio
    if lowpass_sigma > 0.0:
        rho_rgb = gaussian_filter(rho_rgb, sigma=(lowpass_sigma, lowpass_sigma, 0.0))

    if C_lat == 3:
        rho = rho_rgb
    else:
        rho_lum = np.mean(rho_rgb, axis=-1, keepdims=True)
        rho = np.broadcast_to(rho_lum, (H, W, C_lat)).copy()
        if C_lat >= 3:
            rho[..., :3] = rho_rgb

    z_step_t = z_warped * rho

    H_attn, N_tok, D_head = k_step_anchor.shape
    if N_tok != H * W:
        raise ValueError(f"KV token count {N_tok} must match H*W = {H*W}")

    k_grid = k_step_anchor.reshape(H_attn, H, W, D_head).transpose(1, 2, 0, 3).reshape(H, W, -1)
    v_grid = v_step_anchor.reshape(H_attn, H, W, D_head).transpose(1, 2, 0, 3).reshape(H, W, -1)

    k_warped = _bilinear_sample_2d_np(
        k_grid.astype(np.float64),
        corr.src_yx,
        anchor_obj_id=corr.anchor_object_id,
        target_obj_id=corr.target_object_id,
    )
    v_warped = _bilinear_sample_2d_np(
        v_grid.astype(np.float64),
        corr.src_yx,
        anchor_obj_id=corr.anchor_object_id,
        target_obj_id=corr.target_object_id,
    )

    k_warped_flat = k_warped.reshape(H * W, H_attn, D_head).transpose(1, 0, 2)
    v_warped_flat = v_warped.reshape(H * W, H_attn, D_head).transpose(1, 0, 2)

    vis_flat = corr.vis_mask.reshape(-1) > 0.5
    if k_step_current is not None and v_step_current is not None:
        k_merged = np.where(vis_flat[None, :, None], k_warped_flat, k_step_current)
        v_merged = np.where(vis_flat[None, :, None], v_warped_flat, v_step_current)
        k_ctx = np.concatenate([k_merged, k_step_anchor], axis=1)
        v_ctx = np.concatenate([v_merged, v_step_anchor], axis=1)
    else:
        k_ctx = k_warped_flat
        v_ctx = v_warped_flat

    disocc_frac = float(1.0 - np.mean(corr.vis_mask))
    return TransportedDiffusionState(
        z_init_transported=z_init_t.astype(z_noise_anchor.dtype),
        z_step_transported=z_step_t.astype(z_step_anchor.dtype),
        k_context=k_ctx.astype(k_step_anchor.dtype),
        v_context=v_ctx.astype(v_step_anchor.dtype),
        vis_mask=corr.vis_mask,
        disocclusion_fraction=disocc_frac,
    )


class ProgramEquivariantTransport:
    def __init__(
        self,
        uvw_tolerance: float = 0.045,
        lowpass_sigma: float = 0.0,
        transport_step_cutoff: float = 0.85,
    ) -> None:
        self.uvw_tolerance = uvw_tolerance
        self.lowpass_sigma = lowpass_sigma
        self.transport_step_cutoff = transport_step_cutoff
        self._anchor_buffer: Optional[CanonicalSurfaceBuffer] = None
        self._anchor_noise: Optional[np.ndarray] = None
        self._anchor_latents: Dict[int, np.ndarray] = {}
        self._anchor_kv: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def register_anchor_trajectory(
        self,
        anchor_buffer: CanonicalSurfaceBuffer,
        z_init: np.ndarray,
        step_latents: Dict[int, np.ndarray],
        step_kv: Dict[int, Tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self._anchor_buffer = anchor_buffer
        self._anchor_noise = z_init.copy()
        self._anchor_latents = {s: z.copy() for s, z in step_latents.items()}
        self._anchor_kv = {s: (k.copy(), v.copy()) for s, (k, v) in step_kv.items()}

    def compute_correspondence(
        self, target_buffer: CanonicalSurfaceBuffer
    ) -> PushforwardCorrespondence:
        if self._anchor_buffer is None:
            raise RuntimeError("Call register_anchor_trajectory(C_0) before transporting to C_t")
        H, W = self._anchor_buffer.depth.shape
        if target_buffer.depth.shape != (H, W):
            target_buffer = target_buffer.downsample(H, W)
        return analytic_pushforward_map(
            self._anchor_buffer,
            target_buffer,
            uvw_tolerance=self.uvw_tolerance,
        )

    def step_transport(
        self,
        step_idx: int,
        total_steps: int,
        corr: PushforwardCorrespondence,
        z_current: np.ndarray,
        k_current: np.ndarray,
        v_current: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._anchor_noise is None or step_idx not in self._anchor_latents:
            raise RuntimeError(f"Anchor step {step_idx} not cached")

        state = transport_latent_and_kv(
            corr=corr,
            z_noise_anchor=self._anchor_noise,
            z_step_anchor=self._anchor_latents[step_idx],
            k_step_anchor=self._anchor_kv[step_idx][0],
            v_step_anchor=self._anchor_kv[step_idx][1],
            k_step_current=k_current,
            v_step_current=v_current,
            lowpass_sigma=self.lowpass_sigma,
            rng=rng,
        )

        progress = float(step_idx + 1) / float(max(total_steps, 1))
        m = corr.vis_mask[..., None]
        if progress <= self.transport_step_cutoff:
            z_next = m * state.z_step_transported + (1.0 - m) * z_current
        else:
            alpha = max(
                0.0,
                1.0
                - (progress - self.transport_step_cutoff)
                / max(1.0 - self.transport_step_cutoff, 1e-6),
            )
            z_next = m * (alpha * state.z_step_transported + (1.0 - alpha) * z_current) + (
                1.0 - m
            ) * z_current

        return z_next, state.k_context, state.v_context
