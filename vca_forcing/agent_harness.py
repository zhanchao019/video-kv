"""Unified White-Box VCA-Forcing v2.0 Agent Loop (smolagents-Compatible Controller).

Stores REAL RoPE/M-RoPE rotated keys directly and folds them via Rotated-Phasor +
Second-Order Diagonal Cumulant KV Folding (`phasor_cumulant_kv_fold`), completely
eliminating the v1.0 single-anchor re-rotation error while maintaining 100% dense
GQA tensors and exact Theorem 1 non-asymptotic upper bound auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .kv_folding import (
    PhasorFoldedKV,
    RoPECanonicalizer,
    SecondOrderBoundDiagnostics,
    TurnModalityTokens,
    VisualASTClusterBuilder,
    compute_jensen_lagrange_bound,
    phasor_cumulant_kv_fold,
)
from .pedt import CanonicalSurfaceBuffer, ProgramEquivariantTransport
from .sandbox_3d import AnalyticProgramRenderer, SceneProgramConfig


@dataclass
class AgentTurnRecord:
    turn_id: int
    program_code: str
    program_config: SceneProgramConfig
    surface_buffer: CanonicalSurfaceBuffer
    synthesized_frame: np.ndarray
    raw_kv_tokens: int
    folded_kv_clusters: int
    kv_diagnostics: Optional[SecondOrderBoundDiagnostics] = None
    disocclusion_fraction: float = 0.0


class FoldedKVCacheManager:
    """White-box KV Cache manager folding REAL RoPE-rotated keys into Phasor + 2nd-Cumulant states."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        delta: float = 0.025,
        target_budget: Optional[int] = None,
        max_turn_span: Optional[int] = 4,
        mrope_section: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.canonicalizer = RoPECanonicalizer(
            head_dim=head_dim, mrope_section=mrope_section
        )
        self.cluster_builder = VisualASTClusterBuilder(
            delta=delta,
            target_budget=target_budget,
            fold_superseded_ast=True,
            max_turn_span=max_turn_span,
        )
        self.turns: List[TurnModalityTokens] = []
        self._k_rotated_layers: List[List[np.ndarray]] = [[] for _ in range(num_layers)]
        self._v_layers: List[List[np.ndarray]] = [[] for _ in range(num_layers)]
        self._positions_list: List[np.ndarray] = []

    def append_turn(
        self,
        turn_meta: TurnModalityTokens,
        layer_k_rotated: Sequence[np.ndarray],
        layer_v: Sequence[np.ndarray],
        token_positions: np.ndarray,
    ) -> None:
        """Stores ACTUAL RoPE/M-RoPE rotated keys directly (no destructive anchor re-rotation)."""
        self.turns.append(turn_meta)
        self._positions_list.append(token_positions)
        for l_idx in range(self.num_layers):
            self._k_rotated_layers[l_idx].append(np.asarray(layer_k_rotated[l_idx]))
            self._v_layers[l_idx].append(np.asarray(layer_v[l_idx]))

    def get_folded_layer_cache(
        self, layer_idx: int
    ) -> Tuple[PhasorFoldedKV, int, int]:
        """Returns `(PhasorFoldedKV, raw_N, folded_M)` for `layer_idx`."""
        k_rot_all = np.concatenate(self._k_rotated_layers[layer_idx], axis=2)
        v_all = np.concatenate(self._v_layers[layer_idx], axis=2)

        cluster_ids, _, num_clusters = self.cluster_builder.build_clusters(self.turns)
        folded = phasor_cumulant_kv_fold(k_rot_all, v_all, cluster_ids, num_clusters)
        return folded, k_rot_all.shape[2], num_clusters

    def audit_layer_bound(
        self, layer_idx: int, q_rotated_probe: np.ndarray
    ) -> SecondOrderBoundDiagnostics:
        """Audits exact uncompressed RoPE attention vs. Phasor & Cumulant folding + Theorem 1 bound,
        and also records the legacy v1.0 anchor-rerotated error for direct regression comparison.
        """
        k_rot_all = np.concatenate(self._k_rotated_layers[layer_idx], axis=2)
        v_all = np.concatenate(self._v_layers[layer_idx], axis=2)
        pos_all = np.concatenate(self._positions_list, axis=1)

        cluster_ids, anchor_idx, num_clusters = self.cluster_builder.build_clusters(self.turns)

        # Compute legacy v1.0 broken anchor-rerotated keys for direct ablation comparison
        k_can_all = self.canonicalizer.derotate(k_rot_all, pos_all)
        folded_can = phasor_cumulant_kv_fold(k_can_all, v_all, cluster_ids, num_clusters)
        if pos_all.ndim == 2:
            anchor_pos = np.take_along_axis(pos_all, anchor_idx, axis=1)
        else:
            anchor_pos = np.take_along_axis(pos_all, anchor_idx[:, :, None], axis=1)
        broken_k_bar_rot = self.canonicalizer.rotate(folded_can.k_phasor, anchor_pos)

        return compute_jensen_lagrange_bound(
            q_rotated=q_rotated_probe,
            k_rotated=k_rot_all,
            v=v_all,
            cluster_ids=cluster_ids,
            num_clusters=num_clusters,
            broken_anchor_k_bar_rot=broken_k_bar_rot,
        )


class VCAForcingAgentHarness:
    def __init__(
        self,
        render_size: Tuple[int, int] = (64, 64),
        patch_grid: Tuple[int, int] = (16, 16),
        kv_delta: float = 0.025,
        kv_budget: Optional[int] = None,
        max_turn_span: Optional[int] = 4,
        uvw_tolerance: float = 0.055,
    ) -> None:
        self.renderer = AnalyticProgramRenderer(height=render_size[0], width=render_size[1])
        self.patch_grid = patch_grid
        self.kv_manager = FoldedKVCacheManager(
            num_layers=2,
            num_kv_heads=4,
            head_dim=24,
            delta=kv_delta,
            target_budget=kv_budget,
            max_turn_span=max_turn_span,
            mrope_section=(4, 4, 4),
        )
        self.pedt = ProgramEquivariantTransport(uvw_tolerance=uvw_tolerance)
        self.history: List[AgentTurnRecord] = []

    def execute_visual_code(
        self,
        turn_id: int,
        program_code: str,
        program_config: SceneProgramConfig,
        implicit_texture_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        rng: Optional[np.random.Generator] = None,
    ) -> AgentTurnRecord:
        gen = rng if rng is not None else np.random.default_rng(100 + turn_id)
        buf = self.renderer.render(program_config)
        H, W = buf.depth.shape
        D_head, H_attn = 16, 4

        if turn_id == 0:
            z_init = gen.standard_normal((H, W, 3))
            hf_detail = implicit_texture_fn(buf.canonical_uvw, buf.object_id)
            synthesized = np.clip(hf_detail * buf.irradiance, 0.0, 1.0)
            k0 = gen.standard_normal((H_attn, H * W, D_head)) * 0.3
            v0 = synthesized.reshape(1, H * W, 3).repeat(H_attn, axis=0)
            v0_pad = np.zeros((H_attn, H * W, D_head), dtype=np.float64)
            v0_pad[..., :3] = v0
            self.pedt.register_anchor_trajectory(
                anchor_buffer=buf,
                z_init=z_init,
                step_latents={0: synthesized},
                step_kv={0: (k0, v0_pad)},
            )
            disocc = 0.0
        else:
            corr = self.pedt.compute_correspondence(buf)
            hf_disocc = implicit_texture_fn(buf.canonical_uvw, buf.object_id)
            z_live = np.clip(hf_disocc * buf.irradiance, 0.0, 1.0)
            k_live = gen.standard_normal((H_attn, H * W, D_head)) * 0.3
            v_live = np.zeros((H_attn, H * W, D_head), dtype=np.float64)
            v_live[..., :3] = z_live.reshape(1, H * W, 3).repeat(H_attn, axis=0)

            z_trans, _, _ = self.pedt.step_transport(
                step_idx=0,
                total_steps=1,
                corr=corr,
                z_current=z_live,
                k_current=k_live,
                v_current=v_live,
                rng=gen,
            )
            synthesized = np.clip(z_trans, 0.0, 1.0)
            disocc = float(1.0 - np.mean(corr.vis_mask))

        Ph, Pw = self.patch_grid
        patch_buf = buf.downsample(Ph, Pw)
        ys = np.linspace(0, H - 1, Ph).round().astype(np.int64)
        xs = np.linspace(0, W - 1, Pw).round().astype(np.int64)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        patch_rgb = synthesized[yy, xx]

        code_spans: List[Tuple[int, int]] = []
        cursor = 0
        for token_str in program_code.splitlines(keepends=True):
            code_spans.append((cursor, cursor + len(token_str)))
            cursor += len(token_str)

        turn_meta = TurnModalityTokens(
            turn_id=turn_id,
            patch_rgb=patch_rgb,
            code_source=program_code,
            code_token_spans=code_spans,
            num_prompt_tokens=4,
        )

        pos_list: List[Tuple[int, int, int]] = []
        feat_vecs: List[np.ndarray] = []
        D_vlm = self.kv_manager.head_dim

        for p_i in range(turn_meta.num_prompt_tokens):
            pos_list.append((turn_id, p_i, 0))
            v_f = np.zeros((D_vlm,), dtype=np.float64)
            v_f[p_i % D_vlm] = 0.5
            feat_vecs.append(v_f)

        for py in range(Ph):
            for px in range(Pw):
                pos_list.append((turn_id, py, px))
                rgb_vec = patch_rgb[py, px]
                emb = np.zeros((D_vlm,), dtype=np.float64)
                emb[0:3] = rgb_vec * 1.4
                emb[3] = py / float(Ph)
                emb[4] = px / float(Pw)
                emb[5:8] = patch_buf.normal[py, px] * 0.4
                feat_vecs.append(emb)

        for c_i, (cs, ce) in enumerate(code_spans):
            pos_list.append((turn_id, c_i, 0))
            line_txt = program_code[cs:ce]
            emb = np.zeros((D_vlm,), dtype=np.float64)
            for ch_idx, ch in enumerate(line_txt[:16]):
                emb[(8 + ch_idx) % D_vlm] += (ord(ch) % 31) / 31.0 * 0.25
            feat_vecs.append(emb)

        N_t = len(pos_list)
        positions = np.asarray(pos_list, dtype=np.int64)[None, :, :]
        base_feats = np.stack(feat_vecs, axis=0)

        H_kv = self.kv_manager.num_kv_heads
        layer_k_rot, layer_v = [], []
        for l_idx in range(self.kv_manager.num_layers):
            k_can = np.zeros((1, H_kv, N_t, D_vlm), dtype=np.float64)
            v_raw = np.zeros((1, H_kv, N_t, D_vlm), dtype=np.float64)
            for h_i in range(H_kv):
                scale_h = 0.8 + 0.1 * h_i + 0.05 * l_idx
                k_can[0, h_i] = np.roll(base_feats * scale_h, shift=h_i, axis=-1)
                v_raw[0, h_i] = np.roll(base_feats * (1.1 - 0.08 * h_i), shift=2 * h_i, axis=-1)
            k_rot = self.kv_manager.canonicalizer.rotate(k_can, positions)
            layer_k_rot.append(k_rot)
            layer_v.append(v_raw)

        self.kv_manager.append_turn(turn_meta, layer_k_rot, layer_v, positions)
        _, raw_n, folded_m = self.kv_manager.get_folded_layer_cache(0)
        q_probe = gen.standard_normal((1, H_kv * 2, 6, D_vlm)) * 0.6
        diag = self.kv_manager.audit_layer_bound(0, q_probe)

        rec = AgentTurnRecord(
            turn_id=turn_id,
            program_code=program_code,
            program_config=program_config,
            surface_buffer=buf,
            synthesized_frame=synthesized,
            raw_kv_tokens=raw_n,
            folded_kv_clusters=folded_m,
            kv_diagnostics=diag,
            disocclusion_fraction=disocc,
        )
        self.history.append(rec)
        return rec
