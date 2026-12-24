"""Direction 1: RoPE-Canonicalized Log-Mass Conserving KV Folding (F_{Delta C}).

Implements zero-threshold, hardware-aligned (GQA/SDPA/FlashAttention-compatible)
quotient KV folding across multi-turn visual feedback and code revision trajectories.

Mathematical Foundation (Proposition 1 - Exact First-Order Cancellation):
-------------------------------------------------------------------------
Given an equivalence cluster C_j of size m_j = |C_j| (formed by cross-turn visual patches
satisfying ||Delta I_t(p)||_2 <= delta or superseded AST code spans), let:
    k_bar_j = (1 / m_j) * sum_{i in C_j} k_i,
    v_bar_j = (1 / m_j) * sum_{i in C_j} v_i,
    mu_j    = log(m_j),
where k_i are canonicalized by removing relative turn-level RoPE / 3D M-RoPE phase shifts.

Using modified logit l_tilde_j(q) = <q, R_anchor(k_bar_j)> / sqrt(d) + log(m_j):
1. Zero-residual lossless invariance: when k_i = k_bar_j and v_i = v_bar_j for all i in C_j,
   sum_{i in C_j} exp(<q, k_i>/sqrt(d)) v_i == exp(<q, k_bar_j>/sqrt(d) + log m_j) v_bar_j.
2. Exact first-order cancellation: Taylor expansion of exp(<q, k_bar_j + eps_{K,i}>/sqrt(d))
   around eps_{K,i} = 0 and v_i = v_bar_j + eps_{V,i} around eps_{V,i} = 0 cancels all
   O(eps_K) and O(eps_V) terms identically because sum_{i in C_j} eps_{K,i} = 0 and
   sum_{i in C_j} eps_{V,i} = 0.
3. Closed-form second-order bound:
   ||Attn(q, K, V) - Attn_fold(q, K_bar, V_bar; mu)||_2
   <= C(q) * max_j ( (||q||_2 / sqrt(d)) * Cov_{C_j}(K, V)
                     + (||q||_2^2 / (2 * d)) * Var_{C_j}(K) * (||v_bar_j||_2 + Delta_{V,j}) ).

Supports both PyTorch (GPU/SDPA) and NumPy (CPU exact numerical verification).
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False

ArrayOrTensor = Union["torch.Tensor", np.ndarray]


def log_mass_kv_fold_torch(
    k_canonical: "torch.Tensor",  # (B, H_kv, N, D), de-rotated canonical keys
    v: "torch.Tensor",            # (B, H_kv, N, D), values
    cluster_ids: "torch.Tensor",  # (B, N) in [0, M-1], shared across all GQA heads
    num_clusters: int,            # M <= N, aligned compressed sequence length
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Zero-threshold, first-order error cancelling log-mass conserving KV folding (PyTorch)."""
    B, H, N, D = k_canonical.shape
    idx = cluster_ids[:, None, :, None].expand(B, H, N, D)

    # 1. Parallel centroid reduction (\bar{k}_j, \bar{v}_j) across all KV heads
    k_bar = torch.zeros((B, H, num_clusters, D), device=k_canonical.device, dtype=k_canonical.dtype)
    v_bar = torch.zeros_like(k_bar)
    k_bar.scatter_reduce_(2, idx, k_canonical, reduce="mean", include_self=False)
    v_bar.scatter_reduce_(2, idx, v, reduce="mean", include_self=False)

    # 2. Log-mass partition compensation \mu_j = log(m_j)
    ones = torch.ones((B, N), device=k_canonical.device, dtype=torch.float32)
    mass = torch.zeros((B, num_clusters), device=k_canonical.device, dtype=torch.float32)
    mass.scatter_reduce_(1, cluster_ids, ones, reduce="sum", include_self=False)
    log_mass_bias = torch.where(
        mass > 0,
        torch.log(mass.clamp_min(1.0)),
        torch.full_like(mass, float("-inf")),
    )[:, None, None, :]  # (B, 1, 1, M)

    return k_bar, v_bar, log_mass_bias.to(k_canonical.dtype)


def log_mass_kv_fold_numpy(
    k_canonical: np.ndarray,  # (B, H_kv, N, D)
    v: np.ndarray,            # (B, H_kv, N, D)
    cluster_ids: np.ndarray,  # (B, N) in [0, M-1]
    num_clusters: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy implementation of log_mass_kv_fold for deterministic verification."""
    B, H, N, D = k_canonical.shape
    k_bar = np.zeros((B, H, num_clusters, D), dtype=np.float64)
    v_bar = np.zeros((B, H, num_clusters, D), dtype=np.float64)
    mass = np.zeros((B, num_clusters), dtype=np.float64)

    for b in range(B):
        cids = cluster_ids[b]
        np.add.at(mass[b], cids, 1.0)
        denom = np.maximum(mass[b], 1.0)[:, None]
        for h in range(H):
            np.add.at(k_bar[b, h], cids, k_canonical[b, h].astype(np.float64))
            np.add.at(v_bar[b, h], cids, v[b, h].astype(np.float64))
            k_bar[b, h] /= denom
            v_bar[b, h] /= denom

    log_mass = np.where(mass > 0, np.log(np.maximum(mass, 1.0)), -np.inf)
    log_mass_bias = log_mass[:, None, None, :]
    return (
        k_bar.astype(k_canonical.dtype),
        v_bar.astype(v.dtype),
        log_mass_bias.astype(k_canonical.dtype),
    )


def log_mass_kv_fold(
    k_canonical: ArrayOrTensor,
    v: ArrayOrTensor,
    cluster_ids: ArrayOrTensor,
    num_clusters: int,
) -> Tuple[ArrayOrTensor, ArrayOrTensor, ArrayOrTensor]:
    """Unified dispatcher for RoPE-canonicalized log-mass KV folding."""
    if HAS_TORCH and isinstance(k_canonical, torch.Tensor):
        return log_mass_kv_fold_torch(k_canonical, v, cluster_ids, num_clusters)
    return log_mass_kv_fold_numpy(
        np.asarray(k_canonical),
        np.asarray(v),
        np.asarray(cluster_ids, dtype=np.int64),
        num_clusters,
    )


class RoPECanonicalizer:
    """Removes turn-relative 1D RoPE or 3D M-RoPE (temporal, height, width) phase shifts
    before folding, and re-applies anchor positions prior to SDPA execution.
    """

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        mrope_section: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.base = base
        if mrope_section is not None and sum(mrope_section) * 2 != head_dim:
            raise ValueError(
                f"mrope_section pairs {mrope_section} * 2 must equal head_dim {head_dim}"
            )
        self.mrope_section = mrope_section

    def _inv_freq_np(self, num_pairs: int) -> np.ndarray:
        return 1.0 / (self.base ** (np.arange(0, num_pairs, dtype=np.float64) / num_pairs))

    def _compute_cos_sin_np(self, positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if positions.ndim == 2:
            inv_freq = self._inv_freq_np(self.head_dim // 2)
            angles = positions[..., None].astype(np.float64) * inv_freq[None, None, :]
        elif positions.ndim == 3 and positions.shape[-1] == 3:
            sec = self.mrope_section or (
                self.head_dim // 6,
                self.head_dim // 6,
                self.head_dim // 2 - 2 * (self.head_dim // 6),
            )
            angles_list = []
            for axis_idx, pairs in enumerate(sec):
                inv_freq = self._inv_freq_np(pairs)
                angles_list.append(
                    positions[..., axis_idx : axis_idx + 1].astype(np.float64)
                    * inv_freq[None, None, :]
                )
            angles = np.concatenate(angles_list, axis=-1)
        else:
            raise ValueError(f"Unsupported positions shape: {positions.shape}")
        return np.cos(angles), np.sin(angles)

    @staticmethod
    def _apply_rotary_np(
        x: np.ndarray, cos: np.ndarray, sin: np.ndarray, inverse: bool = False
    ) -> np.ndarray:
        half = x.shape[-1] // 2
        x1 = x[..., :half].astype(np.float64)
        x2 = x[..., half:].astype(np.float64)
        c = cos[:, None, :, :]
        s = -sin[:, None, :, :] if inverse else sin[:, None, :, :]
        out1 = x1 * c - x2 * s
        out2 = x1 * s + x2 * c
        return np.concatenate([out1, out2], axis=-1).astype(x.dtype)

    def derotate(self, k_rot: ArrayOrTensor, positions: ArrayOrTensor) -> ArrayOrTensor:
        if HAS_TORCH and isinstance(k_rot, torch.Tensor):
            pos_np = positions.detach().cpu().numpy()
            cos_np, sin_np = self._compute_cos_sin_np(pos_np)
            cos = torch.from_numpy(cos_np).to(device=k_rot.device, dtype=torch.float32)
            sin = torch.from_numpy(sin_np).to(device=k_rot.device, dtype=torch.float32)
            half = k_rot.shape[-1] // 2
            x1, x2 = k_rot[..., :half].float(), k_rot[..., half:].float()
            c, s = cos[:, None, :, :], -sin[:, None, :, :]
            out = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
            return out.to(k_rot.dtype)

        cos_np, sin_np = self._compute_cos_sin_np(np.asarray(positions))
        return self._apply_rotary_np(np.asarray(k_rot), cos_np, sin_np, inverse=True)

    def rotate_anchor(
        self, k_bar: ArrayOrTensor, anchor_positions: ArrayOrTensor
    ) -> ArrayOrTensor:
        if HAS_TORCH and isinstance(k_bar, torch.Tensor):
            pos_np = anchor_positions.detach().cpu().numpy()
            cos_np, sin_np = self._compute_cos_sin_np(pos_np)
            cos = torch.from_numpy(cos_np).to(device=k_bar.device, dtype=torch.float32)
            sin = torch.from_numpy(sin_np).to(device=k_bar.device, dtype=torch.float32)
            half = k_bar.shape[-1] // 2
            x1, x2 = k_bar[..., :half].float(), k_bar[..., half:].float()
            c, s = cos[:, None, :, :], sin[:, None, :, :]
            out = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
            return out.to(k_bar.dtype)

        cos_np, sin_np = self._compute_cos_sin_np(np.asarray(anchor_positions))
        return self._apply_rotary_np(np.asarray(k_bar), cos_np, sin_np, inverse=False)


def _repeat_kv_gqa_np(x: np.ndarray, num_q_heads: int) -> np.ndarray:
    B, H_kv, S, D = x.shape
    if H_kv == num_q_heads:
        return x
    if num_q_heads % H_kv != 0:
        raise ValueError(f"H_q ({num_q_heads}) must be divisible by H_kv ({H_kv})")
    reps = num_q_heads // H_kv
    return np.repeat(x, reps, axis=1)


def folded_sdpa_attention(
    q: ArrayOrTensor,
    k_bar_anchored: ArrayOrTensor,
    v_bar: ArrayOrTensor,
    log_mass_bias: ArrayOrTensor,
) -> ArrayOrTensor:
    if HAS_TORCH and isinstance(q, torch.Tensor):
        H_q = q.shape[1]
        H_kv = k_bar_anchored.shape[1]
        if H_q != H_kv:
            reps = H_q // H_kv
            k_exp = k_bar_anchored.repeat_interleave(reps, dim=1)
            v_exp = v_bar.repeat_interleave(reps, dim=1)
        else:
            k_exp, v_exp = k_bar_anchored, v_bar
        return F.scaled_dot_product_attention(
            q, k_exp, v_exp, attn_mask=log_mass_bias, dropout_p=0.0, is_causal=False
        )

    q_np = np.asarray(q, dtype=np.float64)
    k_np = _repeat_kv_gqa_np(np.asarray(k_bar_anchored, dtype=np.float64), q_np.shape[1])
    v_np = _repeat_kv_gqa_np(np.asarray(v_bar, dtype=np.float64), q_np.shape[1])
    bias_np = np.asarray(log_mass_bias, dtype=np.float64)

    scale = 1.0 / math.sqrt(q_np.shape[-1])
    logits = np.matmul(q_np, np.swapaxes(k_np, -1, -2)) * scale + bias_np
    logits_max = np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    weights = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    return np.matmul(weights, v_np).astype(np.asarray(q).dtype)


@dataclass
class SecondOrderBoundDiagnostics:
    empirical_max_l2_error: float
    naive_eviction_l2_error: float
    theoretical_upper_bound: float
    max_cluster_key_variance: float
    max_cluster_kv_covariance: float
    compression_ratio: float


def compute_second_order_bound(
    q: np.ndarray,
    k_canonical: np.ndarray,
    v: np.ndarray,
    cluster_ids: np.ndarray,
    num_clusters: int,
    anchor_positions: Optional[np.ndarray] = None,
    token_positions: Optional[np.ndarray] = None,
    canonicalizer: Optional[RoPECanonicalizer] = None,
) -> SecondOrderBoundDiagnostics:
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k_canonical, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    cids = np.asarray(cluster_ids, dtype=np.int64)
    B, H_q, L_q, D = q64.shape
    N = k64.shape[2]

    k_bar, v_bar, log_mass_bias = log_mass_kv_fold_numpy(k64, v64, cids, num_clusters)

    if canonicalizer is not None and token_positions is not None and anchor_positions is not None:
        k_full_rot = canonicalizer.rotate_anchor(k64, token_positions)
        k_bar_rot = canonicalizer.rotate_anchor(k_bar, anchor_positions)
    else:
        k_full_rot = k64
        k_bar_rot = k_bar

    zero_bias_full = np.zeros((B, 1, 1, N), dtype=np.float64)
    attn_exact = folded_sdpa_attention(q64, k_full_rot, v64, zero_bias_full)
    attn_folded = folded_sdpa_attention(q64, k_bar_rot, v_bar, log_mass_bias)
    zero_bias_fold = np.where(np.isneginf(log_mass_bias), -np.inf, 0.0)
    attn_naive = folded_sdpa_attention(q64, k_bar_rot, v_bar, zero_bias_fold)

    emp_err = float(np.max(np.linalg.norm(attn_exact - attn_folded, axis=-1)))
    naive_err = float(np.max(np.linalg.norm(attn_exact - attn_naive, axis=-1)))

    k_rot_exp = _repeat_kv_gqa_np(k_full_rot, H_q)
    v_exp = _repeat_kv_gqa_np(v64, H_q)
    k_bar_exp = _repeat_kv_gqa_np(k_bar_rot, H_q)
    v_bar_exp = _repeat_kv_gqa_np(v_bar, H_q)

    max_var_k = 0.0
    max_cov_kv = 0.0
    max_bound = 0.0

    for b in range(B):
        for h in range(H_q):
            q_norms = np.linalg.norm(q64[b, h], axis=-1)
            out_norms = np.linalg.norm(attn_folded[b, h], axis=-1)
            cluster_term_per_q = np.zeros((L_q,), dtype=np.float64)
            max_rad_k = 0.0

            for j in range(num_clusters):
                mask = cids[b] == j
                m_j = int(np.sum(mask))
                if m_j <= 1:
                    continue
                dk = k_rot_exp[b, h, mask] - k_bar_exp[b, h, j : j + 1]
                dv = v_exp[b, h, mask] - v_bar_exp[b, h, j : j + 1]
                dk_norms = np.linalg.norm(dk, axis=-1)
                dv_norms = np.linalg.norm(dv, axis=-1)

                var_k = float(np.mean(dk_norms ** 2))
                cov_kv = float(np.mean(dk_norms * dv_norms))
                rad_k = float(np.max(dk_norms))
                v_bar_norm = float(np.linalg.norm(v_bar_exp[b, h, j]))
                dv_max = float(np.max(dv_norms))

                max_var_k = max(max_var_k, var_k)
                max_cov_kv = max(max_cov_kv, cov_kv)
                max_rad_k = max(max_rad_k, rad_k)

                term = (q_norms / math.sqrt(D)) * cov_kv + (
                    (q_norms ** 2) / (2.0 * D)
                ) * var_k * (v_bar_norm + dv_max)
                cluster_term_per_q = np.maximum(cluster_term_per_q, term)

            c_q = np.exp(q_norms * max_rad_k / math.sqrt(D)) * (1.0 + out_norms)
            bound_bh = float(np.max(2.0 * c_q * cluster_term_per_q))
            max_bound = max(max_bound, bound_bh)

    return SecondOrderBoundDiagnostics(
        empirical_max_l2_error=emp_err,
        naive_eviction_l2_error=naive_err,
        theoretical_upper_bound=max_bound,
        max_cluster_key_variance=max_var_k,
        max_cluster_kv_covariance=max_cov_kv,
        compression_ratio=float(N) / float(max(num_clusters, 1)),
    )


@dataclass
class TurnModalityTokens:
    turn_id: int
    patch_rgb: Optional[np.ndarray] = None
    code_source: Optional[str] = None
    code_token_spans: Optional[List[Tuple[int, int]]] = None
    num_prompt_tokens: int = 0


class VisualASTClusterBuilder:
    """Constructs hardware-aligned equivalence cluster IDs `cluster_ids` in [0, M-1]
    from multi-turn rendered visual residuals and superseded Python AST symbol definitions.
    """

    def __init__(
        self,
        delta: float = 0.03,
        target_budget: Optional[int] = None,
        fold_superseded_ast: bool = True,
    ) -> None:
        self.delta = delta
        self.target_budget = target_budget
        self.fold_superseded_ast = fold_superseded_ast

    @staticmethod
    def extract_ast_symbol_spans(code: str) -> Dict[str, Tuple[int, int]]:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return {}

        line_offsets = [0]
        for line in code.splitlines(keepends=True):
            line_offsets.append(line_offsets[-1] + len(line))

        def to_offset(lineno: int, col: int) -> int:
            idx = min(max(lineno - 1, 0), len(line_offsets) - 1)
            return line_offsets[idx] + col

        spans: Dict[str, Tuple[int, int]] = {}
        for node in tree.body:
            name: Optional[str] = None
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    name = target.id
            if (
                name is not None
                and getattr(node, "lineno", None) is not None
                and getattr(node, "end_lineno", None) is not None
            ):
                start = to_offset(node.lineno, getattr(node, "col_offset", 0))
                end = to_offset(node.end_lineno, getattr(node, "end_col_offset", 0))
                while end < len(code) and code[end] in ("\r", "\n"):
                    end += 1
                spans[name] = (start, end)
        return spans

    def build_clusters(
        self, turns: Sequence[TurnModalityTokens]
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        effective_delta = self.delta
        if self.target_budget is not None:
            effective_delta = self._calibrate_delta_for_budget(turns, self.target_budget)
        return self._assign_clusters_with_delta(turns, effective_delta)

    def _calibrate_delta_for_budget(
        self, turns: Sequence[TurnModalityTokens], budget: int
    ) -> float:
        residuals: List[float] = []
        last_patch: Optional[np.ndarray] = None
        for turn in turns:
            if turn.patch_rgb is not None:
                flat = turn.patch_rgb.reshape(-1, turn.patch_rgb.shape[-1]).astype(np.float64)
                if last_patch is not None and last_patch.shape == flat.shape:
                    diffs = np.linalg.norm(flat - last_patch, axis=-1)
                    residuals.extend(diffs.tolist())
                last_patch = flat
        if not residuals:
            return self.delta

        sorted_res = np.unique(np.sort(np.asarray(residuals, dtype=np.float64)))
        _, _, m_zero = self._assign_clusters_with_delta(turns, 0.0)
        if m_zero <= budget:
            return 0.0

        lo, hi = 0, len(sorted_res) - 1
        best_delta = float(sorted_res[-1])
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = float(sorted_res[mid])
            _, _, m_cand = self._assign_clusters_with_delta(turns, cand)
            if m_cand <= budget:
                best_delta = cand
                hi = mid - 1
            else:
                lo = mid + 1
        return best_delta

    def _assign_clusters_with_delta(
        self, turns: Sequence[TurnModalityTokens], delta: float
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        cluster_ids: List[int] = []
        anchor_indices: List[int] = []
        next_cluster_id = 0
        global_token_idx = 0

        visual_anchors: Dict[int, Tuple[int, np.ndarray]] = {}
        latest_symbol_turn: Dict[str, int] = {}
        per_turn_ast_spans: List[Dict[str, Tuple[int, int]]] = []
        for t_idx, turn in enumerate(turns):
            if self.fold_superseded_ast and turn.code_source:
                spans = self.extract_ast_symbol_spans(turn.code_source)
                per_turn_ast_spans.append(spans)
                for sym in spans:
                    latest_symbol_turn[sym] = t_idx
            else:
                per_turn_ast_spans.append({})

        for t_idx, turn in enumerate(turns):
            for _ in range(turn.num_prompt_tokens):
                cluster_ids.append(next_cluster_id)
                anchor_indices.append(global_token_idx)
                next_cluster_id += 1
                global_token_idx += 1

            if turn.patch_rgb is not None:
                flat_rgb = turn.patch_rgb.reshape(-1, turn.patch_rgb.shape[-1]).astype(np.float64)
                for p_idx in range(flat_rgb.shape[0]):
                    rgb = flat_rgb[p_idx]
                    if p_idx in visual_anchors:
                        prev_cid, anchor_rgb = visual_anchors[p_idx]
                        if float(np.linalg.norm(rgb - anchor_rgb)) <= delta:
                            cluster_ids.append(prev_cid)
                            global_token_idx += 1
                            continue
                    cid = next_cluster_id
                    next_cluster_id += 1
                    visual_anchors[p_idx] = (cid, rgb)
                    cluster_ids.append(cid)
                    anchor_indices.append(global_token_idx)
                    global_token_idx += 1

            if turn.code_token_spans is not None:
                ast_spans = per_turn_ast_spans[t_idx]
                superseded_symbol_cid: Dict[str, int] = {}
                for tok_start, tok_end in turn.code_token_spans:
                    matched_superseded: Optional[str] = None
                    if self.fold_superseded_ast and ast_spans:
                        for sym, (s_start, s_end) in ast_spans.items():
                            if (
                                tok_start >= s_start
                                and tok_end <= s_end
                                and latest_symbol_turn.get(sym, t_idx) > t_idx
                            ):
                                matched_superseded = sym
                                break
                    if matched_superseded is not None:
                        if matched_superseded not in superseded_symbol_cid:
                            cid = next_cluster_id
                            next_cluster_id += 1
                            superseded_symbol_cid[matched_superseded] = cid
                            anchor_indices.append(global_token_idx)
                        cluster_ids.append(superseded_symbol_cid[matched_superseded])
                    else:
                        cluster_ids.append(next_cluster_id)
                        anchor_indices.append(global_token_idx)
                        next_cluster_id += 1
                    global_token_idx += 1

        return (
            np.asarray(cluster_ids, dtype=np.int64)[None, :],
            np.asarray(anchor_indices, dtype=np.int64)[None, :],
            next_cluster_id,
        )
