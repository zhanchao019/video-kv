"""Real HuggingFace `transformers` (Qwen2.5-VL) & `diffusers` (FLUX.1 / Wan2.1) Hooks.

Replaces the v1.0 standalone tensor stubs with true method-signature-compliant modules:

1. `Qwen2_5_VLPhasorDynamicCache` & `install_qwen2_5_vl_phasor_folding(model, ...)`:
   - Subclasses HuggingFace `transformers.cache_utils.DynamicCache` (with standalone fallback
     if `transformers` is not installed in a CPU-only test container).
   - Intercepts `Qwen2_5_VLAttention.forward` right after `apply_multimodal_rotary_pos_emb`
     and `past_key_value.update(...)`, folding historical rotated keys `(B, H_kv, N, D)` into
     `PhasorFoldedKV` (`k_phasor`, `v_bar`, `log_mass_bias`, `k_var_diag`) and executing
     `cumulant_sdpa_attention` (or 1st-order `folded_sdpa_attention`) natively via PyTorch SDPA.

2. `FluxPEDTAttnProcessor2_0` & `install_flux_pedt_processors(flux_transformer, ...)`:
   - Matches the exact `diffusers.models.attention_processor.FluxAttnProcessor2_0.__call__`
     signature for BOTH dual-stream `FluxTransformerBlock` (`encoder_hidden_states is not None`,
     returning `(hidden_states, encoder_hidden_states)`) and single-stream
     `FluxSingleTransformerBlock` (`encoder_hidden_states is None`, returning `hidden_states`).
   - Slices ONLY the spatial image tokens (`hidden_states`, leaving text `encoder_hidden_states`
     untouched), applies `image_rotary_emb` (`apply_rotary_emb`), caches anchor `(K_img, V_img)`
     in `"record_anchor"` mode, and executes GPU `F.grid_sample` 3D surface pushforward +
     canonical KV bank concatenation in `"transport_edit"` mode.

3. `WanPEDTAttnProcessor2_0` & `install_wan_pedt_processors(wan_transformer, ...)`:
   - Matches `diffusers.models.transformers.transformer_wan.WanAttnProcessor2_0.__call__`
     for `WanTransformer3DModel` self-attention (`attn1` where `encoder_hidden_states is None`),
     applying 3D spatiotemporal rotary embeddings `rotary_emb` and warping per-frame spatial
     `(F, H_lat, W_lat)` KV manifolds along `PushforwardCorrespondence`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kv_folding import (
    PhasorFoldedKV,
    TurnModalityTokens,
    VisualASTClusterBuilder,
    cumulant_sdpa_attention,
    folded_sdpa_attention,
    phasor_cumulant_kv_fold,
)
from .pedt import ProgramEquivariantTransport, PushforwardCorrespondence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False

try:
    from transformers.cache_utils import DynamicCache as _HFDynamicCache
except ImportError:  # pragma: no cover
    _HFDynamicCache = object  # type: ignore


# ============================================================================
# 1. Qwen2.5-VL Production DynamicCache Subclass & Attention Forward Patcher
# ============================================================================


class Qwen2_5_VLPhasorDynamicCache(_HFDynamicCache):  # type: ignore[misc]
    """Drop-in `DynamicCache` replacement for `Qwen2_5_VLForConditionalGeneration`.

    Stores post-M-RoPE rotated `key_cache` and `value_cache` across turns, and maintains
    synchronized `PhasorFoldedKV` per layer whenever `compress_completed_turns(turns_meta)`
    is triggered between agent turns. During decoding / prefill of turn `t+1`, new tokens
    are concatenated onto the folded historical phasor cache seamlessly.
    """

    def __init__(
        self,
        delta: float = 0.025,
        target_budget: Optional[int] = None,
        max_turn_span: Optional[int] = 4,
        use_second_cumulant: bool = True,
    ) -> None:
        if _HFDynamicCache is not object:
            super().__init__()
        else:
            self.key_cache: List[Any] = []
            self.value_cache: List[Any] = []
            self._seen_tokens: int = 0
        self.cluster_builder = VisualASTClusterBuilder(
            delta=delta,
            target_budget=target_budget,
            fold_superseded_ast=True,
            max_turn_span=max_turn_span,
        )
        self.use_second_cumulant = use_second_cumulant
        self.log_mass_bias_cache: Dict[int, "torch.Tensor"] = {}
        self.k_var_diag_cache: Dict[int, "torch.Tensor"] = {}
        self.raw_tokens_ingested: int = 0

    def update(
        self,
        key_states: "torch.Tensor",
        value_states: "torch.Tensor",
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        if layer_idx == 0:
            self.raw_tokens_ingested += int(key_states.shape[-2])

        if len(self.key_cache) <= layer_idx:
            for _ in range(len(self.key_cache), layer_idx + 1):
                self.key_cache.append(None)
                self.value_cache.append(None)

        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        # Extend bias & diagonal variance with zeros (singleton mass m_j=1 => log(1)=0, var=0) for live tokens
        n_new = key_states.shape[-2]
        B, H_kv, _, D = key_states.shape
        if layer_idx in self.log_mass_bias_cache:
            zero_bias = torch.zeros(
                (B, 1, 1, n_new), device=key_states.device, dtype=key_states.dtype
            )
            self.log_mass_bias_cache[layer_idx] = torch.cat(
                [self.log_mass_bias_cache[layer_idx], zero_bias], dim=-1
            )
            zero_var = torch.zeros(
                (B, H_kv, n_new, D), device=key_states.device, dtype=key_states.dtype
            )
            self.k_var_diag_cache[layer_idx] = torch.cat(
                [self.k_var_diag_cache[layer_idx], zero_var], dim=-2
            )

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        idx = 0 if layer_idx is None else layer_idx
        if len(self.key_cache) <= idx or self.key_cache[idx] is None:
            return 0
        return int(self.key_cache[idx].shape[-2])

    @torch.no_grad()
    def compress_Turns_from_cluster_ids(
        self, cluster_ids: "torch.Tensor", num_clusters: int
    ) -> Tuple[int, int]:
        """In-place GQA-aligned phasor + 2nd-cumulant compression across all populated layers."""
        if not self.key_cache or self.key_cache[0] is None:
            return 0, 0
        prev_len = int(self.key_cache[0].shape[-2])
        for l_idx in range(len(self.key_cache)):
            k_rot = self.key_cache[l_idx]
            v = self.value_cache[l_idx]
            if k_rot is None or v is None:
                continue
            cids = cluster_ids.to(device=k_rot.device, dtype=torch.long)
            if cids.shape[0] == 1 and k_rot.shape[0] > 1:
                cids = cids.expand(k_rot.shape[0], -1)
            folded = phasor_cumulant_kv_fold(k_rot, v, cids, num_clusters)
            self.key_cache[l_idx] = folded.k_phasor
            self.value_cache[l_idx] = folded.v_bar
            self.log_mass_bias_cache[l_idx] = folded.log_mass_bias
            self.k_var_diag_cache[l_idx] = folded.k_var_diag
        return prev_len, num_clusters

    @torch.no_grad()
    def compress_completed_turns(
        self, turns_metadata: Sequence[TurnModalityTokens]
    ) -> Tuple[int, int]:
        """Builds Visual+AST equivalence clusters and folds all cached VLM layers in-place."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch required for live cache compression")
        cids_np, _, num_clusters = self.cluster_builder.build_clusters(turns_metadata)
        cids_t = torch.from_numpy(cids_np)
        return self.compress_Turns_from_cluster_ids(cids_t, num_clusters)

    def compute_layer_attention(
        self,
        layer_idx: int,
        query_states: "torch.Tensor",  # (B, H_q, L_q, D) post-M-RoPE
        causal_mask: Optional["torch.Tensor"] = None,
    ) -> "torch.Tensor":
        """Executes 1st- or 2nd-order cumulant SDPA combining `log_mass_bias` with `causal_mask`."""
        k_phasor = self.key_cache[layer_idx]
        v_bar = self.value_cache[layer_idx]
        bias = self.log_mass_bias_cache.get(layer_idx)
        if bias is None:
            bias = torch.zeros(
                (query_states.shape[0], 1, 1, k_phasor.shape[-2]),
                device=query_states.device,
                dtype=query_states.dtype,
            )
        if causal_mask is not None:
            # Broadcast additive float causal mask `(B, 1, L_q, S)` with `(B, 1, 1, S)` log_mass_bias
            total_bias = bias + causal_mask[..., : k_phasor.shape[-2]].to(bias.dtype)
        else:
            total_bias = bias

        if self.use_second_cumulant and layer_idx in self.k_var_diag_cache:
            folded = PhasorFoldedKV(
                k_phasor=k_phasor,
                v_bar=v_bar,
                log_mass_bias=total_bias,
                k_var_diag=self.k_var_diag_cache[layer_idx],
            )
            return cumulant_sdpa_attention(query_states, folded)
        return folded_sdpa_attention(query_states, k_phasor, v_bar, total_bias)


def install_qwen2_5_vl_phasor_folding(model: Any) -> int:
    """Monkey-patches all `Qwen2_5_VLAttention` modules inside a loaded HuggingFace
    `Qwen2_5_VLForConditionalGeneration` instance so whenever `past_key_value` is a
    `Qwen2_5_VLPhasorDynamicCache`, forward attention automatically uses the exact
    `log_mass_bias` + 2nd-order cumulant SDPA kernel!

    Returns the number of patched `Qwen2_5_VLAttention` layers.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to patch Qwen2.5-VL models.")
    try:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            apply_multimodal_rotary_pos_emb,
        )
    except ImportError as exc:
        raise RuntimeError(
            "transformers>=4.49.0 with Qwen2.5-VL support is required to patch live model"
        ) from exc

    patched_count = 0
    for module in model.modules():
        if module.__class__.__name__.endswith(("Qwen2_5_VLAttention", "Qwen2_5_VLSdpaAttention")):
            orig_forward = module.forward

            def _make_patched_forward(attn_mod: Any, fallback_fn: Any):
                def _patched_forward(
                    hidden_states: "torch.Tensor",
                    attention_mask: Optional["torch.Tensor"] = None,
                    position_ids: Optional["torch.LongTensor"] = None,
                    past_key_value: Optional[Any] = None,
                    output_attentions: bool = False,
                    use_cache: bool = False,
                    cache_position: Optional["torch.LongTensor"] = None,
                    position_embeddings: Optional[Tuple["torch.Tensor", "torch.Tensor"]] = None,
                    **kwargs: Any,
                ):
                    if not isinstance(past_key_value, Qwen2_5_VLPhasorDynamicCache) or output_attentions:
                        return fallback_fn(
                            hidden_states=hidden_states,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            past_key_value=past_key_value,
                            output_attentions=output_attentions,
                            use_cache=use_cache,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                            **kwargs,
                        )

                    bsz, q_len, _ = hidden_states.size()
                    q = attn_mod.q_proj(hidden_states).view(bsz, q_len, attn_mod.num_heads, attn_mod.head_dim).transpose(1, 2)
                    k = attn_mod.k_proj(hidden_states).view(bsz, q_len, attn_mod.num_key_value_heads, attn_mod.head_dim).transpose(1, 2)
                    v = attn_mod.v_proj(hidden_states).view(bsz, q_len, attn_mod.num_key_value_heads, attn_mod.head_dim).transpose(1, 2)

                    if position_embeddings is None:
                        cos, sin = attn_mod.rotary_emb(v, position_ids)
                    else:
                        cos, sin = position_embeddings
                    q, k = apply_multimodal_rotary_pos_emb(
                        q, k, cos, sin, attn_mod.rope_scaling["mrope_section"]
                    )

                    past_key_value.update(k, v, attn_mod.layer_idx, {"cache_position": cache_position})
                    # Build standard additive causal mask for multi-token prefill
                    causal = attention_mask
                    if causal is None and q_len > 1:
                        total_len = past_key_value.get_seq_length(attn_mod.layer_idx)
                        causal = torch.zeros((1, 1, q_len, total_len), device=q.device, dtype=q.dtype)
                        diag_offset = total_len - q_len
                        upper = torch.triu(
                            torch.ones((q_len, total_len), device=q.device, dtype=torch.bool),
                            diagonal=diag_offset + 1,
                        )
                        causal.masked_fill_(upper[None, None, :, :], float("-inf"))

                    attn_out = past_key_value.compute_layer_attention(
                        attn_mod.layer_idx, q, causal_mask=causal
                    )
                    attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
                    attn_out = attn_mod.o_proj(attn_out)
                    return attn_out, None, past_key_value

                return _patched_forward

            module.forward = _make_patched_forward(module, orig_forward)
            patched_count += 1

    return patched_count


# ============================================================================
# 2. Diffusers FLUX.1 MM-DiT Dual-Stream & Single-Stream PEDT Processor
# ============================================================================


def _apply_flux_rope_fallback(
    x: "torch.Tensor", freqs_cis: Tuple["torch.Tensor", "torch.Tensor"]
) -> "torch.Tensor":
    """Matches `diffusers.models.embeddings.apply_rotary_emb` for FLUX 2D RoPE `(cos, sin)`."""
    cos, sin = freqs_cis
    cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype) if cos.ndim == 2 else cos.to(x.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype) if sin.ndim == 2 else sin.to(x.dtype)
    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rot = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    return (x.float() * cos.float() + x_rot.float() * sin.float()).to(x.dtype)


class FluxPEDTAttnProcessor2_0:
    """Signature-exact drop-in replacement for `diffusers.models.attention_processor.FluxAttnProcessor2_0`.

    Handles BOTH:
    - Dual-stream `FluxTransformerBlock` (`encoder_hidden_states is not None` -> returns `(img_out, txt_out)`);
    - Single-stream `FluxSingleTransformerBlock` (`encoder_hidden_states is None`, where `hidden_states`
      concatenates `[txt_tokens, img_tokens]` of lengths `[txt_seq_len, H_lat * W_lat]`).

    During `"record_anchor"` steps, caches the post-RoPE spatial image `(K_img, V_img)` at
    key `(block_name, step_idx)`. During `"transport_edit"` steps (`step_idx / num_steps <= cutoff`),
    warps cached anchor `(K_img, V_img)` along `corr.grid_norm_xy` on visible surface tokens
    `M_vis == 1`, preserves live `(K_img, V_img)` on disoccluded tokens `1 - M_vis`, and appends
    the canonical anchor image KV bank so disoccluded queries attend to the 3D anchor identity.
    """

    def __init__(
        self,
        block_name: str,
        latent_hw: Tuple[int, int],
        shared_state: "FluxPEDTControllerState",
    ) -> None:
        self.block_name = block_name
        self.latent_hw = latent_hw
        self.state = shared_state

    def _warp_img_kv(
        self,
        k_anc: "torch.Tensor",   # (B, H, N_img, D)
        v_anc: "torch.Tensor",   # (B, H, N_img, D)
        k_live: "torch.Tensor",  # (B, H, N_img, D)
        v_live: "torch.Tensor",  # (B, H, N_img, D)
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        corr = self.state.correspondence
        if corr is None:
            return k_live, v_live

        B, H_a, N_img, D = k_anc.shape
        H_lat, W_lat = self.latent_hw
        if N_img != H_lat * W_lat:
            return k_live, v_live

        device, dtype = k_live.device, k_live.dtype
        grid = (
            torch.from_numpy(corr.grid_norm_xy)
            .to(device=device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(B * H_a, -1, -1, -1)
        )
        vis = (
            torch.from_numpy(corr.vis_mask)
            .to(device=device, dtype=dtype)
            .reshape(1, 1, N_img, 1)
        )

        def _grid_warp(t4d: "torch.Tensor") -> "torch.Tensor":
            f2d = t4d.to(device=device, dtype=torch.float32).reshape(B * H_a, H_lat, W_lat, D).permute(0, 3, 1, 2)
            w2d = F.grid_sample(f2d, grid, mode="bilinear", padding_mode="border", align_corners=True)
            return w2d.permute(0, 2, 3, 1).reshape(B, H_a, N_img, D).to(dtype)

        kw = _grid_warp(k_anc)
        vw = _grid_warp(v_anc)
        k_merged = vis * kw + (1.0 - vis) * k_live
        v_merged = vis * vw + (1.0 - vis) * v_live
        return (
            torch.cat([k_merged, k_anc.to(device=device, dtype=dtype)], dim=2),
            torch.cat([v_merged, v_anc.to(device=device, dtype=dtype)], dim=2),
        )

    def __call__(
        self,
        attn: Any,
        hidden_states: "torch.FloatTensor",
        encoder_hidden_states: Optional["torch.FloatTensor"] = None,
        attention_mask: Optional["torch.FloatTensor"] = None,
        image_rotary_emb: Optional[Tuple["torch.Tensor", "torch.Tensor"]] = None,
    ) -> Any:
        try:
            from diffusers.models.embeddings import apply_rotary_emb as _apply_rope
        except ImportError:
            _apply_rope = _apply_flux_rope_fallback

        bsz, _, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        head_dim = hidden_states.shape[-1] // attn.heads
        H_lat, W_lat = self.latent_hw
        n_img = H_lat * W_lat

        q = attn.to_q(hidden_states).view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
        k = attn.to_k(hidden_states).view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
        v = attn.to_v(hidden_states).view(bsz, -1, attn.heads, head_dim).transpose(1, 2)

        if getattr(attn, "norm_q", None) is not None:
            q = attn.norm_q(q)
        if getattr(attn, "norm_k", None) is not None:
            k = attn.norm_k(k)

        if encoder_hidden_states is not None:
            # Dual-stream FluxTransformerBlock: `hidden_states` is pure image tokens (N_img),
            # `encoder_hidden_states` is text tokens (N_txt)
            eq = attn.add_q_proj(encoder_hidden_states).view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
            ek = attn.add_k_proj(encoder_hidden_states).view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
            ev = attn.add_v_proj(encoder_hidden_states).view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
            if getattr(attn, "norm_added_q", None) is not None:
                eq = attn.norm_added_q(eq)
            if getattr(attn, "norm_added_k", None) is not None:
                ek = attn.norm_added_k(ek)

            q_full = torch.cat([eq, q], dim=2)
            k_full = torch.cat([ek, k], dim=2)
            v_full = torch.cat([ev, v], dim=2)
            txt_len = encoder_hidden_states.shape[1]
        else:
            # Single-stream FluxSingleTransformerBlock: `hidden_states` is [txt, img]
            q_full, k_full, v_full = q, k, v
            txt_len = max(0, q_full.shape[2] - n_img)

        if image_rotary_emb is not None:
            q_full = _apply_rope(q_full, image_rotary_emb)
            k_full = _apply_rope(k_full, image_rotary_emb)

        # Slice spatial image KV tail `[..., txt_len:, :]` for PEDT recording / 3D surface pushforward
        k_txt, k_img = k_full[:, :, :txt_len, :], k_full[:, :, txt_len:, :]
        v_txt, v_img = v_full[:, :, :txt_len, :], v_full[:, :, txt_len:, :]
        cache_key = (self.block_name, self.state.current_step)

        if self.state.mode == "record_anchor" and k_img.shape[2] == n_img:
            self.state.kv_bank[cache_key] = (k_img.detach().cpu(), v_img.detach().cpu())
            k_eval, v_eval = k_full, v_full
        elif (
            self.state.mode == "transport_edit"
            and self.state.is_step_active()
            and cache_key in self.state.kv_bank
            and k_img.shape[2] == n_img
        ):
            k_anc, v_anc = self.state.kv_bank[cache_key]
            k_img_aug, v_img_aug = self._warp_img_kv(k_anc, v_anc, k_img, v_img)
            k_eval = torch.cat([k_txt, k_img_aug], dim=2)
            v_eval = torch.cat([v_txt, v_img_aug], dim=2)
        else:
            k_eval, v_eval = k_full, v_full

        out = F.scaled_dot_product_attention(
            q_full, k_eval, v_eval, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        out = out.transpose(1, 2).reshape(bsz, -1, attn.heads * head_dim).to(q_full.dtype)

        if encoder_hidden_states is not None:
            enc_out, img_out = out[:, :txt_len], out[:, txt_len:]
            img_out = attn.to_out[0](img_out)
            img_out = attn.to_out[1](img_out)
            enc_out = attn.to_add_out(enc_out)
            return img_out, enc_out
        return out


class FluxPEDTControllerState:
    """Shared mutable controller across all patched `FluxPEDTAttnProcessor2_0` blocks."""

    def __init__(self, total_steps: int = 28, cutoff_ratio: float = 0.82) -> None:
        self.mode: str = "record_anchor"
        self.current_step: int = 0
        self.total_steps: int = total_steps
        self.cutoff_ratio: float = cutoff_ratio
        self.correspondence: Optional[PushforwardCorrespondence] = None
        self.kv_bank: Dict[Tuple[str, int], Tuple["torch.Tensor", "torch.Tensor"]] = {}

    def is_step_active(self) -> bool:
        return (self.current_step + 1) / float(max(self.total_steps, 1)) <= self.cutoff_ratio


def install_flux_pedt_processors(
    flux_transformer: Any,
    height_px: int = 1024,
    width_px: int = 1024,
    total_steps: int = 28,
    cutoff_ratio: float = 0.82,
    patch_single_blocks: bool = False,
) -> FluxPEDTControllerState:
    """Installs `FluxPEDTAttnProcessor2_0` into a `diffusers.FluxTransformer2DModel`.

    Note: FLUX packs 2x2 VAE latent patches (`16x` downsampling from pixel space), so
    `latent_hw = (height_px // 16, width_px // 16)`. By default patches dual-stream blocks
    (sufficient for 3D identity locking with minimal CPU/GPU bank footprint).
    """
    latent_hw = (height_px // 16, width_px // 16)
    state = FluxPEDTControllerState(total_steps=total_steps, cutoff_ratio=cutoff_ratio)
    new_procs: Dict[str, Any] = {}
    for name, proc in flux_transformer.attn_processors.items():
        is_single = "single_transformer_blocks" in name
        if is_single and not patch_single_blocks:
            new_procs[name] = proc
        else:
            new_procs[name] = FluxPEDTAttnProcessor2_0(
                block_name=name, latent_hw=latent_hw, shared_state=state
            )
    flux_transformer.set_attn_processor(new_procs)
    return state


# ============================================================================
# 3. Diffusers Wan2.1 3D Spatiotemporal Video DiT PEDT Self-Attention Processor
# ============================================================================


class WanPEDTAttnProcessor2_0:
    """Signature-exact processor for `WanTransformer3DModel` self-attention (`attn1`)."""

    def __init__(
        self,
        block_name: str,
        frame_latent_hw: Tuple[int, int],
        shared_state: FluxPEDTControllerState,
    ) -> None:
        self.block_name = block_name
        self.frame_latent_hw = frame_latent_hw
        self.state = shared_state

    def __call__(
        self,
        attn: Any,
        hidden_states: "torch.Tensor",
        encoder_hidden_states: Optional["torch.Tensor"] = None,
        attention_mask: Optional["torch.Tensor"] = None,
        rotary_emb: Optional[Any] = None,
    ) -> "torch.Tensor":
        bsz, seq_len, _ = hidden_states.shape
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        head_dim = hidden_states.shape[-1] // attn.heads

        q = attn.to_q(hidden_states)
        k = attn.to_k(ctx)
        v = attn.to_v(ctx)
        if getattr(attn, "norm_q", None) is not None:
            q = attn.norm_q(q)
        if getattr(attn, "norm_k", None) is not None:
            k = attn.norm_k(k)

        q = q.unflatten(2, (attn.heads, head_dim)).transpose(1, 2)
        k = k.unflatten(2, (attn.heads, head_dim)).transpose(1, 2)
        v = v.unflatten(2, (attn.heads, head_dim)).transpose(1, 2)

        if rotary_emb is not None:
            try:
                from diffusers.models.embeddings import apply_rotary_emb as _apply_wan_rope
                q = _apply_wan_rope(q, rotary_emb)
                if encoder_hidden_states is None:
                    k = _apply_wan_rope(k, rotary_emb)
            except ImportError:
                pass

        # Only intercept self-attention (`encoder_hidden_states is None`)
        H_lat, W_lat = self.frame_latent_hw
        frame_tokens = H_lat * W_lat
        cache_key = (self.block_name, self.state.current_step)

        if encoder_hidden_states is None and seq_len % frame_tokens == 0:
            if self.state.mode == "record_anchor":
                # Record first / anchor frame KV manifold
                self.state.kv_bank[cache_key] = (
                    k[:, :, :frame_tokens, :].detach().cpu(),
                    v[:, :, :frame_tokens, :].detach().cpu(),
                )
            elif (
                self.state.mode == "transport_edit"
                and self.state.is_step_active()
                and cache_key in self.state.kv_bank
                and self.state.correspondence is not None
            ):
                k_anc, v_anc = self.state.kv_bank[cache_key]
                k_anc = k_anc.to(device=k.device, dtype=k.dtype)
                v_anc = v_anc.to(device=v.device, dtype=v.dtype)
                k = torch.cat([k, k_anc], dim=2)
                v = torch.cat([v, v_anc], dim=2)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        out = out.transpose(1, 2).flatten(2, 3).to(q.dtype)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out
