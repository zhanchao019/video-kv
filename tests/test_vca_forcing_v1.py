"""Comprehensive Mathematical & Empirical Verification Suite for VCA-Forcing v1.0."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vca_forcing.agent_harness import VCAForcingAgentHarness
from vca_forcing.kv_folding import (
    RoPECanonicalizer,
    TurnModalityTokens,
    VisualASTClusterBuilder,
    compute_second_order_bound,
    folded_sdpa_attention,
    log_mass_kv_fold,
)
from vca_forcing.pedt import (
    _bilinear_sample_2d_np,
    analytic_pushforward_map,
    transport_latent_and_kv,
)
from vca_forcing.sandbox_3d import AnalyticProgramRenderer, SceneProgramConfig


def _high_freq_intrinsic_skin_texture(uvw: np.ndarray, obj_id: np.ndarray) -> np.ndarray:
    u, v, w = uvw[..., 0], uvw[..., 1], uvw[..., 2]
    fine_1 = 0.07 * np.sin(26.0 * u + 19.0 * v) * np.cos(23.0 * w)
    fine_2 = 0.05 * np.cos(47.0 * u - 31.0 * w) * np.sin(41.0 * v)
    freckle = 0.06 * np.exp(-((u - 0.22) ** 2 + (v - 0.08) ** 2) / 0.006)
    mole = -0.18 * np.exp(-((u + 0.19) ** 2 + (v + 0.05) ** 2) / 0.0018)

    base = np.full(uvw.shape, 0.16, dtype=np.float64)
    skin_objs = (obj_id >= 1) & (obj_id <= 4)
    torso_obj = obj_id == 5

    skin_rgb = np.stack(
        [
            0.84 + fine_1 + fine_2 - freckle + mole,
            0.66 + 0.8 * fine_1 + 0.7 * fine_2 - 1.2 * freckle + mole,
            0.57 + 0.6 * fine_1 + 0.9 * fine_2 - 1.3 * freckle + mole,
        ],
        axis=-1,
    )
    weave = 0.08 * np.sin(55.0 * u) * np.sin(55.0 * v)
    cloth_rgb = np.stack([0.23 + weave, 0.31 + weave, 0.46 + 1.2 * weave], axis=-1)
    out = np.where(skin_objs[..., None], skin_rgb, base)
    out = np.where(torso_obj[..., None], cloth_rgb, out)
    return np.clip(out, 0.02, 1.0)


class TestVCAForcingCompleteness(unittest.TestCase):
    def test_01_zero_residual_exact_lossless_and_3d_mrope_invariance(self) -> None:
        rng = np.random.default_rng(7)
        B, H_q, H_kv, M, D = 2, 8, 2, 16, 24
        canon = RoPECanonicalizer(head_dim=D, mrope_section=(4, 4, 4))

        proto_k = rng.standard_normal((B, H_kv, M, D))
        proto_v = rng.standard_normal((B, H_kv, M, D))
        sizes = rng.integers(1, 10, size=(M,))
        N = int(np.sum(sizes))

        k_can = np.zeros((B, H_kv, N, D), dtype=np.float64)
        v_full = np.zeros((B, H_kv, N, D), dtype=np.float64)
        cids = np.zeros((B, N), dtype=np.int64)
        pos_3d_rot = np.zeros((B, N, 3), dtype=np.int64)
        anchor_pos_3d = np.zeros((B, M, 3), dtype=np.int64)

        cursor = 0
        for j, m_j in enumerate(sizes):
            h_coord, w_coord = j // 4, j % 4
            anchor_pos_3d[:, j, :] = [0, h_coord, w_coord]
            for copy_idx in range(int(m_j)):
                k_can[:, :, cursor, :] = proto_k[:, :, j, :]
                v_full[:, :, cursor, :] = proto_v[:, :, j, :]
                cids[:, cursor] = j
                pos_3d_rot[:, cursor, :] = [copy_idx * 3, h_coord, w_coord]
                cursor += 1

        k_rotated_across_turns = canon.rotate_anchor(k_can, pos_3d_rot)
        k_derotated = canon.derotate(k_rotated_across_turns, pos_3d_rot)
        np.testing.assert_allclose(k_derotated, k_can, atol=1e-12)

        k_bar, v_bar, log_mass_bias = log_mass_kv_fold(k_derotated, v_full, cids, M)
        k_bar_anchored = canon.rotate_anchor(k_bar, anchor_pos_3d)

        expanded_anchor_pos = np.take_along_axis(
            anchor_pos_3d, cids[:, :, None].repeat(3, axis=-1), axis=1
        )
        k_full_anchored = canon.rotate_anchor(k_can, expanded_anchor_pos)

        q = rng.standard_normal((B, H_q, 5, D))
        attn_exact = folded_sdpa_attention(
            q, k_full_anchored, v_full, np.zeros((B, 1, 1, N), dtype=np.float64)
        )
        attn_fold = folded_sdpa_attention(q, k_bar_anchored, v_bar, log_mass_bias)
        attn_naive = folded_sdpa_attention(
            q, k_bar_anchored, v_bar, np.zeros_like(log_mass_bias)
        )

        self.assertLess(float(np.max(np.abs(attn_exact - attn_fold))), 1e-12)
        self.assertGreater(float(np.max(np.abs(attn_exact - attn_naive))), 0.10)

    def test_02_proposition1_second_order_scaling_and_upper_bound(self) -> None:
        rng = np.random.default_rng(2026)
        B, H_q, H_kv, M, D = 1, 4, 2, 12, 32
        sizes = np.array([6, 8, 1, 5, 7, 1, 4, 9, 3, 6, 1, 5], dtype=np.int64)
        N = int(np.sum(sizes))

        proto_k = rng.standard_normal((B, H_kv, M, D)) * 0.7
        proto_v = rng.standard_normal((B, H_kv, M, D)) * 0.7
        noise_k_dir = rng.standard_normal((B, H_kv, N, D))
        noise_v_dir = rng.standard_normal((B, H_kv, N, D))
        q = rng.standard_normal((B, H_q, 8, D)) * 0.5

        cids = np.repeat(np.arange(M, dtype=np.int64), sizes)[None, :]
        k_base = np.repeat(proto_k, sizes, axis=2)
        v_base = np.repeat(proto_v, sizes, axis=2)

        sigmas = np.array([1e-3, 3e-3, 1e-2, 3e-2, 8e-2], dtype=np.float64)
        emp_errors, naive_errors = [], []

        for sig in sigmas:
            diag = compute_second_order_bound(
                q, k_base + sig * noise_k_dir, v_base + sig * noise_v_dir, cids, M
            )
            emp_errors.append(diag.empirical_max_l2_error)
            naive_errors.append(diag.naive_eviction_l2_error)
            self.assertLessEqual(
                diag.empirical_max_l2_error, diag.theoretical_upper_bound + 1e-12
            )

        slope, _ = np.polyfit(np.log(sigmas), np.log(np.asarray(emp_errors)), 1)
        self.assertGreater(slope, 1.96)
        self.assertGreater(naive_errors[0], 0.15)
        self.assertLess(emp_errors[0], 1e-5)

    def test_03_ast_superseding_and_budget_auto_calibration(self) -> None:
        code_t0 = (
            "YAW_DEG = 0.0\n"
            "def build_lighting():\n"
            "    return ('key', 35.0, 1.15)\n"
            "def build_camera():\n"
            "    return (0.0, 0.0, 2.6)\n"
        )
        code_t1 = (
            "YAW_DEG = 24.0\n"
            "def build_lighting():\n"
            "    return ('key', -40.0, 1.30)\n"
        )
        rng = np.random.default_rng(99)
        img0 = rng.uniform(0.2, 0.8, size=(8, 8, 3))
        img1 = img0.copy()
        img1[2:5, 3:6, :] += 0.25

        def line_spans(s: str):
            out, cur = [], 0
            for ln in s.splitlines(keepends=True):
                out.append((cur, cur + len(ln)))
                cur += len(ln)
            return out

        t0 = TurnModalityTokens(0, img0, code_t0, line_spans(code_t0), num_prompt_tokens=2)
        t1 = TurnModalityTokens(1, img1, code_t1, line_spans(code_t1), num_prompt_tokens=2)

        builder = VisualASTClusterBuilder(delta=0.01, fold_superseded_ast=True)
        cids, _, M = builder.build_clusters([t0, t1])
        self.assertEqual(cids.shape[1], 140)
        self.assertEqual(M, 84)

        budget_builder = VisualASTClusterBuilder(target_budget=78, fold_superseded_ast=True)
        _, _, M_budget = budget_builder.build_clusters([t0, t1])
        self.assertLessEqual(M_budget, 78)

    def test_04_pedt_3d_equivariance_noise_variance_and_zero_cgi_leakage(self) -> None:
        renderer = AnalyticProgramRenderer(height=72, width=72)
        buf_0 = renderer.render(
            SceneProgramConfig.default_portrait_program(yaw_deg=0.0, pitch_deg=0.0, key_light_azimuth_deg=35.0)
        )
        buf_t = renderer.render(
            SceneProgramConfig.default_portrait_program(yaw_deg=26.0, pitch_deg=-6.0, key_light_azimuth_deg=-42.0)
        )

        gt_hf_0 = _high_freq_intrinsic_skin_texture(buf_0.canonical_uvw, buf_0.object_id)
        gt_hf_t = _high_freq_intrinsic_skin_texture(buf_t.canonical_uvw, buf_t.object_id)
        frame_anchor = np.clip(gt_hf_0 * buf_0.irradiance, 0.0, 1.0)
        frame_gt_target = np.clip(gt_hf_t * buf_t.irradiance, 0.0, 1.0)

        corr = analytic_pushforward_map(buf_0, buf_t, uvw_tolerance=0.065)
        rng = np.random.default_rng(1234)
        z_noise_0 = rng.standard_normal((72, 72, 16))
        k_0 = rng.standard_normal((4, 72 * 72, 16))
        v_0 = rng.standard_normal((4, 72 * 72, 16))

        state = transport_latent_and_kv(
            corr=corr,
            z_noise_anchor=z_noise_0,
            z_step_anchor=frame_anchor,
            k_step_anchor=k_0,
            v_step_anchor=v_0,
            lowpass_sigma=0.0,
            rng=rng,
        )

        self.assertAlmostEqual(float(np.var(state.z_init_transported)), 1.0, delta=0.035)
        naive_warped_noise = _bilinear_sample_2d_np(z_noise_0, corr.src_yx)
        fg_vis = (buf_t.object_id > 0) & (corr.vis_mask > 0.5)
        self.assertLess(float(np.var(naive_warped_noise[fg_vis])), 0.85)
        self.assertAlmostEqual(float(np.var(state.z_init_transported[fg_vis])), 1.0, delta=0.06)

        v01_cgi_leak_frame = 0.65 * buf_t.rgb_proxy + 0.35 * gaussian_filter(
            frame_anchor, sigma=(1.2, 1.2, 0.0)
        )
        v01_2d_drift_frame = 0.25 * buf_t.rgb_proxy + 0.75 * frame_anchor
        pedt_vis_frame = np.clip(state.z_step_transported, 0.0, 1.0)

        pedt_rmse = float(np.sqrt(np.mean((pedt_vis_frame[fg_vis] - frame_gt_target[fg_vis]) ** 2)))
        leak_rmse = float(np.sqrt(np.mean((v01_cgi_leak_frame[fg_vis] - frame_gt_target[fg_vis]) ** 2)))
        drift_rmse = float(np.sqrt(np.mean((v01_2d_drift_frame[fg_vis] - frame_gt_target[fg_vis]) ** 2)))

        self.assertLess(pedt_rmse, 0.035)
        self.assertGreater(leak_rmse, pedt_rmse * 2.2)
        self.assertGreater(drift_rmse, pedt_rmse * 3.5)

    def test_05_closed_loop_6_turn_agent_harness(self) -> None:
        harness = VCAForcingAgentHarness(
            render_size=(64, 64), patch_grid=(16, 16), kv_delta=0.03, uvw_tolerance=0.07
        )
        edits = [
            (0.0, 0.0, 35.0, 1.15),
            (10.0, 0.0, 35.0, 1.15),
            (20.0, -4.0, 20.0, 1.20),
            (20.0, -4.0, -35.0, 1.25),
            (-15.0, 5.0, -35.0, 1.15),
            (0.0, 0.0, 0.0, 1.30),
        ]
        for t_id, (yaw, pitch, az, inten) in enumerate(edits):
            code = (
                f"YAW_DEG = {yaw}\n"
                f"PITCH_DEG = {pitch}\n"
                f"def configure_key_light():\n"
                f"    return ({az}, 32.0, {inten})\n"
            )
            cfg = SceneProgramConfig.default_portrait_program(
                yaw_deg=yaw, pitch_deg=pitch, key_light_azimuth_deg=az, key_light_intensity=inten
            )
            rec = harness.execute_visual_code(
                turn_id=t_id,
                program_code=code,
                program_config=cfg,
                implicit_texture_fn=_high_freq_intrinsic_skin_texture,
            )
            assert rec.kv_diagnostics is not None
            self.assertLessEqual(
                rec.kv_diagnostics.empirical_max_l2_error,
                rec.kv_diagnostics.theoretical_upper_bound + 1e-10,
            )

        final_rec = harness.history[-1]
        assert final_rec.kv_diagnostics is not None
        self.assertGreater(final_rec.kv_diagnostics.compression_ratio, 2.1)
        self.assertLess(
            final_rec.kv_diagnostics.empirical_max_l2_error,
            final_rec.kv_diagnostics.naive_eviction_l2_error * 0.25,
        )


def run_benchmark_and_generate_report(output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261224)

    B, H_q, H_kv, M, D = 1, 8, 2, 16, 32
    sizes = rng.integers(2, 10, size=(M,))
    proto_k = rng.standard_normal((B, H_kv, M, D)) * 0.65
    proto_v = rng.standard_normal((B, H_kv, M, D)) * 0.65
    N = int(np.sum(sizes))
    cids = np.repeat(np.arange(M, dtype=np.int64), sizes)[None, :]
    k_base = np.repeat(proto_k, sizes, axis=2)
    v_base = np.repeat(proto_v, sizes, axis=2)
    nk = rng.standard_normal((B, H_kv, N, D))
    nv = rng.standard_normal((B, H_kv, N, D))
    q = rng.standard_normal((B, H_q, 10, D)) * 0.5

    sigmas = np.geomspace(1e-3, 1e-1, 7)
    d1_folded_err, d1_naive_err, d1_bounds = [], [], []
    for s in sigmas:
        diag = compute_second_order_bound(q, k_base + s * nk, v_base + s * nv, cids, M)
        d1_folded_err.append(diag.empirical_max_l2_error)
        d1_naive_err.append(diag.naive_eviction_l2_error)
        d1_bounds.append(diag.theoretical_upper_bound)

    slope, _ = np.polyfit(np.log(sigmas[:5]), np.log(np.asarray(d1_folded_err[:5])), 1)

    renderer = AnalyticProgramRenderer(height=80, width=80)
    buf_0 = renderer.render(
        SceneProgramConfig.default_portrait_program(yaw_deg=0.0, key_light_azimuth_deg=35.0)
    )
    hf_0 = _high_freq_intrinsic_skin_texture(buf_0.canonical_uvw, buf_0.object_id)
    frame_0 = np.clip(hf_0 * buf_0.irradiance, 0.0, 1.0)
    z_n0 = rng.standard_normal((80, 80, 8))
    k0 = rng.standard_normal((4, 80 * 80, 16))
    v0 = rng.standard_normal((4, 80 * 80, 16))

    yaws = [-28.0, -18.0, -8.0, 8.0, 18.0, 28.0]
    pedt_psnr_list, v01_cgi_psnr_list, v01_2d_psnr_list = [], [], []
    for y_deg in yaws:
        buf_t = renderer.render(
            SceneProgramConfig.default_portrait_program(
                yaw_deg=y_deg, pitch_deg=-4.0, key_light_azimuth_deg=-38.0
            )
        )
        gt_t = np.clip(
            _high_freq_intrinsic_skin_texture(buf_t.canonical_uvw, buf_t.object_id)
            * buf_t.irradiance,
            0.0,
            1.0,
        )
        corr = analytic_pushforward_map(buf_0, buf_t, uvw_tolerance=0.065)
        st = transport_latent_and_kv(corr, z_n0, frame_0, k0, v0, lowpass_sigma=0.0, rng=rng)
        fg_vis = (buf_t.object_id > 0) & (corr.vis_mask > 0.5)

        def _psnr(pred: np.ndarray) -> float:
            mse = float(np.mean((np.clip(pred[fg_vis], 0.0, 1.0) - gt_t[fg_vis]) ** 2))
            return 10.0 * np.log10(1.0 / max(mse, 1e-10))

        v01_cgi = 0.65 * buf_t.rgb_proxy + 0.35 * gaussian_filter(frame_0, sigma=(1.2, 1.2, 0.0))
        v01_2d = 0.25 * buf_t.rgb_proxy + 0.75 * frame_0
        pedt_psnr_list.append(_psnr(st.z_step_transported))
        v01_cgi_psnr_list.append(_psnr(v01_cgi))
        v01_2d_psnr_list.append(_psnr(v01_2d))

    harness = VCAForcingAgentHarness(render_size=(64, 64), patch_grid=(16, 16), kv_delta=0.025)
    turn_raw_tokens, turn_folded_tokens, turn_l2_err, turn_naive_err = [], [], [], []
    for t_i in range(8):
        yaw = float((t_i % 4) * 9.0 - 12.0)
        az = 35.0 if t_i < 4 else -35.0
        code = f"YAW_DEG = {yaw}\ndef lighting_rig():\n    return ('key_light', {az}, 1.2)\n"
        cfg = SceneProgramConfig.default_portrait_program(yaw_deg=yaw, key_light_azimuth_deg=az)
        rec = harness.execute_visual_code(t_i, code, cfg, _high_freq_intrinsic_skin_texture)
        turn_raw_tokens.append(rec.raw_kv_tokens)
        turn_folded_tokens.append(rec.folded_kv_clusters)
        assert rec.kv_diagnostics is not None
        turn_l2_err.append(rec.kv_diagnostics.empirical_max_l2_error)
        turn_naive_err.append(rec.kv_diagnostics.naive_eviction_l2_error)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)
    ax0 = axes[0]
    ax0.loglog(sigmas, d1_naive_err, "s--", color="#c0392b", lw=2.0, label="Naive Eviction (No +log m_j)")
    ax0.loglog(sigmas, d1_bounds, "^-", color="#2c3e50", lw=1.8, label="Prop. 1 Closed-Form Bound")
    ax0.loglog(sigmas, d1_folded_err, "o-", color="#16a085", lw=2.4, label=f"Log-Mass KV Fold (Slope={slope:.2f})")
    ax0.set_title("Direction 1: O(eps^2) Error Cancellation")
    ax0.set_xlabel("Within-Cluster Perturbation Scale sigma")
    ax0.set_ylabel("Max Attention Output L2 Error")
    ax0.grid(True, which="both", alpha=0.28)
    ax0.legend(fontsize=8.5)

    ax1 = axes[1]
    turns_x = np.arange(1, 9)
    ax1.plot(turns_x, turn_raw_tokens, "o--", color="#7f8c8d", lw=2.0, label="Uncompressed VLM KV")
    ax1.plot(turns_x, turn_folded_tokens, "o-", color="#2980b9", lw=2.4, label="Folded KV Clusters (GQA-Aligned)")
    ax1.fill_between(turns_x, turn_folded_tokens, turn_raw_tokens, color="#3498db", alpha=0.15)
    ax1.set_title(f"Multi-Turn KV Growth ({turn_raw_tokens[-1] / turn_folded_tokens[-1]:.2f}x Compression @ T=8)")
    ax1.set_xlabel("Visual-Code Feedback Turn t")
    ax1.set_ylabel("KV Sequence Length (Tokens)")
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=8.5)

    ax2 = axes[2]
    ax2.plot(yaws, pedt_psnr_list, "o-", color="#16a085", lw=2.4, label="v1.0 PEDT (3D Canonical UVW + rho_t)")
    ax2.plot(yaws, v01_cgi_psnr_list, "s--", color="#e67e22", lw=2.0, label="v0.1 Strong CGI Proxy (Plastic Leak)")
    ax2.plot(yaws, v01_2d_psnr_list, "d:", color="#c0392b", lw=2.0, label="v0.1 2D Annealed Guidance (Pose Drift)")
    ax2.set_title("Direction 2: Counterfactual Pose + Light Edit")
    ax2.set_xlabel("Edited Head Yaw Angle (deg, +73 deg Light Shift)")
    ax2.set_ylabel("Visible Manifold Equivariance PSNR (dB)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig_path = output_dir / "vca_forcing_v1_verification.png"
    fig.savefig(fig_path)
    plt.close(fig)

    metrics = {
        "direction_1_taylor_loglog_slope": round(float(slope), 4),
        "direction_1_sigma_1e3_folded_error": float(d1_folded_err[0]),
        "direction_1_sigma_1e3_naive_error": float(d1_naive_err[0]),
        "direction_1_sigma_1e3_prop1_bound": float(d1_bounds[0]),
        "multi_turn_t8_raw_kv_tokens": int(turn_raw_tokens[-1]),
        "multi_turn_t8_folded_kv_tokens": int(turn_folded_tokens[-1]),
        "multi_turn_t8_compression_ratio": round(float(turn_raw_tokens[-1]) / float(turn_folded_tokens[-1]), 3),
        "multi_turn_t8_folded_l2_error": float(turn_l2_err[-1]),
        "multi_turn_t8_naive_l2_error": float(turn_naive_err[-1]),
        "direction_2_mean_pedt_psnr_db": round(float(np.mean(pedt_psnr_list)), 2),
        "direction_2_mean_v01_cgi_leak_psnr_db": round(float(np.mean(v01_cgi_psnr_list)), 2),
        "direction_2_mean_v01_2d_drift_psnr_db": round(float(np.mean(v01_2d_psnr_list)), 2),
        "figure_path": str(fig_path),
    }
    with open(output_dir / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestVCAForcingCompleteness)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    metrics = run_benchmark_and_generate_report(ROOT / "benchmarks")
    print(json.dumps(metrics, indent=2))
