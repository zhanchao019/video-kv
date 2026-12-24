# VCA-Forcing v1.0 系统架构设定、白盒协议与 8×A100 实验规范

本文档定义 `vca-forcing` 仓库的工程模块边界、六通道白盒渲染张量协议（AOV Specification）、VLM 与扩散底座的挂载接口约定，以及在 **8×A100 (80GB)** 节点上的标准实验矩阵设定。

## 一、全局软件架构与模块职责

```text
vca_forcing/
├── kv_folding.py          # 算子 I (F_{Delta C}): 对数质量守恒 KV 折叠、3D M-RoPE 去旋器、Prop. 1 上界审计器、Visual+AST 建簇器
├── pedt.py                # 算子 II (T_{C_0->C_t}): 三维规范 UVW KD-Tree 亚像素对应、轮廓隔离双线性采样、方差守恒噪声推前、乘性辐照度调光
├── sandbox_3d.py          # 六通道三维解析光线追踪沙盒 + Blender 4.x Multilayer EXR AOV 节点自动注入脚本生成器
├── agent_harness.py       # 白盒 CodeAct 多轮闭环控制器（打通代码执行 -> 六通道渲染 -> PEDT 传输 -> VLM KV 折叠）
└── hf_diffusers_hooks.py  # 生产级 8×A100 模型钩子：Qwen2_5_VLFoldedCacheAdapter 与 FluxWanPEDTAttentionProcessor
```

## 二、核心张量与接口协议规范（API & Tensor Contracts）

### 2.1 方向一：`log_mass_kv_fold` 与 `RoPECanonicalizer` 契约
- **输入张量**：
  - `k_canonical`: `(B, H_kv, N, D)` — 经 `RoPECanonicalizer.derotate(k_rot, positions)` 剥离轮次相对位置相位后的规范空间 Key 张量；
  - `v`: `(B, H_kv, N, D)` — 原始 Value 张量；
  - `cluster_ids`: `(B, N)`，`int64` $\in [0, M-1]$，在所有 GQA 注意力头间严格共享；
  - `num_clusters`: `int` (`M <= N`)。
- **输出张量**：
  - `k_bar`: `(B, H_kv, M, D)` — 簇质心规范 Key，送入 SDPA 前调用 `RoPECanonicalizer.rotate_anchor(k_bar, anchor_pos)` 恢复锚点空间坐标；
  - `v_bar`: `(B, H_kv, M, D)` — 簇质心 Value；
  - `log_mass_bias`: `(B, 1, 1, M)` — 对数质量补偿偏置 $\mu_j = \log m_j$，直接作为 `attn_mask` 传入 `F.scaled_dot_product_attention`。

### 2.2 方向二：六通道白盒沙盒 `CanonicalSurfaceBuffer` 契约

| 通道字段名 | 张量形状与类型 | 物理与几何定义 | 在 PEDT 中的角色与安全边界 |
| :--- | :--- | :--- | :--- |
| `rgb_proxy` | `(H, W, 3)` `float64` $\in [0, 1]$ | 程序化粗模预览图 | **仅供调试与基线对比**；严禁注入扩散去噪末期以防 CG 塑料感泄露 |
| `depth` | `(H, W)` `float64` $\in (0, \infty]$ | 相机空间视线深度（背景为 $\infty$） | 锚点轮 $C_0$ 几何边界条件与遮挡一致性校验 |
| `normal` | `(H, W, 3)` `float64` $\|\mathbf{n}\|_2=1$ | 世界坐标系单位外法线 | 锚点轮 $C_0$ 结构法线约束 |
| `object_id` | `(H, W)` `int32` $\ge 0$ | 语义部件 / 铰接刚体 ID（`0` 为背景） | 跨物体对应隔离与深度轮廓边缘防渗色掩码 |
| `canonical_uvw` | `(H, W, 3)` `float64` $\in \Omega$ | 物体局部固有物质点坐标（刚体/骨骼变换严格不变） | 构建解析推前算子 $W_{C_0 \to C_t}$ 与可见掩码 $M_{\text{vis}}$ |
| `irradiance` | `(H, W, 3)` `float64` $\ge 0$ | 单位白反射率下的纯物理辐照度场 $E(C_t, x)$（含阴影） | 计算无反照率污染的乘性调光比 $\rho_t(x) = E_t(x)/E_0(W(x))$ |

## 三、8×A100 (80GB) 硬件切分与消融实验矩阵

1. **GPUs `0..3`（VLM 控制域）**：部署 `Qwen2.5-VL-7B/32B`（`head_dim=128, mrope_section=(16,24,24)`），通过 `Qwen2_5_VLFoldedCacheAdapter` 原地折叠历史多轮 KV。
2. **GPUs `4..7`（冻结扩散传输域）**：部署 `FLUX.1-dev` 或 `Wan2.1` / `Self-Forcing`，挂载 `FluxWanPEDTAttentionProcessor` 执行三维表面 Self-Attention KV 推前与物理辐照度比调光。
3. **标准四组消融矩阵**：
   - KV 算子消融：`Full-KV` vs. `SnapKV/H2O` vs. `Centroid-Only (无 +log m_j)` vs. `w/o 3D M-RoPE Derotate` vs. `VCA-Forcing F_{Delta C}`；
   - 视觉+AST 双模态建簇消融；
   - 扩散耦合消融：`v0.1 Strong CGI Proxy` vs. `v0.1 2D Annealed` vs. `PEDT w/ Naive Bilinear Noise` vs. `PEDT w/o Irradiance Ratio` vs. `VCA-Forcing PEDT`；
   - 单变量预算比 $M/N$ 与传输截止步 $\tau_{\text{cut}}$ 平滑 Pareto 曲线。
