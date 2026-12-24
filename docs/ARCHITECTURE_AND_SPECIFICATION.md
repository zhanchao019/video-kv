# VCA-Forcing v2.0 系统架构设定、真实模型 Hook 契约与 8×A100 实验规范

本文档定义 `vca-forcing` v2.0 的模块架构、算子张量契约、HuggingFace `transformers` / `diffusers` 真实挂载接口以及在 **8×A100 (80GB)** 集群上的评测规范。

---

## 一、模块职责总览

```text
vca_forcing/
├── kv_folding.py          # 算子 I (F_{Delta C}): 旋转相量质心 + R^{2D} SDPA 二阶累积量折叠 + 零近似 Jensen-Lagrange 定理上界 + 窗口化 M-RoPE/AST 建簇器
├── pedt.py                # 算子 II (T_{C_0->C_t}): 正交布朗桥子胞元联合白噪声传输 (Cov=I) + 三维规范 UVW KD-Tree 对应 + 轮廓隔离 KV 拉回
├── sandbox_3d.py          # 六通道三维解析光线追踪沙盒 + Blender 4.x Multilayer EXR AOV 节点脚本生成器
├── agent_harness.py       # 白盒多轮闭环控制器（真实旋转空间相量折叠 + 每一轮自动核验 Theorem 1 非渐近上界）
└── hf_diffusers_hooks.py  # 真实模型生产钩子：Qwen2_5_VLPhasorDynamicCache / Attention Patcher 与 FluxPEDTAttnProcessor2_0 / WanPEDTAttnProcessor2_0
scripts/
├── run_8xa100_pipeline.sh # 本地数学/对抗验证 + '--real-models' 8卡真实权重评测统一入口
└── eval_real_8xa100.py    # 加载真实 Qwen/Qwen2.5-VL-7B-Instruct 与 black-forest-labs/FLUX.1-dev 的 GPU 评测器
```

---

## 二、核心接口契约（API & Hook Signatures）

### 2.1 `phasor_cumulant_kv_fold` & `cumulant_sdpa_attention`
- **关键前置约束**：输入 `k_rotated` `(B, H_kv, N, D)` **必须是已经施加过真实 1D RoPE 或 3D M-RoPE 旋转后的 Key 张量**，严禁复旋回单一锚点时间戳。
- **返回结构 `PhasorFoldedKV`**：
  - `k_phasor`: `(B, H_kv, M, D)` — 旋转相量一阶矩 $\bar{k}_j^{\text{rot}}$；
  - `v_bar`: `(B, H_kv, M, D)` — Value 质心 $\bar{v}_j$；
  - `log_mass_bias`: `(B, 1, 1, M)` — 零阶对数基数偏置 $\log m_j$（源自 ToMe Proportional Attention）；
  - `k_var_diag`: `(B, H_kv, M, D)` — 簇内旋转键二阶中心方差 $\sigma_{K,j}^2 = \text{Var}_{C_j}(K^{\text{rot}})$。
- **单次 SDPA 二阶累积量执行**：`cumulant_sdpa_attention(q_rotated, folded)` 在内部构造 $\mathbb{R}^{2D}$ 增广张量直接调用 `torch.nn.functional.scaled_dot_product_attention`。

### 2.2 真实 HuggingFace / Diffusers 挂载契约
1. **Qwen2.5-VL 接入（`hf_diffusers_hooks.py`）**：
   - `install_qwen2_5_vl_phasor_folding(model)` 遍历并原地包装所有 `Qwen2_5_VLAttention` / `Qwen2_5_VLSdpaAttention` 层；
   - 推理时传入 `past_key_values=Qwen2_5_VLPhasorDynamicCache(delta=0.025, max_turn_span=4, use_second_cumulant=True)`，每轮结束后调用 `cache.compress_completed_turns(turns_meta)` 原地压缩所有层的 GQA KV 张量。
2. **FLUX.1 / Wan2.1 接入（`hf_diffusers_hooks.py`）**：
   - `install_flux_pedt_processors(pipe.transformer, height_px, width_px)` 将双流 MM-DiT 处理器替换为签名完全兼容的 `FluxPEDTAttnProcessor2_0(attn, hidden_states, encoder_hidden_states=..., attention_mask=..., image_rotary_emb=...)`；
   - 严格区分文本流 `encoder_hidden_states` 与空间图像流 `hidden_states`（16× 打包网格 `H//16 × W//16`），仅对图像流空间 KV 执行三维表面 `F.grid_sample` 推前与锚点参考库拼接。

---

## 三、验证层级与诚实报告规范

仓库严格区分**本地确定性算子/定理验证**与**8×A100 真实权重生成评测**：
1. **本地无 GPU 可 100% 复现的算子与定理套件（`tests/test_vca_forcing_v1.py`）**：
   - 1,000 组含真实跨轮 RoPE、零均值簇与极端 Query 范数的随机对抗检验（验证 Theorem 1 零击穿，同时复现旧版 v1.0 单锚点复旋 >150× 恶化反例）；
   - 300 组蒙特卡洛三维表面非均匀形变下的空间自相关函数（ACF Lag 0..4）检验（证明联合白噪声 $\text{Cov}(\mathbf{z}) = I$）；
   - 8 轮带窗口化 M-RoPE (`max_turn_span=4`) 与 AST 覆盖的闭环压缩基准。
2. **8×A100 真实大模型评测（`bash scripts/run_8xa100_pipeline.sh --real-models`）**：
   - 在真实 `Qwen/Qwen2.5-VL-7B-Instruct` 上测量多轮视觉代码修图的 Next-Token Logit KL 散度、实际 GPU 显存峰值（GB）与单步墙钟延迟（ms）；
   - 在真实 `black-forest-labs/FLUX.1-dev` 上输出锚点图与三维姿态+改光编辑后的真实扩散生成图，供计算真实 LPIPS / ArcFace ID / FID。
