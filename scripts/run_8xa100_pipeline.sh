#!/usr/bin/env bash
# VCA-Forcing v2.0 Verification & 8xA100 Real-Backbone Evaluation Pipeline
# - Always runs the mathematical & adversarial theorem test suite + Blender AOV setup.
# - When CUDA GPUs + HuggingFace weights are detected (or `--real-models` is passed),
#   launches `scripts/eval_real_8xa100.py` across Qwen2.5-VL-7B (GPUs 0..3) and FLUX.1-dev (GPUs 4..7).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

echo "[1/3] Running Adversarial Theorem 1 (1,000 Real-RoPE Counterexamples) & Joint White-Noise Suite..."
python3 "${REPO_ROOT}/tests/test_vca_forcing_v1.py"

echo "[2/3] Exporting Blender 4.x Multilayer EXR AOV Pass Script for Video-Coder Apptainer..."
python3 - << 'EOF'
from pathlib import Path
from vca_forcing.sandbox_3d import generate_blender_bpy_aov_script
out = Path("benchmarks/blender_pedt_aov_setup.py")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(generate_blender_bpy_aov_script("/tmp/pedt_aov_frame.exr"), encoding="utf-8")
print("Saved Blender 4.x AOV setup script ->", out)
EOF

if [[ "${1:-}" == "--real-models" ]]; then
  echo "[3/3] Launching 8xA100 Real-Backbone Benchmark (Qwen2.5-VL-7B + FLUX.1-dev)..."
  shift
  python3 "${REPO_ROOT}/scripts/eval_real_8xa100.py" "$@"
else
  echo "[3/3] Mathematical & operator verification complete. Pass '--real-models' on your 8xA100 node to run live Qwen2.5-VL + FLUX.1-dev benchmarks."
fi
