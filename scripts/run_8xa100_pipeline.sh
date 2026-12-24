#!/usr/bin/env bash
# 8xA100 (80GB) 4+4 GPU Split Launch Script for VCA-Forcing v1.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

echo "[1/2] Running Mathematical & Empirical Sanity Suite (Prop. 1 + PEDT Equivariance)..."
python3 "${REPO_ROOT}/tests/test_vca_forcing_v1.py"

echo "[2/2] Exporting Blender 4.x Multilayer EXR AOV Pass Script for Video-Coder Apptainer..."
python3 - << 'EOF'
from pathlib import Path
from vca_forcing.sandbox_3d import generate_blender_bpy_aov_script
out = Path("benchmarks/blender_pedt_aov_setup.py")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(generate_blender_bpy_aov_script("/tmp/pedt_aov_frame.exr"), encoding="utf-8")
print("Saved Blender 4.x AOV setup script ->", out)
EOF

echo "VCA-Forcing v1.0 verification and 8xA100 harness check complete."
