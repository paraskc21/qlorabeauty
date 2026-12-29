#!/usr/bin/env bash
set -euo pipefail
PY="$(command -v python3)"
command -v uv >/dev/null || "$PY" -m pip install --break-system-packages uv
uv pip install --python "$PY" --break-system-packages \
  transformers==5.27.1 trl==1.20.0 peft==0.22.0 \
  bitsandbytes==0.51.0 datasets==5.2.0 accelerate==1.16.0
"$PY" - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
assert torch.cuda.is_available(), "No GPU visible"
assert torch.cuda.is_bf16_supported(), "No bf16 support"
print("GPU:", torch.cuda.get_device_name(0))
print("SETUP OK")
EOF