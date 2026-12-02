#!/usr/bin/env bash
# One-shot environment setup for a fresh Runpod PyTorch pod.
# The pod has no persistent volume, so this is re-run on every new pod.
set -euo pipefail

# The Runpod image already sets HF_HOME=/workspace/.cache/huggingface/.
mkdir -p /workspace/recurrence

# System Python is PEP 668-managed, so use a venv that still sees the
# image's CUDA build of torch, and stop pip from swapping torch out.
VENV=/workspace/venv
[ -d "$VENV" ] || python3 -m venv --system-site-packages "$VENV"
TORCH_VER=$("$VENV/bin/python" -c 'import torch; print(torch.__version__.split("+")[0])')
echo "torch==${TORCH_VER}" > /tmp/constraints.txt

"$VENV/bin/pip" install -q -c /tmp/constraints.txt \
  transformers==5.22.1 accelerate nnsight transformer_lens datasets \
  einops matplotlib pandas tqdm huggingface_hub \
  "git+https://github.com/anthropics/jacobian-lens@581d398613e5602a5af361e1c34d3a92ea82ba8e"

# Persist env for later non-interactive ssh sessions.
grep -q "$VENV/bin" /etc/rp_environment || echo "export PATH=$VENV/bin:\$PATH" >> /etc/rp_environment

"$VENV/bin/python" - <<'EOF'
import torch, transformers, nnsight, transformer_lens, jlens
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("nnsight", nnsight.__version__)
print("transformer_lens", getattr(transformer_lens, "__version__", "ok"))
print("jlens", getattr(jlens, "__version__", "ok"))
EOF
