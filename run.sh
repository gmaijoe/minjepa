#!/bin/bash
# Run minjepa.py on the Jetson's GPU (NVIDIA's JetPack 6 PyTorch needs cuDSS 0.x on the library path).
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.10/site-packages/nvidia/cu12/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
exec .venv/bin/python -u minjepa.py "$@"
