#!/usr/bin/env bash
# ContextGuard model endpoint on a fresh cloud GPU VM (M6). Run once, as a user with sudo, on Ubuntu 22.04 or 24.04.
# Author: Aaradhya (Group 1, DSAI Lab, IIT Madras BS Degree)
#
# Needs: an NVIDIA GPU with at least 24 GB (L4, A10G, A5000, RTX 4090 ...), its driver installed (CUDA 13: driver 580 or
# newer; most "GPU / deep learning" VM images have it), and about 60 GB of disk.
# Usage:  bash setup_vm.sh [install folder, default ~/contextguard] [port, default 8601]
# Result: the repo, a Python environment with the pinned versions, the model, a private env file with a new token, and
# a systemd service "contextguard-model" that starts at boot and restarts if it stops. It listens on 127.0.0.1 only.
set -euo pipefail
DIR=${1:-$HOME/contextguard}
PORT=${2:-8601}
REPO=https://github.com/SidhaarthShree07/Group-1-DS-and-AI-Lab-Project.git
MODEL=Shree-007/contextguard-gemma-4-e4b-blend

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || { echo "No NVIDIA GPU or driver found."; exit 1; }
sudo apt-get update -qq && sudo apt-get install -y -qq git curl python3-venv > /dev/null
mkdir -p "$DIR" && cd "$DIR"

# Python 3.12 with uv (no system Python changes)
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d env ] || uv venv --python 3.12 env
uv pip install --python env/bin/python -q torch==2.14.1 transformers==5.20.1 accelerate==1.15.0 pandas==3.0.6 \
    numpy==2.5.4 scikit-learn==1.9.1 pyyaml==6.0.3 peft fastapi uvicorn httpx pytest huggingface_hub

if [ -d repo ]; then git -C repo pull -q --ff-only; else git clone -q "$REPO" repo; fi   # re-running the script updates the code
[ -f repo/src/service/model_server.py ] || { echo "repo/src/service/model_server.py is missing: merge the model-serving branch first, or copy the file into $DIR/repo."; exit 1; }
env/bin/hf download "$MODEL" --local-dir model > /dev/null   # public, about 15 GB
env/bin/python -c "import torch, transformers; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__)"

# settings, readable only by this user; the token is new and never leaves this file unless you send it
umask 077
if [ ! -f model.env ]; then
  cat > model.env <<E
CG_PYTHON=$DIR/env/bin/python
CG_MODEL_PATH=$DIR/model
CG_MODEL_NAME=contextguard-gemma-4-e4b-blend
CG_API_TOKEN=$(env/bin/python -c "import secrets; print(secrets.token_urlsafe(32))")
CG_PORT=$PORT
CUDA_VISIBLE_DEVICES=0
CG_MEMORY_FRACTION=0.9
CG_LOG=$DIR/model_server.log
E
fi
chmod 600 model.env

sudo tee /etc/systemd/system/contextguard-model.service > /dev/null <<E
[Unit]
Description=ContextGuard model endpoint
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$DIR/repo
EnvironmentFile=$DIR/model.env
ExecStart=$DIR/env/bin/python -m uvicorn src.service.model_server:app --host 127.0.0.1 --port $PORT --workers 1
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
E
sudo systemctl daemon-reload
sudo systemctl enable --now contextguard-model
for i in $(seq 1 60); do curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break; sleep 5; done
curl -s "http://127.0.0.1:$PORT/health"; echo
echo "Done. Logs: journalctl -u contextguard-model -f    Token: grep CG_API_TOKEN $DIR/model.env"
