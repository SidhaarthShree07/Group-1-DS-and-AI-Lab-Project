#!/usr/bin/env bash
# ContextGuard job API on the same GPU VM as the model endpoint (M6). Run it after scripts/setup_vm.sh, as a user with sudo.
# Author: Sidhaarth Shree
#
# Usage:  bash setup_api_vm.sh <front end address> [install folder, default ~/contextguard] [API port, default 8000]
#   <front end address>  where the web app is served from, e.g. https://contextguard.vercel.app (no trailing slash).
#                        The browser may only call the job API from this address (CORS).
# Needs:  setup_vm.sh already ran (the folder holds env/, repo/ and model.env, and contextguard-model is running).
#
# Result: the job API as a systemd service "contextguard-api" (starts at boot, restarts if it stops) listening on
# 127.0.0.1 only, one access code for the person running the demo (printed once; only its hash is stored), and an
# HTTPS address through a Cloudflare quick tunnel (service "contextguard-tunnel"), which is what the web app calls.
# A quick tunnel needs no domain and no open port, but its address changes whenever the tunnel service restarts; after a
# restart read the new one with the command at the end and update VITE_API_URL on Vercel. For a fixed address use a
# named tunnel or a reverse proxy with your own domain.
set -euo pipefail
ORIGIN=${1:?usage: setup_api_vm.sh <front end address, e.g. https://name.vercel.app> [folder] [port]}
DIR=${2:-$HOME/contextguard}
PORT=${3:-8000}
ORIGIN=${ORIGIN%/}
cd "$DIR"
[ -f model.env ] || { echo "$DIR/model.env is missing: run setup_vm.sh first."; exit 1; }
export PATH="$HOME/.local/bin:$PATH"

# 1. the repository at its latest version, and the job API's packages
# (if the job API files were copied into repo/ by hand, they are used as they are and nothing is pulled)
[ -f repo/app/api/main.py ] || git -C repo pull -q --ff-only
[ -f repo/app/api/main.py ] || { echo "repo/app/api/main.py is missing: copy the job API files into repo/ or merge them into main first."; exit 1; }
uv pip install --python env/bin/python -q -r repo/app/api/requirements.txt

# 2. settings: the model endpoint is on this machine; the token is the one setup_vm.sh made
umask 077
MODEL_PORT=$(grep '^CG_PORT=' model.env | cut -d= -f2)
MODEL_TOKEN=$(grep '^CG_API_TOKEN=' model.env | cut -d= -f2)
mkdir -p jobs
if [ ! -f access.txt ]; then
  # the API is open to anyone when it has no access codes, so the file never stays empty
  env/bin/python repo/app/api/make_code.py demo --file access.txt
fi
cat > api.env <<E
CG_MODEL_URL=http://127.0.0.1:$MODEL_PORT
CG_MODEL_TOKEN=$MODEL_TOKEN
CG_STAGES=real
CG_JOBS_DIR=$DIR/jobs
CG_ALLOWED_ORIGINS=$ORIGIN
CG_ACCESS_FILE=$DIR/access.txt
CG_MAX_ACTIVE=2
CG_JOB_MAX_S=3600
E
chmod 600 api.env access.txt

# 3. the job API as a service
sudo tee /etc/systemd/system/contextguard-api.service > /dev/null <<E
[Unit]
Description=ContextGuard job API
After=network-online.target contextguard-model.service

[Service]
User=$USER
WorkingDirectory=$DIR/repo
EnvironmentFile=$DIR/api.env
ExecStart=$DIR/env/bin/python -m uvicorn app.api.main:app --host 127.0.0.1 --port $PORT --workers 1
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
E

# 4. HTTPS: a Cloudflare quick tunnel to the job API
if ! command -v cloudflared > /dev/null; then
  ARCH=$(dpkg --print-architecture)
  curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$ARCH.deb" -o /tmp/cloudflared.deb
  sudo dpkg -i /tmp/cloudflared.deb > /dev/null
fi
sudo tee /etc/systemd/system/contextguard-tunnel.service > /dev/null <<E
[Unit]
Description=HTTPS tunnel to the ContextGuard job API
After=network-online.target contextguard-api.service

[Service]
User=$USER
ExecStart=$(command -v cloudflared) tunnel --no-autoupdate --url http://127.0.0.1:$PORT
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
E
sudo systemctl daemon-reload
sudo systemctl enable --now contextguard-api contextguard-tunnel

for i in $(seq 1 30); do curl -s "http://127.0.0.1:$PORT/health" | grep -q status && break; sleep 2; done
echo "Local health check:"; curl -s "http://127.0.0.1:$PORT/health"; echo
URL=""
for i in $(seq 1 30); do
  URL=$(journalctl -u contextguard-tunnel --no-pager 2>/dev/null | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1 || true)
  [ -n "$URL" ] && break; sleep 2
done
echo
echo "Job API address (set it as VITE_API_URL on Vercel): ${URL:-not found yet, run the command below}"
echo "Read it again any time:  journalctl -u contextguard-tunnel --no-pager | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1"
echo "Logs: journalctl -u contextguard-api -f    More access codes: env/bin/python repo/app/api/make_code.py <name> --file access.txt"
