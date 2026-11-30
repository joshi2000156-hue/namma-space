# Oracle VM Backend Deployment (Full Namma Space Features)

This guide deploys the Python backend from the Round 2 branch with **both MiDaS_small and YOLOv8n enabled**. It is intended for a Linux VM your team is authorized to use. Do not put SSH keys, passwords, cloud API keys, or tokens in this repository or send them in chat.

## 1. Verify the VM before installing

Connect to the VM using the server owner's approved SSH method, then run:

```bash
uname -m
nproc
free -h
df -h
python3.11 --version
```

- The documented PyTorch CPU setup below targets Linux `x86_64`.
- If `uname -m` reports `aarch64` (for example, an Ampere-based VM), pause and select PyTorch/TorchVision wheels that explicitly support that architecture before installing. Do not install x86_64 wheels on ARM.
- For both neural models, use a VM with several GB of available RAM. **4 GB RAM is a starting recommendation, not a guarantee**; loading-time peak memory depends on package versions, weights, and the VM. More RAM is safer. Keep swap available as an emergency buffer, but swap is not a substitute for RAM.
- CPU-only inference is supported by the server code when CUDA is unavailable. It will be slower than a suitable GPU.

## 2. Clone the Round 2 branch

Choose a deployment directory, for example `/opt/namma-space`:

```bash
sudo mkdir -p /opt/namma-space
sudo chown "$USER":"$USER" /opt/namma-space
git clone --branch deploy/submission-netlify --single-branch \
  https://github.com/joshi2000156-hue/namma-space.git /opt/namma-space
cd /opt/namma-space
```

To update an existing checkout later:

```bash
git fetch origin
git checkout deploy/submission-netlify
git pull --ff-only origin deploy/submission-netlify
```

## 3. Install system and Python dependencies (Ubuntu example)

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip \
  git libgl1 libglib2.0-0
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For an x86_64 CPU VM, install CPU PyTorch wheels first, then the project dependencies:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r pipeline/requirements.txt
```

If the PyTorch CPU index does not provide a compatible wheel for the VM's architecture/Python version, stop and choose the matching official wheel. Do not remove or downgrade packages arbitrarily.

The first model startup downloads weights/repositories through PyTorch Hub and Ultralytics. Allow outbound HTTPS access to the upstream model hosts. Model caches are stored under the service user's home directory; keep that directory persistent between restarts.

## 4. Configure the backend

The Python server supports these environment variables:

| Variable | Example | Purpose |
|---|---|---|
| `HOST` | `127.0.0.1` | Bind address. Use localhost behind a reverse proxy. |
| `PORT` | `8000` | Local backend port. |
| `CORS_ALLOW_ORIGIN` | `https://your-frontend.example` | Exact HTTPS origin of the hosted Vite frontend. |

Run a local smoke test:

```bash
HOST=127.0.0.1 PORT=8000 CORS_ALLOW_ORIGIN=https://your-frontend.example \
  .venv/bin/python pipeline/server.py
```

In another terminal on the VM:

```bash
curl -sS http://127.0.0.1:8000/api/health
```

Wait until model initialization completes. For the full stack, the success response should report:

```json
{
  "status": "online",
  "models_loading": false,
  "midas_loaded": true,
  "yolo_loaded": true
}
```

If either model is false, inspect the startup traceback and memory metrics. Do not announce the full hosted pipeline as operational until both are true and a team-recorded scan has been tested end to end.

## 5. Keep the backend running with systemd

Create `/etc/systemd/system/namma-space.service` (adjust `User` if the VM login is not `ubuntu`):

```ini
[Unit]
Description=Namma Space Python Reconstruction API
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/opt/namma-space
Environment=HOST=127.0.0.1
Environment=PORT=8000
Environment=CORS_ALLOW_ORIGIN=https://your-frontend.example
ExecStart=/opt/namma-space/.venv/bin/python /opt/namma-space/pipeline/server.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now namma-space
sudo systemctl status namma-space
sudo journalctl -u namma-space -f
```

## 6. Put HTTPS in front of the API

The browser frontend is hosted on HTTPS, so the API should also be HTTPS. Set an A record such as `api.your-domain.example` to the VM's public IP, then configure a reverse proxy with a valid TLS certificate. Example Caddy site:

```caddy
api.your-domain.example {
    reverse_proxy 127.0.0.1:8000
}
```

For Oracle Cloud Infrastructure networking, allow inbound TCP 80 and 443 (and SSH only from the administrator's IP) in the VM's network security group/security list and host firewall. Keep TCP 8000 private; do not expose it directly to the public internet. Configure DNS and TLS before using the API from the public frontend.

The backend endpoints do not implement user authentication. Treat the API as a public service once exposed: do not send private data to it, monitor usage, and add appropriate access controls/rate limits before any wider production use. CORS is a browser policy, not authentication.

## 7. Connect the hosted frontend

In the Vercel/Netlify frontend project's build environment, set:

```text
VITE_API_BASE_URL=https://api.your-domain.example
```

Then trigger a new frontend deployment. Both the uploaded-video workflow and live-camera workflow read this Vite build variable. Camera access requires the web app to be served from HTTPS (localhost is allowed for local development).

## 8. End-to-end verification checklist

1. `https://api.your-domain.example/api/health` returns JSON with both `midas_loaded` and `yolo_loaded` true.
2. The frontend loads over HTTPS and camera permission is granted by the browser.
3. Test a short walkthrough video recorded by your own team.
4. Confirm the backend progress endpoint completes and the frontend renders the returned 3D scene.
5. Test one live-camera scan if that workflow is part of the narrated demo.
6. Check `sudo journalctl -u namma-space --since "10 minutes ago"` and VM memory metrics for crashes or out-of-memory events.

## 9. Important deployment notes

- The full MiDaS + YOLO backend previously exceeded Render Free's 512 MB memory cap. This is why the team is moving the full stack to a VM with adequate memory.
- The code includes the nested PyTorch Hub trust/validation handling for the EfficientNet dependency used by MiDaS_small and supports HTTP `HEAD` health probes.
- The model health endpoint indicates initialization only. It does not prove reconstruction quality; test with your own captured room video.
- Never commit private server addresses if the owner considers them sensitive, and never commit secrets or cloud credentials.
