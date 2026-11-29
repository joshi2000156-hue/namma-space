# Namma Space — Deployment Architecture

## Overview

Namma Space has two independent components:

| Component | Technology | Static? |
|---|---|---|
| **Frontend** (3D viewer, navigation, UI) | Vite + Three.js → `dist/` | ✅ Yes — deployable to GitHub Pages |
| **Backend** (SLAM, MiDaS, YOLO) | Python 3.11+ server | ❌ No — requires a compute server |

---

## Local Development

### Prerequisites

- Node.js 20+
- Python 3.11+
- pip

### 1. Install frontend dependencies

```bash
npm ci
```

### 2. Install Python dependencies

```bash
pip install -r pipeline/requirements.txt
```

> [!IMPORTANT]
> `torch` download is ~1 GB. Use a virtual environment.

### 3. Start the development server

The Vite dev server **automatically starts the Python backend** on port 8000:

```bash
npm run dev
```

Vite proxies `/api/*` → `http://127.0.0.1:8000`. Open http://localhost:5173.

### 4. Run only the Python backend (optional)

```bash
python pipeline/server.py
```

> [!NOTE]
> MiDaS model downloads ~100 MB on first run from PyTorch Hub.

---

## Production Deployment

### Frontend — GitHub Pages

The GitHub Actions workflow (`.github/workflows/deploy-pages.yml`) builds and deploys the static frontend.

**Setup required:**
1. Go to your GitHub repository → Settings → Pages
2. Set Source to **GitHub Actions**
3. Push to `main` — the workflow runs automatically

The site deploys to: `https://<username>.github.io/<repo-name>/`

> [!IMPORTANT]
> The deployed frontend **cannot contact the Python backend** unless you separately host the backend with a public HTTPS URL.

### Backend — Separate Hosting Required

The Python server must be hosted on a machine with:
- Public IP or domain
- HTTPS (required for camera API in browsers)
- Sufficient CPU/RAM for PyTorch inference

**Options:**

| Provider | Notes |
|---|---|
| Google Cloud Run | Free tier, auto-scales, easy HTTPS |
| Railway.app | Simple deployment, supports Python |
| Render.com | Free tier available |
| Any VM (Hetzner, DigitalOcean) | Manual HTTPS via nginx + Let's Encrypt |

### Backend Configuration for Production

Set environment variables:

```bash
HOST=0.0.0.0        # Listen on all interfaces (not just localhost)
PORT=8000           # Or any port your host supports
```

```bash
python pipeline/server.py
```

CORS is set to `*` in `server.py` — restrict to your GitHub Pages domain in production:

```python
self.send_header("Access-Control-Allow-Origin", "https://yourusername.github.io")
```

### Frontend Configuration for Production

Set the `VITE_API_BASE_URL` environment variable before building:

```bash
VITE_API_BASE_URL=https://your-backend-url.example.com npm run build
```

Or in a `.env.production` file (do not commit secrets):

```
VITE_API_BASE_URL=https://your-backend-url.example.com
```

---

## Static-Only Mode (No Backend)

When the backend is unavailable:

- **Sample scan**: Loads `public/test/slam_scene.json` directly — no backend needed ✅
- **Import 3D Model** (.GLB/.PLY): Works locally without backend ✅
- **Live scan**: Requires backend — shows clear "Backend unavailable" message
- **Video → 3D**: Requires backend — falls back to in-browser visual odometry only

> [!WARNING]
> The in-browser fallback produces lower-quality reconstruction than the Python backend (no MiDaS depth, no YOLO detection).

---

## Architecture Diagram

```
LOCAL DEVELOPMENT
┌─────────────────────┐    proxy /api/*    ┌──────────────────────────┐
│  Vite Dev Server    │ ─────────────────► │  Python Backend          │
│  http://localhost   │                    │  http://127.0.0.1:8000   │
│  :5173              │                    │  MiDaS + YOLO + SLAM     │
└─────────────────────┘                    └──────────────────────────┘

PRODUCTION
┌─────────────────────┐  VITE_API_BASE_URL  ┌──────────────────────────┐
│  GitHub Pages       │ ────────────────►   │  Backend Host            │
│  static dist/       │  (must be HTTPS)    │  https://your-api.com    │
│  (frontend only)    │                     │  PORT=8000 HOST=0.0.0.0  │
└─────────────────────┘                     └──────────────────────────┘
```

---

## Technical Limitations

1. **Depth is relative, not independently metric.** MiDaS outputs relative inverse depth mapped to an assumed near/far range (0.68–4.6m). Do not claim centimeter accuracy.
2. **Scale drift.** Monocular SLAM accumulates translation error. Longer trajectories drift more.
3. **GitHub Pages Python backend.** GitHub Pages serves static files only. It cannot execute Python.
4. **Camera permission.** Live scanning requires HTTPS in production (browsers block camera on HTTP).
5. **Model download.** First Python backend start downloads ~100 MB MiDaS model from PyTorch Hub.
