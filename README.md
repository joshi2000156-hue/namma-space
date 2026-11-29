# Namma Space

Interactive indoor digital twin and spatial navigation platform built with **Three.js + Vite** (frontend) and **Python + OpenCV + MiDaS + YOLOv8** (reconstruction backend).

---

## 1. What Namma Space Does

- **3D Indoor Visualization & Free-Roaming**: 60 FPS WebGL viewer supporting Orbit, First-Person Walkthrough (`WASD` + mouse look + mobile touch D-pad), and 2D NavMesh Radar.
- **Live Camera SLAM & Video-to-3D Reconstruction**: Reconstructs indoor scenes from live camera feeds (`/api/slam-depth`) or uploaded walkthrough videos (`/api/reconstruct-scan`) using KLT optical flow, Essential-matrix visual odometry, affine-locked `MiDaS_small` depth, voxel fusion, and `YOLOv8n` object detection.
- **Obstacle-Aware Indoor Navigation**: 0.25 m 2D occupancy grid (`FREE`, `OCCUPIED`, `UNKNOWN`) with 8-directional A* pathfinding, line-of-sight smoothing, POI search (`/`), click-to-tag 3D POIs, and mobile AR navigation.
- **Sandbox & Sample Modes**: Includes a procedural sandbox office environment on startup and a pre-built sample reconstruction (`public/test/slam_scene.json`) that works even without a Python backend.

---

## 2. Architecture Overview

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full module dependency map, coordinate conventions (right-handed, Y-up, meters), and data flow.  
See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for GitHub Pages and production backend hosting.  
See [`docs/ROUND2_ENGINEERING_AUDIT.md`](docs/ROUND2_ENGINEERING_AUDIT.md) for the Round 2 engineering audit.

---

## 3. Installation

Prerequisites: **Node.js 18+** and **Python 3.10+**.

```bash
# Install frontend dependencies
npm ci

# Install Python AI & CV dependencies
pip install -r pipeline/requirements.txt
```

---

## 4. Running Frontend & Python Backend (Local Development)

```bash
npm run dev
```

`npm run dev` starts:
- **Vite Frontend**: `http://localhost:5173` (proxies `/api/*` to `http://127.0.0.1:8000`)
- **Python AI Backend**: `python pipeline/server.py` listening on `127.0.0.1:8000` (override with `HOST` and `PORT` env vars)

To run the Python backend standalone:
```bash
python pipeline/server.py
```

---

## 5. AI Model Configuration

On startup, `pipeline/server.py` automatically loads:
- **YOLOv8n** (`yolov8n.pt` via `ultralytics`) for object/furniture detection.
- **MiDaS_small** (via `torch.hub` `intel-isl/MiDaS`) for monocular relative inverse depth estimation.

Ensure internet access on first run so PyTorch Hub and Ultralytics can cache weights locally, or pre-populate `~/.cache/torch/hub` and `yolov8n.pt`.

---

## 6. Workflows

- **Live Scan**: Click **📡 Live Guided Scan** in the top bar, grant camera permission, move slowly around the room, then click finish to validate and render the 3D map.
- **Upload Video**: Click **🎥 Video → 3D**, select an `.mp4`, `.mov`, or `.webm` walkthrough video, monitor progress, and inspect the reconstructed 3D scene.
- **Load Sample Environment**: Click **🎥 Video → 3D** → **🧪 Load Sample Scan** to load the validated pre-built sample (`public/test/slam_scene.json`).
- **Navigation**: Click any POI in the left sidebar (or search with `/`) to compute an A* route, view distance, or teleport/walk to the destination.

---

## 7. CLI Reconstruction

```bash
npm run reconstruct
# or:
python pipeline/reconstruct.py --input public/test/sample_home_walkthrough.mp4 --output public/test/reconstructed_output
```

---

## 8. Running Tests

```bash
# Navigation & Scene Schema tests (Node built-in test runner)
node --test tests/pathfinding.test.js

# Python SLAM & Schema tests
python -m unittest pipeline/test_slam.py -v

# Production build check
npm run build
```

---

## 9. Deployment

- **Frontend (GitHub Pages)**: Configured in [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) with `actions/configure-pages@v5` (`enablement: true`).
- **Backend**: GitHub Pages serves static assets only and cannot execute `pipeline/server.py`. To enable live/video reconstruction in production, host `pipeline/server.py` separately over HTTPS and build the frontend with `VITE_API_BASE_URL=https://your-backend-host`. Without a hosted backend, the deployed site supports the sandbox environment, `.GLB`/`.PLY` import, and **Load Sample Scan**.

---

## 10. Known Technical Limitations

1. **Relative Depth (Not Independently Metric)**: `MiDaS_small` produces relative inverse depth mapped to an assumed near/far range (`depth_confidence: "relative_assumed"`). Absolute meter scale is an estimate unless calibrated against known scene dimensions.
2. **Monocular Scale Drift**: Visual odometry from a single RGB camera can accumulate scale drift over long trajectories or pure-rotation segments.
3. **Static Hosting**: GitHub Pages cannot run Python; live camera SLAM and video-to-3D require a running Python backend.
