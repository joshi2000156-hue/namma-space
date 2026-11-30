# Namma Space

Namma Space is a web-based indoor spatial viewer and experimental monocular video-to-3D reconstruction project. The frontend uses Three.js and Vite. The optional Python backend uses OpenCV and PyTorch with MiDaS_small depth estimation.

## Current Round 2 branch status

- The web viewer and navigation code are in this repository.
- The Python API exposes health, progress, live-frame, and video-reconstruction endpoints.
- The reconstruction pipeline uses KLT feature tracking, visual-odometry geometry, relative monocular depth, and 3D point/voxel fusion.
- **YOLO object detection is disabled in this deployment branch** to reduce memory use on Render's 512 MB free instance. Detection fields may therefore be empty.
- **Hosted MiDaS readiness must be checked before claiming live reconstruction works.** Visit `/api/health`; live depth reconstruction should only be demonstrated when `midas_loaded` is `true` and an actual team-recorded capture has been processed successfully.

Do not describe relative MiDaS depth as independently measured metric depth. The code maps relative inverse depth into an assumed distance range; absolute scale can drift without external calibration.

## Features in the codebase

- Three.js indoor scene viewer with orbit and first-person navigation modes.
- Point-cloud / PLY scene viewing and scene import workflows.
- POI display and search, occupancy-grid pathfinding, and route visualization.
- Browser camera capture and uploaded-video reconstruction workflows that call the Python backend.
- A Python pipeline for feature tracking, pose estimation, MiDaS depth inference, scene fusion, and scene-schema validation.

Availability of backend-dependent features depends on the backend health status and available memory. A locally working workflow does not prove that the hosted instance can run the same model.

## Repository layout

- `src/`: frontend viewer, navigation, capture, and scene-building modules.
- `pipeline/`: Python HTTP server, SLAM/reconstruction pipeline, schema validation, and Python tests.
- `tests/`: JavaScript automated tests.
- `public/test/`: development/test assets. Use these as Round 2 evidence only if the team can verify that the source capture was recorded by the team. They do not replace the mandatory unedited RAW_CAPTURE videos and capture log.
- `docs/`: architecture, deployment notes, engineering audit, and earlier technical notes.

## Requirements

- Node.js 18 or newer.
- Python 3.11 recommended (the hosted Render service is configured for Python 3.11.11).

Install frontend dependencies:

```bash
npm ci
```

Install Python backend dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
pip install -r pipeline/requirements.txt
```

## Run locally

Run the backend and frontend in **separate terminals**.

Terminal 1 - Python backend:

```bash
python pipeline/server.py
```

By default the backend listens on `http://127.0.0.1:8000`. The `HOST` and `PORT` environment variables can override the bind address and port.

Terminal 2 - Vite frontend:

```bash
npm run dev
```

Vite serves the frontend at the local URL printed in the terminal. The `dev` script starts Vite only; it does not start the Python process.

## Tests and build

```bash
# Frontend production build
npm run build

# JavaScript pathfinding tests
node --test tests/pathfinding.test.js

# Python SLAM/schema tests
python -m unittest pipeline/test_slam.py -v
```

## Backend API

- `GET /api/health` - server and model readiness.
- `GET /api/progress` - reconstruction progress.
- `POST /api/slam-depth` - process a live camera frame.
- `POST /api/reconstruct-scan` - reconstruct a scene from uploaded keyframes.

Check `/api/health` before a demo. A response with `midas_loaded: false` means depth-based reconstruction is not ready on that instance.

## Deployment notes

The frontend is static and can be hosted on Vercel, Netlify, or GitHub Pages. The Python backend must be hosted separately; static hosting does not execute Python. The current Render free instance has a 512 MB RAM limit, so it may be unable to load MiDaS even with YOLO disabled. Do not claim the hosted reconstruction path is operational until a full test on the deployed URL succeeds.

## Open-source credits

See [CREDITS.md](CREDITS.md) for the main libraries, upstream projects, license identifiers, and model-weight cautions.

## Round 2 capture and integrity requirements

- Record the submitted room walkthroughs yourselves, using your own space and phone.
- Keep the original, unedited phone videos as RAW_CAPTURE evidence.
- Do not submit public datasets, another team's footage, generated room geometry, or a prebuilt reconstruction as if it came from your scan.
- The abstract, narrated video, source code, and hosted demo must describe the same implementation and only claim features that were actually tested.
- Do not put API keys, passwords, or private tokens in this repository.
