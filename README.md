# Namma Space

Namma Space is an indoor spatial viewer and experimental monocular video-to-3D reconstruction project. The frontend uses Three.js and Vite. The Python backend uses OpenCV, PyTorch, MiDaS_small depth estimation, and YOLOv8n object detection.

## Current Round 2 implementation

- Three.js indoor scene viewer with orbit and first-person navigation modes.
- Browser camera capture and uploaded-video reconstruction workflows.
- KLT feature tracking and visual-odometry geometry.
- MiDaS_small monocular relative-depth inference.
- YOLOv8n object/furniture detection and localization.
- 3D point/voxel fusion and scene-schema validation.
- POI display/search, occupancy-grid pathfinding, and route visualization.
- HTTP health, progress, live-frame, and uploaded-scan API endpoints.

**Both neural models are enabled in this branch.** The complete backend needs more memory than Render Free's 512 MB instance provided. Deploy it on a VM with sufficient RAM (the Oracle VM described in [ORACLE_DEPLOYMENT.md](docs/ORACLE_DEPLOYMENT.md) is the intended alternative). Do not deploy the full model stack on Render Free and expect reliable initialization.

Depth note: MiDaS_small produces relative inverse depth. The pipeline maps this into an assumed range; it is not independently measured metric depth. Absolute scale can drift without external calibration.

## Repository layout

- `src/`: frontend viewer, navigation, capture, and scene-building modules.
- `pipeline/`: Python HTTP server, SLAM/reconstruction pipeline, schema validation, and Python tests.
- `tests/`: JavaScript automated tests.
- `public/test/`: development/test assets. Verify provenance before using any asset as submission evidence. The folder does not replace the mandatory unedited RAW_CAPTURE videos and capture log.
- `docs/`: architecture, deployment notes, engineering audit, and earlier technical notes.

## Requirements

- Node.js 18 or newer.
- Python 3.11 recommended.
- Linux x86_64 is the simplest target for the documented Oracle deployment. Check the server architecture with `uname -m` before installing PyTorch; ARM/Ampere instances may require different compatible wheels.

Install frontend dependencies:

```bash
npm ci
```

Install Python dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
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

## Configure a hosted backend

The frontend reads `VITE_API_BASE_URL` at build time. Set it to the HTTPS origin of the Python API, for example:

```text
VITE_API_BASE_URL=https://api.your-domain.example
```

Add that variable to the Vercel/Netlify frontend project and redeploy the frontend. The same API base is used by uploaded-video and live-camera calls. Browser camera access requires a secure context (HTTPS, or localhost for local development).

For a Linux VM deployment, follow [docs/ORACLE_DEPLOYMENT.md](docs/ORACLE_DEPLOYMENT.md). Keep the Python app behind an HTTPS reverse proxy and do not publish port 8000 directly to the internet.

## Backend API

- `GET /api/health` - server and model readiness.
- `GET /api/progress` - reconstruction progress.
- `POST /api/slam-depth` - process a live camera frame and return depth/pose/detections.
- `POST /api/finalize-surface` - finalize the live surface payload.
- `POST /api/reconstruct-scan` - reconstruct a scene from uploaded keyframes.

Before a demo, check `/api/health` and confirm both `midas_loaded` and `yolo_loaded` are `true`. A process being online is not proof that the model weights loaded.

## Tests and build

```bash
# Frontend production build
npm run build

# JavaScript pathfinding tests
node --test tests/pathfinding.test.js

# Python SLAM/schema tests
python -m unittest pipeline/test_slam.py -v
```

## Open-source credits and licensing

See [CREDITS.md](CREDITS.md). In particular, review the current Ultralytics/YOLO licensing terms and the separate terms for pretrained model weights and training datasets before commercial distribution. This project-level credit file is not legal advice or a complete SBOM.

## Round 2 capture and integrity requirements

- Record submitted walkthroughs yourselves, using your own space and phone.
- Keep the original, unedited phone videos as RAW_CAPTURE evidence.
- Do not submit public datasets, another team's footage, generated room geometry, or a prebuilt reconstruction as if it came from your scan.
- The abstract, narrated video, source code, and hosted demo must describe the same implementation and only claim features that were actually tested.
- Do not put API keys, passwords, private tokens, or server credentials in this repository.

## Round 2 submission requirements

See [docs/ROUND2_SUBMISSION_CHECKLIST.md](docs/ROUND2_SUBMISSION_CHECKLIST.md) for the mandatory Drive, LINKS.TXT, abstract PDF, raw capture, narrated video, web app, repository, and sharing checks. The official sample folder remains authoritative for exact folder/file names, all six link keys, the capture-log schema, and abstract page-by-page order; do not submit guessed placeholders. The repository's own `public/test/` assets are development/test assets and are not proof of a team-recorded capture.
