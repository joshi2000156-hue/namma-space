# Namma Space 🌐🏢
**End-to-End 3D Indoor Reconstruction (Split-Screen RGB-D SLAM), Free-Roaming Web Viewer, Spatial POI Search & Obstacle-Aware Navigation Engine**  
*Built for Techfest 2026-27 (IIT Bombay) — Round 1: 3D Reconstruction & Roaming*

---

## 📋 Round 1 Competition Deliverables Checklist

| Round 1 Deliverable | Location in Repository | Description |
| :--- | :--- | :--- |
| **1. Technical Abstract PDF (Max 5 Pages)** | [`docs/Technical_Abstract_and_SOP.pdf`](docs/Technical_Abstract_and_SOP.pdf) & [`docs/Technical_Abstract_and_SOP.md`](docs/Technical_Abstract_and_SOP.md) | System architecture, Gravity-Aligned `MiDaS_small` + KLT Optical Flow RGB-D SLAM pipeline design, 4-Stage Capture SOP, and technical approach. |
| **2. Proof of Concept & Web Viewer Link** | [`docs/Proof_of_Concept_and_Web_Viewer_Link.pdf`](docs/Proof_of_Concept_and_Web_Viewer_Link.pdf) & [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) | Working WebGL 3D Viewer link allowing 60 FPS free-roaming (`WASD` + Mouse Look + Orbit + Touch D-Pad) and 1-click loading of the `test/` scan. |
| **3. Code Repository & `test/` Sample Data** | [`pipeline/reconstruct.py`](pipeline/reconstruct.py), [`pipeline/server.py`](pipeline/server.py), [`test/`](test/) | Complete setup instructions + sample indoor video (`test/sample_home_walkthrough.mp4`) and reconstructed `.PLY` / `.JSON` outputs inside `test/`. |

---

## ✨ Key Capabilities

1. **Split-Screen Live RGB-D SLAM (`SLAM | map + trajectory` + `ego` Camera) (`src/liveScanner.js` & `pipeline/server.py`):**
   - **Top Viewport (`SLAM | map + trajectory`):** Real-time Three.js 3D SLAM viewport rendering up to **450,000 crisp 3D colored map points**, a **White 3D Wireframe Camera Frustum Pyramid + Pink Optical Center Dot**, and a **Cyan 3D Camera Trajectory Line** (`m travelled`).
   - **Bottom Viewport (`ego`):** Live camera stream (or recorded video playback) with real-time KLT optical-flow visual odometry + `DeviceOrientation` pose tracking.
   - **Hold-to-Densify Progressive Refinement:** Uses Golden-Ratio Halton sub-pixel ray jittering + continuous `POST /api/slam-depth` (`MiDaS_small` + Gravity-Aligned Pinhole Floor-Wall Envelope + `YOLOv8n`) so holding the camera longer on any object or wall continuously increases 3D point density and sharpness.

2. **Automated Smartphone Video SOP Audit & CLI 3D Reconstruction (`pipeline/reconstruct.py`):**
   - Audits input videos against our **Standard Operating Procedure (SOP)** using **Variance of Laplacian** ($\text{Var}(\nabla^2 I)$) to reject motion-blurred frames and compute an **SOP Capture Health Score (0–100%)**.
   - Exports standard **ASCII `.PLY` 3D point clouds** (`reconstructed_scene.ply`), **WebGL SLAM Scene Graphs** (`slam_scene.json`), and **2D Floor Occupancy Grids** (`occupancy_grid.json`).

3. **Zero-Install Free-Roaming 3D Web Viewer & A\* Pathfinding (`src/main.js`, `src/pathfinding.js`):**
   - Fluid **First-Person Free-Roaming (`WASD` + Mouse PointerLock + `Shift` Sprint + Mobile Touch D-Pad)** with sliding wall/obstacle collision detection, plus **3D Orbit Overview**.
   - **Click-to-Tag 3D Raycast POIs**, instant search (`/`), **8-Directional A\* Floor Pathfinding** around obstacles, **Auto-Walk**, and **Live Mobile AR Camera Navigation**.

---

## 🚀 Quick Start Instructions

### Step 1: Clone & Install Dependencies

Prerequisites: **Node.js (v18+)** and **Python (3.10+)**.

```bash
# 1. Clone the repository
git clone https://github.com/<YOUR-GITHUB-USERNAME>/namma-space.git
cd namma-space

# 2. Install frontend dependencies (Three.js + Vite)
npm install

# 3. Install Python AI & Computer Vision dependencies (OpenCV, NumPy, PyTorch, MiDaS, YOLOv8)
pip install -r pipeline/requirements.txt
```

### Step 2: Reconstruct the 3D Model from Sample Data in `test/`

Run our automated SOP Audit & 3D RGB-D SLAM Reconstruction CLI on the included sample indoor video (`test/sample_home_walkthrough.mp4`):

```bash
python pipeline/reconstruct.py --input test/sample_home_walkthrough.mp4 --output test/reconstructed_output
```

- Or run on your own recorded home/room smartphone video (`.mp4`, `.mov`, `.webm`):
  ```bash
  python pipeline/reconstruct.py --input path/to/your_room_video.mp4 --output test/reconstructed_output
  ```
- **Generated Outputs inside `test/reconstructed_output/`:**
  - `reconstructed_scene.ply` / `sample_reconstructed_room.ply` — Standard 3D colored point cloud (`56,681` points) loadable in the Web Viewer, MeshLab, or Blender.
  - `slam_scene.json` — Complete 3D SLAM Map + Trajectory + YOLOv8 3D POIs scene graph.
  - `occupancy_grid.json` — 0.25m 2D walkable floor occupancy grid.
  - `sop_reconstruction_report.json` — Quantitative SOP sharpness & trajectory audit report.

### Step 3: Launch the Interactive Free-Roaming 3D Web Viewer

```bash
npm run dev
```

*(Note: `npm run dev` automatically starts both the **Vite 3D Web Viewer** at **`http://localhost:5173`** and the **Python `MiDaS + YOLOv8` SLAM Backend** at **`http://127.0.0.1:8000`**!)*

- Open **`http://localhost:5173`** in your browser:
  - **Free-Roam:** Press `W`/`A`/`S`/`D` or click **`🚶 First-Person Walk`** to walk through the 3D space, or drag with your mouse to orbit.
  - **Load `test/` Reconstructed Home Scan:** Click **`🎥 Video → 3D`** → **`🏠 Load Sample Home Scan (test/)`** (or click **`📂 Load .GLB/.PLY`** and select `test/reconstructed_output/reconstructed_scene.ply`).
  - **Live Split-Screen SLAM Scan:** Click **`📹 Live 3D Scan`** to open the live Split-Screen `SLAM | map + trajectory` (top) + `ego` camera (bottom) scanner.

---

## 🌐 Hosting the Web Viewer Link on GitHub Pages (Zero Config)

This repository includes an automated GitHub Actions workflow ([`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml)) and pre-bundled `public/test/` sample scan assets:
1. Push this repository to GitHub (`main` or `master` branch).
2. In your GitHub repository, go to **Settings → Pages → Build and deployment → Source** and select **GitHub Actions**.
3. GitHub Actions will automatically build and publish your live Free-Roaming 3D Web Viewer at:
   **`https://<YOUR-GITHUB-USERNAME>.github.io/<REPO-NAME>/`**

---

## 📁 Repository Structure

```text
namma-space/
├── index.html                                    # Main Web UI, Split-Screen SLAM Overlay & Modals
├── package.json                                  # Scripts (npm run dev, build, reconstruct)
├── vite.config.js                                # Vite bundler + auto-spawn Python SLAM backend
├── .github/workflows/deploy-pages.yml            # Automatic GitHub Pages Web Viewer deployment
├── src/
│   ├── main.js                                   # 3D Scene, Free-Roaming WASD Physics & Search UI
│   ├── liveScanner.js                            # Split-Screen Live RGB-D SLAM (map + trajectory + ego)
│   ├── semantic3DBuilder.js                      # Crisp GLSL 3D SLAM Point Cloud + Frustum Renderer
│   ├── indoorScene.js                            # Multi-Room 3D Digital Twin & .GLB/.PLY Loader
│   ├── pathfinding.js                            # 0.25m 2D Occupancy Grid & 8-Way A* Pathfinding
│   ├── arNavigation.js                           # Live Smartphone Camera AR Navigation Overlay
│   └── style.css                                 # Glassmorphic HUD & Split-Screen SLAM styling
├── pipeline/
│   ├── server.py                                 # Real-Time MiDaS_small + Pinhole SLAM + YOLOv8 Server
│   ├── reconstruct.py                            # CLI Video-to-3D SLAM Reconstructor & SOP Auditor
│   └── requirements.txt                          # Python dependencies (OpenCV, PyTorch, YOLOv8, MiDaS)
├── test/                                         # Required Sample Data Directory for Round 1
│   ├── sample_home_walkthrough.mp4               # Sample indoor walkthrough video for testing
│   ├── sample_capture_manifest.json              # Sample capture SOP benchmark metadata
│   ├── sample_pois.json                          # Sample spatial POI coordinates & labels
│   └── reconstructed_output/                     # Output generated by `python pipeline/reconstruct.py`
│       ├── reconstructed_scene.ply               # Reconstructed 56,681-point 3D colored point cloud
│       ├── slam_scene.json                       # Reconstructed 3D SLAM Map + Trajectory + POIs
│       ├── occupancy_grid.json                   # 2D Walkable Floor Occupancy Grid
│       └── sop_reconstruction_report.json        # Quantitative SOP Health Score Report
└── docs/
    ├── Technical_Abstract_and_SOP.pdf            # Ready-to-submit 4-Page Technical Abstract & SOP PDF
    ├── Technical_Abstract_and_SOP.md             # Markdown source for Technical Abstract & SOP
    ├── Proof_of_Concept_and_Web_Viewer_Link.pdf  # Ready-to-submit PoC & Web Viewer Link PDF
    └── Proof_of_Concept_and_Web_Viewer_Link.md   # Markdown source for PoC & Web Viewer Link
```
