# Namma Space: End-to-End 3D Indoor Reconstruction, Split-Screen RGB-D SLAM & Free-Roaming Web Engine
**Techfest 2026-27 (IIT Bombay) — Round 1 Technical Abstract & Standard Operating Procedure (SOP)**

---

## 1. Executive Summary & System Architecture

**Namma Space** is an end-to-end spatial computing and 3D indoor reconstruction platform that converts standard monocular smartphone video or live camera streams of any home or indoor environment into an interactive, free-roaming 3D Web Digital Twin with spatial Point-of-Interest (POI) search, obstacle-aware A\* floor pathfinding, and live Augmented Reality (AR) navigation.

```text
┌───────────────────────────────────────────────────────────────────────────────────┐
│ 1. DATA CAPTURE & AUTOMATED SOP AUDIT (pipeline/reconstruct.py & liveScanner.js)  │
│  • Smartphone Camera / Video (1080p @ 30-60 FPS, AE/AF Locked, Level Horizon)     │
│  • Automated Blur Rejection: Variance of Laplacian Var(∇²I) >= 45.0               │
│  • KLT Pyramidal Optical Flow + DeviceOrientation IMU Pose Tracking               │
└─────────────────────────────────────────┬─────────────────────────────────────────┘
                                          ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│ 2. GRAVITY-ALIGNED RGB-D SLAM & 3D SEMANTIC LOCALIZATION (pipeline/server.py)     │
│  • Pinhole Floor-Wall Geometry Envelope (Flat Floor Y=0, Vertical 90° Walls)      │
│  • PyTorch MiDaS_small Monocular Depth with Row-Median Ramp Subtraction           │
│  • Sub-Pixel Golden-Ratio Halton Jittered 3D Point Accumulation (Up to 450k pts)  │
│  • Pre-trained YOLOv8n 3D Object & Obstacle Localization (Sofas, Desks, Chairs)   │
└─────────────────────────────────────────┬─────────────────────────────────────────┘
                                          ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│ 3. ZERO-INSTALL WEBGL 3D VIEWER & FREE-ROAMING ENGINE (src/main.js & Three.js)    │
│  • Split-Screen Live SLAM View: Top ("SLAM | map + trajectory") + Bottom ("ego")  │
│  • Crisp GLSL Micro-Splat Point Shader (2.0px - 6.2px) + Exportable .PLY Models   │
│  • First-Person Free-Roaming (WASD + Mouse Look + Touch D-Pad + Wall Collision)   │
│  • 0.25m 2D Floor Occupancy Grid + 8-Way A* Pathfinding + Live Camera AR Overlay  │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Standard Operating Procedure (SOP) for Indoor Data Collection

To ensure repeatable, distortion-free 3D reconstruction of any room or home using an ordinary smartphone camera without specialized LiDAR hardware, participants follow our **4-Stage Capture SOP**:

### 2.1 Camera Preparation & Hardware Settings
1. **Lens & Resolution:** Set the smartphone camera to **1080p at 30 or 60 FPS** using the standard wide (`1x`) or ultra-wide (`0.5x`) lens.
2. **Exposure & Focus Lock (AE/AF Lock):** Long-press on a mid-tone wall/floor junction before recording to lock Auto-Exposure and Auto-Focus, preventing brightness flicker across adjacent frames.
3. **Posture & Pitch Angle:** Hold the smartphone at chest/eye height ($H_{\text{cam}} \approx 1.32\text{m}$) pitched slightly downward ($\approx -4^\circ\text{ to }-6^\circ$) so both the floor-wall baseboard boundary and foreground furniture remain within the vertical field-of-view ($\text{VFOV} = 48^\circ$).

### 2.2 Scanning Trajectory & Hold-to-Densify Protocol
1. **Slow Perimeter Translation + Pan:** Walk slowly along the room perimeter ($\approx 0.35\text{ m/s}$) while panning smoothly (< $15^\circ/\text{s}$).
2. **Hold-to-Densify on High-Detail Furniture:** Our Split-Screen SLAM engine uses **Golden-Ratio Halton sub-pixel ray jittering** ($\Delta u, \Delta v \in [-0.45, +0.45]\text{ px}$) on every frame pass. Holding the camera steady for 2–4 seconds on any object (desk, sofa, chair, bookshelf) continuously packs additional calibrated RGB-D points into that region (`60,000 -> 200,000 -> 380,000+ map points`), progressively sharpening geometric fidelity.
3. **Doorway & Multi-Room Transitions:** Avoid rapid stationary spinning (pure rotation provides zero stereo baseline). Move through doorways along a gentle arc while keeping doorframe edges visible.

### 2.3 Automated Pre-Flight SOP Verification (`pipeline/reconstruct.py`)
Every frame extracted from an input video is audited automatically before 3D back-projection:
- **Motion-Blur Rejection:** We compute the **Variance of the Laplacian** $\sigma_L^2 = \text{Var}(\nabla^2 I_{\text{gray}})$. Frames falling below the sharpness threshold ($\sigma_L^2 < 45.0$) are automatically rejected.
- **SOP Health Score:** The pipeline outputs a quantitative `sop_health_score` (0–100%) and saves `test/reconstructed_output/sop_reconstruction_report.json`.

---

## 3. Pipeline Design & Technical Approach

### 3.1 Gravity-Aligned Hybrid Depth Calibration (`compute_calibrated_slam_depth_grid`)
Raw monocular depth networks (`MiDaS_small`) produce uncalibrated relative inverse depth that curves flat walls and flat floors into a spherical bowl when unprojected across multiple angles. We solve this with a **Gravity-Aligned Floor-Wall Pinhole Envelope fused with Detrended Neural Foreground Relief**:
1. **Pinhole Room Envelope ($Z_{\text{env}}$):** For every ray $(u, v)$ in a $64 \times 48$ grid ($\text{HFOV}=62^\circ, \text{VFOV}=48^\circ$), we compute the exact ray intersection with the horizontal floor plane ($Y = 0$), ceiling plane ($Y = 2.65\text{m}$), and vertical perimeter wall envelope:
   $$Z_{\text{env}}(u, v) = \min\bigl(Z_{\text{floor}}(v),\; Z_{\text{wall}}(u),\; Z_{\text{ceil}}(v)\bigr)$$
2. **Detrended `MiDaS_small` Foreground Protrusion ($\Delta Z_{\text{fg}}$):** We run PyTorch `MiDaS_small` on the RGB frame, subtract the row-wise median vertical floor ramp so flat surfaces zero out, apply an edge-preserving bilateral filter (`cv2.bilateralFilter`), and subtract the foreground relief from the room envelope:
   $$Z_{\text{metric}}(u, v) = \text{clip}\bigl(Z_{\text{env}}(u, v) \cdot (1 - 0.52 \cdot \Delta Z_{\text{fg}}(u, v)),\; 0.45\text{m},\; D_{\text{max}}\bigr)$$
   This guarantees flat floors ($Y = 0$), vertical walls, and crisp 3D furniture protruding accurately in front of the walls.

### 3.2 Visual Odometry & 3D Voxel Map Accumulation
- **Trajectory Estimation:** Consecutive frames are tracked via **Pyramidal Lucas-Kanade Optical Flow (`cv2.calcOpticalFlowPyrLK`)** on `cv2.goodFeaturesToTrack` corners (combined with browser `DeviceOrientation` IMU telemetry during live scanning) to recover incremental heading rotation $\Delta \psi$ and forward translation $\Delta s$, plotting the live **Cyan 3D Trajectory Line** and **White Wireframe Camera Frustum**.
- ** Crisp Micro-Splat WebGL Shader (`src/semantic3DBuilder.js`):** Accumulated 3D points are quantized onto a $2.2\text{cm}$ spatial hash grid (`voxel_rgb`) and rendered with a custom GLSL shader (`gl_PointSize = clamp((aScale * uFocal) / dist, 2.0, 6.2)`) that preserves sharp architectural edges at 60 FPS.

### 3.3 Free-Roaming Physics, 2D Occupancy Slicing & 8-Way A\* Navigation
- **Free-Roaming Controls (`src/main.js`):** Users can freely explore any reconstructed space using **First-Person Mode (`WASD` + Mouse `PointerLockControls` + `Shift` Sprint + Mobile Touch D-Pad)** with sliding wall/obstacle collision detection, or **3D Orbit Overview (`OrbitControls`)**.
- **Obstacle-Aware Floor Pathfinding (`src/pathfinding.js`):** 3D points and `YOLOv8n` detected obstacles between ankle height ($0.18\text{m}$) and head height ($1.85\text{m}$) are projected onto a $0.25\text{m}$ 2D Floor Occupancy Grid, inflated by a $0.32\text{m}$ safety radius, and solved via **8-Directional A\* Search** with **Bresenham Line-of-Sight String-Pulling** and **Catmull-Rom 3D Floor Splines**.

---

## 4. Experimental Validation on `test/` Benchmark Dataset

Running `python pipeline/reconstruct.py` on the included `test/sample_home_walkthrough.mp4` benchmark produces:

| Metric | Value | Output Artifact |
| :--- | :--- | :--- |
| **Input Capture** | `640×480` @ `15.0 FPS` (12 keyframes) | `test/sample_home_walkthrough.mp4` |
| **Mean Laplacian Sharpness** | `300.8` (`PASS`, 100.0% SOP Health Score) | `test/reconstructed_output/sop_reconstruction_report.json` |
| **Reconstructed 3D Map Points** | `56,681` colored 3D points (`2.2cm` voxel grid) | `test/reconstructed_output/reconstructed_scene.ply` |
| **Estimated Room Dimensions** | `3.74m × 2.52m × 2.48m` (`9.4 m²` floor area) | `test/reconstructed_output/slam_scene.json` |
| **End-to-End Processing Time** | `4.78 seconds` (CPU, PyTorch `MiDaS_small` + `YOLOv8n`) | `test/reconstructed_output/occupancy_grid.json` |
| **Web Viewer Frame Rate** | `60 FPS` interactive free-roaming & A\* routing | `dist/` (Static WebGL Bundle) |
