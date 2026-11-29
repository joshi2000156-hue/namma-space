# Namma Space — Proof of Concept & Free-Roaming 3D Web Viewer Link
**Techfest 2026-27 (IIT Bombay) — Round 1 Deliverable: Proof of Concept & Web Viewer Link**

---

## 1. Live Interactive 3D Web Viewer Links

- **Hosted Live 3D Web Viewer (Free-Roaming Enabled):**
  - **GitHub Pages Automatic Deployment URL:** `https://<YOUR-GITHUB-USERNAME>.github.io/namma-space/`
  - **Alternative One-Click Vercel / Netlify Deployment:** Import the GitHub repository into [Vercel](https://vercel.com/new) or [Netlify](https://app.netlify.com/start) (zero configuration required; `vercel.json` and `.github/workflows/deploy-pages.yml` are pre-configured in the repository).
- **Source Code Repository (with `test/` Sample Dataset & CLI Pipeline):**
  - **GitHub Repository URL:** `https://github.com/<YOUR-GITHUB-USERNAME>/namma-space`

---

## 2. How to Test Free-Roaming & 3D Reconstruction in the Web Viewer

### A. Free-Roaming Walkthrough (Works Immediately on Load)
1. **3D Orbit Overview Mode:** Drag with Left-Click to orbit around the 3D scene, Right-Click to pan, and Scroll to zoom.
2. **First-Person Free-Roaming (`WASD` + Mouse Look):**
   - Click **`🚶 First-Person Walk`** in the top navigation bar (or press `W` / `A` / `S` / `D` at any time).
   - Hold `Shift` to sprint faster. Sliding wall and furniture collision detection keeps movement smooth along corridors and doorways.
   - On mobile/tablet, use the on-screen **Touch D-Pad** (`▲ ▼ ◀ ▶`) in the bottom-left corner.
3. **Spatial POI Search & Obstacle-Aware A\* Floor Routing:**
   - Press `/` or type in the top search bar (e.g., *"Meeting Room 4"*, *"3-Seater Sofas"*, *"Reception"*) and click **`🧭 Route`** to compute an obstacle-aware 8-way A\* path around furniture, or click **`🚶 Auto-Walk Path`** for an automated guided walkthrough.

### B. Inspecting the Reconstructed Home Scan from `test/` (`56,681` 3D SLAM Points)
1. Click **`🎥 Video → 3D`** in the top bar.
2. Click **`🏠 Load Sample Home Scan (test/)`**.
3. The viewer immediately loads `./test/slam_scene.json` (`56,681` crisp 3D RGB-D SLAM map points + cyan camera trajectory + white wireframe camera frustum reconstructed from `test/sample_home_walkthrough.mp4`).

### C. Live Split-Screen RGB-D SLAM (`SLAM | map + trajectory` + `ego` Camera)
1. Click **`📹 Live 3D Scan`** in the top bar.
2. **Top Viewport (`SLAM | map + trajectory`):** Displays the live accumulating 3D point cloud, white wireframe camera frustum, cyan trajectory line, and live telemetry (`t 16.1 s   202,384 map points   4.2 m travelled`).
3. **Bottom Viewport (`ego`):** Displays the live camera stream (or click **`📹 Video File`** to run live SLAM on `test/sample_home_walkthrough.mp4` or any recorded room video).
4. Hold the camera longer on any object or wall to watch sub-pixel Halton jitter densify the 3D model in real time, then click **`✅ Finish & Open 3D Map`** to free-roam the reconstructed space.
