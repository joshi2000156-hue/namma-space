# Namma Space — Round 2 Engineering Audit
**Audit Date:** 2026-11-29  
**Branch:** `audit/round2-fixes`  
**Auditor:** Senior Software Architect / Full-Stack + CV + SLAM + Three.js Review

---

## Executive Summary

The project is a functional indoor digital twin with a working Vite/Three.js frontend, Python SLAM backend (MiDaS + KLT + Essential Matrix + YOLO), A* pathfinding, and a sophisticated UI. The production build succeeds (`npm run build` in 1.82s). However, **14 critical**, **9 high**, **11 medium**, and **6 low** severity issues were found across the full codebase audit.

---

## Dependency Map

### Frontend Module Graph

```
index.html
└── src/main.js  (root entry)
    ├── three (npm)
    ├── three/addons/controls/OrbitControls.js
    ├── three/addons/controls/PointerLockControls.js
    ├── three/addons/loaders/GLTFLoader.js
    ├── three/addons/loaders/PLYLoader.js
    ├── src/pathfinding.js         → IndoorPathfinder
    ├── src/indoorScene.js         → DEFAULT_POIS, buildDefaultDigitalTwin, rebuildOccupancyFromCustomModel
    ├── src/arNavigation.js        → ARNavigationController
    ├── src/liveScanner.js         → LiveGuidedScanner
    └── src/semantic3DBuilder.js   → buildFinalized3DScene, create3DGaussianSplatCloud
```

### Backend API Endpoints

| Endpoint | Method | Called by | Returns |
|---|---|---|---|
| `/api/slam-depth` | POST | `liveScanner.js:_pollBackendSlamDepth()` | pose, points_xyz, colors_rgb, detections |
| `/api/reconstruct-scan` | POST | `main.js:videoFileInput.change` | gaussian_splats, room_dimensions, pois, obstacles |
| `/api/progress` | GET | `main.js:pollTimer` | percent, stage, detail |
| `/api/health` | GET | (not called by frontend) | models status |

### Reconstruction Output → Consumption Flow

```
Backend (slam_core.py process_scan) 
  → gaussian_splats {positions, colors, scales, opacities}
  → room_dimensions {width_m, depth_m, height_m, min_x, max_x, min_z, max_z}
  → slam_telemetry {trajectory, final_camera_pose}
  → obstacles [{x, y, z, class_name, label}]
  → pois [{id, name, category, x, y, z}]
  
Frontend (main.js:applyAiReconstructedSceneGraph)
  → semantic3DBuilder.js:buildFinalized3DScene()
      → THREE.Points (surfel cloud) from gaussian_splats
      → THREE.Mesh (floor plane) from room_dimensions
      → pathfinder.addObstacleBox() from obstacles
  → pois → rebuildPoiVisuals() → 3D markers + DOM labels
```

### POI Lifecycle

1. **Created**: `indoorScene.js:DEFAULT_POIS` (sandbox), or `liveScanner.js:detectedPois`, or `server.py` YOLO detections
2. **Stored**: `localStorage` via `savePois()` in `main.js`
3. **Rendered**: `rebuildPoiVisuals()` in `main.js` → SphereGeometry + DOM badges
4. **Searched**: String filter in `main.js:searchInput.addEventListener('input')`
5. **Navigated**: `main.js:navigateToPoi()` → `pathfinder.findPath()` → Tube + Chevrons

### Pathfinder Map Source

```
main.js line 105: const pathfinder = new IndoorPathfinder(36, 36, 0.25);
main.js line 106: buildDefaultDigitalTwin(scene, pathfinder);  ← always fires on startup
```

**CRITICAL**: The pathfinder is initialized with `36m × 36m` coverage but `buildDefaultDigitalTwin` builds a `24m × 18m` procedural office. After reconstruction, `semantic3DBuilder.js:buildFinalized3DScene()` calls `pathfinder.clearObstacles()` and registers YOLO obstacles, but **does not resize the pathfinder grid** to match the reconstructed room dimensions.

---

## Issues

---

### CRITICAL Issues

---

#### C-01 · `src/main.js` line 415–418 · Sample Scan Button is a Dead Placeholder

**Existing behavior:**  
```js
document.getElementById('btn-load-sample-test-scan')?.addEventListener('click', async () => {
  showToast('Demo scan not available yet — upload a real room video with the file picker above.');
});
```
**Why incorrect:** The repository contains a pre-built `public/test/slam_scene.json` (3.1 MB) and `public/test/reconstructed_scene.ply` (1.76 MB). These are committed and deployable. The button does nothing.  
**User impact:** Demo button fails. Judges cannot see reconstruction output without a backend.  
**Proposed fix:** Load `./test/slam_scene.json` via `fetch()`, validate it, and pass through `applyAiReconstructedSceneGraph()`.  
**Testing:** Click button → scene loads → POIs appear → pathfinding works.

---

#### C-02 · `pipeline/server.py` line 900 · Backend Binds Only to Localhost

**Existing behavior:**  
```python
server = FastThreadingHTTPServer(("127.0.0.1", port), ...)
```
**Why incorrect:** GitHub Pages serves the frontend over HTTPS. The Python server only listens on `127.0.0.1`. The deployed static site cannot reach it.  
**User impact:** Live scan and video reconstruction silently fail in the deployed app.  
**Proposed fix:** Make bind host configurable via `HOST` env var; document deployment requirement.  
**Testing:** Set `HOST=0.0.0.0` and verify backend reachable from external IP.

---

#### C-03 · `src/main.js` lines 507–523 · Backend URL Hardcoded as Relative Path

**Existing behavior:**  
```js
resp = await fetch('/api/reconstruct-scan', { ... })
```
**Why incorrect:** On GitHub Pages there is no `/api/` backend. Relative path silently fails (503 → no route). No `VITE_API_BASE_URL` env variable is used.  
**User impact:** Uploaded video reconstruction fails on the deployed site.  
**Proposed fix:** Introduce `VITE_API_BASE_URL` environment variable. Fall back to empty string (relative) for local dev. Fail fast with a human-readable message if the backend returns 503.  
**Testing:** Set `VITE_API_BASE_URL=http://localhost:8000`, verify proxy still works locally. Build with no env var, verify graceful error message.

---

#### C-04 · `src/pathfinding.js` lines 33–39 · `worldToGrid()` Silently Clamps Out-of-Bounds Coordinates

**Existing behavior:**  
```js
return {
  col: Math.max(0, Math.min(this.cols - 1, col)),
  row: Math.max(0, Math.min(this.rows - 1, row))
};
```
**Why incorrect:** A world position outside the grid (e.g., a reconstructed room larger than 36m) silently maps to the grid boundary. `findPath()` will find a path to the wrong cell, and `addObstacleBox()` will inflate obstacles onto boundary cells.  
**User impact:** Navigation destination outside map appears valid; pathfinder silently navigates to wrong location; obstacles near room edge become boundary-clamped, blocking walkable areas.  
**Proposed fix:** Return `{ col, row, outOfBounds: true }` and check this flag in all callers. Reject OOB start/end positions explicitly.  
**Testing:** Unit test: worldToGrid with coordinate outside grid → `outOfBounds === true`. findPath with OOB destination → returns `[]`.

---

#### C-05 · `src/main.js` line 105 / `src/pathfinding.js` line 12 · Pathfinder Grid Dimension Mismatch

**Existing behavior:**  
```js
const pathfinder = new IndoorPathfinder(36, 36, 0.25); // main.js
constructor(widthMeters = 24, depthMeters = 18, ...) // pathfinding.js
```
The constructor is called with `(36, 36, 0.25)`, making a grid covering `-18m to +18m` on both axes. But the procedural room is 24m×18m (centered). The room spans X: `-12 to +12`, Z: `-9 to +9`, which fits inside the 36×36 grid. After reconstruction, the reconstructed room could be any size, but the grid is **never resized**.  
**Why incorrect:** A reconstructed room could be 8m×5m. The pathfinder covers 36m×36m — 95% of the grid is unmarked free space surrounding the actual room. The pathfinder will route through void.  
**User impact:** Navigation paths go outside the reconstructed room boundaries.  
**Proposed fix:** When loading a reconstructed scene, create a new `IndoorPathfinder` with dimensions matching the `room_dimensions` from the scene schema, padded by 2m.  
**Testing:** Load a sample reconstruction → verify pathfinder grid dimensions match room_dimensions ± 2m tolerance.

---

#### C-06 · `src/liveScanner.js` lines 793–797 · Progress Bar Shows Point Count, Not Coverage

**Existing behavior:**  
```js
this.pointsValEl.textContent = `${Math.min(100, Math.round((this.pointCount / SCAN_TARGET_POINTS) * 100))}%`;
fillEl.style.width = `${Math.min(100, (this.pointCount / SCAN_TARGET_POINTS) * 100)}%`;
```
Where `SCAN_TARGET_POINTS = 120000` (line 25). This shows % progress based on a fixed target point count.  
**Why incorrect:** 120,000 points does not represent coverage. A camera held still on a wall generates thousands of duplicate points. The progress bar hits 100% without having scanned the room.  
**User impact:** User believes scan is complete when it is not. No quality warning is shown.  
**Proposed fix:** Replace single progress metric with multi-indicator: tracking status, frames successfully processed, distance travelled, estimated spatial coverage (from bounding box area).  
**Testing:** Hold camera still → distance stays 0 → "coverage" does not increase.

---

#### C-07 · `src/liveScanner.js` lines 820–824 · `finishAndBuild3D()` Accepts Insufficient Data

**Existing behavior:**  
```js
if (this.pointCount < 1000) {
  this.onStatus('Not enough of the room is mapped yet...');
  return;
}
```
**Why incorrect:** 1000 points is an extremely low threshold. These could all come from holding the camera on a single wall section for 2 seconds. `room_dimensions` are derived purely from the bounding box of whatever was scanned (lines 850–852), and `height_m` is hardcoded to `2.65`.  
**User impact:** A degenerate 0.5m × 0.3m point cloud produces a "room" and is passed into pathfinding as valid geometry.  
**Proposed fix:** Validate minimum bounding box (require at least 1.5m × 1.5m extent), validate coordinate finiteness, check distance_travelled > 0.5m (camera has actually moved).  
**Testing:** Short scan without moving → finishAndBuild3D() → rejected with clear message.

---

#### C-08 · `pipeline/slam_core.py` lines 557–558 · `coverage_percent` and `angular_coverage_deg` are Fabricated

**Existing behavior:**  
```python
"angular_coverage_deg": 360.0,
"coverage_percent": 100.0,
```
**Why incorrect:** These are hardcoded constants. No actual coverage measurement is performed. A 3-second scan of a corner is reported as 100% coverage.  
**User impact:** Frontend shows misleading completion metrics. Users believe the scan is complete.  
**Proposed fix:** Compute angular coverage from the trajectory yaw spread. Compute spatial coverage as `(point_cloud_bounding_box_area / estimated_room_area)`. Add `scale_confidence` derived from the number of frames with successful scale estimation.  
**Testing:** Scan only one wall → coverage < 50%, scale_confidence reflects tracking quality.

---

#### C-09 · `pipeline/server.py` lines 182–206 · `disparity_to_metric_depth()` Uses Assumed Near/Far Range

**Existing behavior:**  
```python
def disparity_to_metric_depth(norm_disp, z_near=0.82, z_far=3.45):
```
Default `z_near = 0.82m`, `z_far = 3.45m` are assumed, not measured. These become the actual depth range mapped from MiDaS relative disparity.  
**Why incorrect:** MiDaS outputs **relative** inverse depth. The actual metric range depends on the camera, scene content, and subject distance. The assumed 0.82–3.45m range may be entirely wrong for large halls or close-up scanning.  
**User impact:** Point clouds are scaled to an assumed metric range. No accuracy claim is supportable.  
**Proposed fix:** Clearly document that this is relative depth mapped to an assumed range, not independently verified metric depth. Expose `z_near`, `z_far` as configurable API parameters. Add a `depth_confidence: "relative_assumed"` field to the scene output. Never claim centimeter accuracy.  
**Testing:** Verify that the documentation accurately states depth is relative/assumed.

---

#### C-10 · `src/liveScanner.js` lines 544–556 · `/api/slam-depth` Response Missing Pose Data

**Existing behavior:**  
The `/api/slam-depth` endpoint (via `slam_core.py:process_live_frame`) returns:
```json
{"tracking": true, "pose": {...}, "points_xyz": [...], "colors_rgb": [...], "detections": [...]}
```
But the frontend at line 566 checks `if (data.pose)` and calls `_setCameraPose()`, while the response from `slam_core.py` (the new code path) correctly includes `pose`. However, the **legacy `server.py` path** (`_legacy_process_single_slam_frame`) returns:
```json
{"depth_grid": [...], "pose_delta": {...}}
```
**Why incorrect:** `slam_core.py:process_live_frame` is now the active path (line 823 of server.py), but `_legacy_process_single_slam_frame` still exists. The two code paths return incompatible response shapes. If routing ever changes, the frontend breaks silently.  
**User impact:** Camera pose not updated; point cloud accumulates at wrong positions.  
**Proposed fix:** Establish one unified response schema for `/api/slam-depth`. Document which path is active. Remove or clearly deprecate the legacy path.  
**Testing:** Send a single frame → verify `pose.position`, `points_xyz`, `colors_rgb` all present and finite.

---

#### C-11 · `src/semantic3DBuilder.js` lines 173–186 · Default Room Dimensions Used When Schema Missing

**Existing behavior:**  
```js
const dims = sceneGraph.room_dimensions || {
  width_m: 3.6, depth_m: 3.2, height_m: 2.65,
  min_x: -1.8, max_x: 1.8, min_z: -1.6, max_z: 1.6, ...
};
```
**Why incorrect:** If `room_dimensions` is missing, fabricated 3.6m × 3.2m dimensions are used silently. The floor plane and camera are set up for a fake room.  
**User impact:** A malformed reconstruction loads a fictitious room without warning.  
**Proposed fix:** Validate `room_dimensions` before rendering. If missing or invalid, show an error state instead of a fabricated room.  
**Testing:** Pass sceneGraph without room_dimensions → error message shown, no rendering.

---

#### C-12 · `src/main.js` line 851–862 · `restoreDefaultDigitalTwin()` Silently Replaces Any Scene

**Existing behavior:**  
The "Restore Default" button calls `restoreDefaultDigitalTwin()` without confirmation. During video reconstruction, `btn-restore-default-from-vid` calls it.  
**Why incorrect:** Destructive action with no confirmation dialog. Can destroy a completed reconstruction.  
**User impact:** User loses reconstruction data with one misclick.  
**Proposed fix:** Show a confirmation prompt. This is not a critical functional bug but causes data loss.  
**Testing:** Click restore → confirmation dialog appears → cancel → scene unchanged.

---

#### C-13 · `.github/workflows/deploy-pages.yml` · GitHub Pages Deployment Fails If Pages Not Enabled

**Existing behavior:**  
```yaml
- name: Configure GitHub Pages
  uses: actions/configure-pages@v5
```
The error reported: `Get Pages site failed. Please verify that the repository has Pages enabled and configured to build using GitHub Actions.`  
**Why incorrect:** `configure-pages@v5` does not enable Pages — it only reads the configuration. Pages must be enabled in the repository settings with Source = "GitHub Actions".  
**User impact:** Every CI push fails. No live demo URL is available.  
**Proposed fix:** Add `enablement: true` to the `configure-pages` action. Also set `base` in `vite.config.js` to handle the GitHub Pages subpath correctly (currently `base: './'` which works for most cases, but the GH Pages URL will be `https://user.github.io/repo-name/`).  
**Testing:** Push to main → workflow succeeds → deployed URL accessible.

---

#### C-14 · `pipeline/slam_core.py` lines 466–469 · Voxel Key Hash Collision (Integer Overflow)

**Existing behavior:**  
```python
keys = np.floor(P / vs).astype(np.int64)
keys -= keys.min(axis=0)
flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
```
**Why incorrect:** `span` values can be large (e.g., 100 voxels per axis = `span = [100,100,100]`). `flat` can exceed int64 range for large scenes, causing hash collisions and incorrect voxel merging. Additionally, `keys.min(axis=0)` can still leave negative values after subtraction if the room has symmetric geometry.  
**User impact:** Point cloud has incorrect merging artifacts; some points disappear; color bleeding between unrelated surfaces.  
**Proposed fix:** Use a dictionary with tuple keys `(vx, vy, vz)` for correctness, or verify span is within int64 range before proceeding.  
**Testing:** Reconstruct a large (10m × 10m) room → no visible color bleeding or missing surface patches.

---

### HIGH Issues

---

#### H-01 · `src/pathfinding.js` lines 82–98 · `findNearestWalkableCell()` Returns Invalid Cell on Failure

**Existing behavior:**  
```js
return { col, row }; // Falls through — returns the original blocked cell!
```
If no walkable cell is found within radius 25, returns the original (blocked) cell.  
**Why incorrect:** A blocked cell is returned as if it were walkable. `findPath()` starts from an occupied cell, corrupting the search.  
**Proposed fix:** Return `null` on failure. Check for `null` in `findPath()` and return `[]` immediately.

---

#### H-02 · `src/main.js` lines 480–506 · Progress Polling Continues if Fetch Fails Once

**Existing behavior:**  
```js
} catch {
  clearInterval(pollTimer);
}
```
If the backend is unreachable once, polling stops permanently, even if the backend recovers.  
**Proposed fix:** Retry polling with exponential backoff. Stop polling only after 3 consecutive failures.

---

#### H-03 · `pipeline/slam_core.py` line 476 · `sel = cnt >= 2` Can Leave < 4000 Points Unfiltered

**Existing behavior:**  
```python
sel = cnt >= 2
if sel.sum() < 4000:
    sel = np.ones(nv, dtype=bool)
```
**Why incorrect:** If multi-view voxel filtering produces fewer than 4000 voxels, all single-observation voxels (floaters) are included. For sparse scans this is worse than keeping multi-view voxels only.  
**Proposed fix:** Set a minimum of 1000 voxels from multi-view filtering before falling back; log a quality warning when falling back.

---

#### H-04 · `src/liveScanner.js` lines 379–382 · `_resetSlamState()` Does Not Dispose GPU Resources

**Existing behavior:**  
```js
if (this.pointsGeometry) {
  this.pointsGeometry.setDrawRange(0, 0);
}
```
The old `slamRenderer`, `slamScene`, geometries and materials are not disposed when a new scan starts.  
**Proposed fix:** Call `.dispose()` on `slamRenderer`, `slamScene.traverse(dispose)`, and all materials before `_initSlam3DViewport()`.

---

#### H-05 · `src/main.js` lines 882–969 · `.GLB` Loader Does Not Release Object URL

**Existing behavior:**  
```js
loader.load(url, (gltf) => { ... });
// URL.revokeObjectURL(url) is never called
```
**Proposed fix:** Call `URL.revokeObjectURL(url)` inside the success callback.

---

#### H-06 · `src/semantic3DBuilder.js` lines 263–273 · All YOLO Detections Become Circular Obstacles

**Existing behavior:**  
```js
pathfinder.addObstacleBox(obs.x - 0.32, obs.z - 0.32, obs.x + 0.32, obs.z + 0.32, ...)
```
Every detected object — including wall clocks, vases, books — becomes a 0.64m × 0.64m obstacle.  
**Why incorrect:** A wall clock should be an informational POI, not a navigation obstacle. Books and decorative items do not block movement.  
**Proposed fix:** Differentiate obstacle classes. Only register furniture (`couch`, `chair`, `bed`, `dining table`, `refrigerator`) as obstacles. Mark others as informational POIs only.

---

#### H-07 · `pipeline/slam_core.py` lines 282–372 · `regularize_room()` Applied Unconditionally

**Existing behavior:**  
Room regularization (RANSAC floor detection, wall snapping) is always applied regardless of point cloud quality.  
**Why incorrect:** With a sparse or degenerate point cloud, RANSAC floor detection will select arbitrary points and misalign the entire cloud.  
**Proposed fix:** Skip regularization if fewer than 5000 voxels exist. Report `regularization_confidence: low/medium/high` in the output.

---

#### H-08 · `src/main.js` line 536–544 · No Validation of `sceneGraph` from Backend Before Rendering

**Existing behavior:**  
```js
const sceneGraph = await resp.json();
await applyAiReconstructedSceneGraph(sceneGraph);
```
No field validation occurs.  
**Proposed fix:** Validate required fields (`status`, `room_dimensions`, `gaussian_splats`) before calling `applyAiReconstructedSceneGraph`. Show a specific error for each missing field.

---

#### H-09 · `src/liveScanner.js` line 574 · "Scanning" Status When Backend Returns No Points

**Existing behavior:**  
```js
if (this.sectorCountEl) this.sectorCountEl.textContent = 'Scanning';
```
This runs even when `data.points_xyz` is empty or absent.  
**Proposed fix:** Only show "Scanning" when new points were actually received. Show "Tracking (no depth)" when pose is received but no points.

---

### MEDIUM Issues

---

#### M-01 · `src/pathfinding.js` lines 140–185 · A* Open Set Uses Linear Scan (O(n) per step)

The open set is a plain array with `splice` and linear min-scan. For the 36×36m grid at 0.25m resolution (144×144 = 20,736 cells), this is acceptable but degrades on large rooms.  
**Proposed fix:** Use a binary min-heap for the open set. This reduces worst-case from O(n²) to O(n log n).

#### M-02 · `src/liveScanner.js` lines 606–632 · Trajectory Line Geometry Recreated Every Frame

```js
this.trajectoryLine.geometry.dispose();
this.trajectoryLine.geometry = new THREE.BufferGeometry().setFromPoints(this.trajectoryPoints);
```
Geometry recreation on every frame causes GPU memory churn.  
**Proposed fix:** Use a `BufferGeometry` with `DynamicDrawUsage` and update `drawRange` instead.

#### M-03 · `pipeline/slam_core.py` lines 99–163 · `_register()` Does Not Handle Pure-Rotation Correctly for Translation

When homography fallback is used (pure rotation), `tdir = None` but the code still accumulates camera pose. The translation step is correctly zero in this case, but `dist` does not update. This is correct but should be documented.

#### M-04 · `src/main.js` lines 141–183 · `rebuildPoiVisuals()` Leaks Geometry

`poiMeshGroup.remove(children[0])` removes from scene graph but does not call `.geometry.dispose()` or `.material.dispose()`.

#### M-05 · `src/indoorScene.js` lines 244–267 · `rebuildOccupancyFromCustomModel()` Checks Hardcoded Sizes

```js
if (...sizeX < 22 && sizeZ < 16) {
```
These are hardcoded against the 24m×18m procedural room. A scanned room of different size will exclude valid obstacles.

#### M-06 · `pipeline/server.py` lines 641–659 · Voxel Key Generation Uses Python Loop (Slow)

```python
for k_i, key in enumerate(keys.tolist()):
```
This O(n) Python loop over all points per frame is slow for dense point clouds. NumPy vectorization is possible.

#### M-07 · `src/main.js` line 440 · Video Duration Capped at 26 Seconds

```js
const duration = Math.min(vid.duration || 10, 26);
```
Longer room walkthroughs are silently truncated. No warning is shown.

#### M-08 · `pipeline/slam_core.py` line 476 · Single-Observation Voxel Fallback Has No Warning

If the multi-view filter produces < 4000 voxels, all floaters are silently included. The scene quality metric does not reflect this.

#### M-09 · `src/liveScanner.js` lines 509–511 · Yaw Estimation from Optical Flow Only When No Device Orientation

```js
if (Math.abs(bestShiftX) >= 1 && this.initialAlpha === null) {
  const dYaw = (bestShiftX / 64.0) * ((62.0 * Math.PI) / 180.0) * 0.16;
```
When `DeviceOrientation` is available, yaw is updated via gyroscope. When it is not (desktop), yaw comes from the backend pose. The in-browser optical-flow yaw is only a rough heuristic and applies a 0.16 damping factor with no justification.

#### M-10 · `vite.config.js` lines 76–83 · Vite Proxy Returns `percent: 50` When Backend Offline

```js
JSON.stringify({ percent: 50, stage: 'Browser 3D SLAM Engine Active', ... fallback: true })
```
The frontend receives `percent: 50` for a backend that is completely offline. This creates a misleading progress indicator.

#### M-11 · `src/arNavigation.js` · Not Audited Yet

This file was not fully read in this audit pass. A follow-up audit is needed.

---

### LOW Issues

---

#### L-01 · `package.json` line 13 · `reconstruct` Script Uses Wrong Path

```json
"reconstruct": "python pipeline/reconstruct.py --input test/sample_home_walkthrough.mp4"
```
The video is at `public/test/sample_home_walkthrough.mp4`, not `test/sample_home_walkthrough.mp4`.

#### L-02 · `src/style.css` · Not Fully Audited

CSS audit was not performed; visual regression testing required.

#### L-03 · `pipeline/reconstruct.py` lines 61–65 · Sample Video Path Resolution Is Relative to CWD

```python
video_path = Path(__file__).resolve().parent.parent / "test" / "sample_home_walkthrough.mp4"
```
The video is under `public/test/`, not `test/`. Hardcoded wrong path. Would raise FileNotFoundError.

#### L-04 · `src/liveScanner.js` lines 508–511 · Backend Status "Scanning" Hides Warm-Up Period

No visible countdown or progress indicator while models are loading.

#### L-05 · `index.html` · `btn-load-sample-test-scan` ID Not in HTML

The button in `main.js` references `btn-load-sample-test-scan` but the HTML button in the video dialog should be verified to have this exact ID.

#### L-06 · `slam_core.py` line 557 · `angular_coverage_deg: 360.0` Hardcoded in `process_scan()`

Same as C-08 — coverage is always reported as 360°.

---

## Summary Table

| ID | Severity | File | Issue |
|---|---|---|---|
| C-01 | Critical | main.js:415 | Sample scan button is dead placeholder |
| C-02 | Critical | server.py:900 | Backend binds only to localhost |
| C-03 | Critical | main.js:510 | API URL not configurable |
| C-04 | Critical | pathfinding.js:33 | worldToGrid silently clamps OOB |
| C-05 | Critical | main.js:105 | Pathfinder not resized after reconstruction |
| C-06 | Critical | liveScanner.js:793 | Progress = point count, not coverage |
| C-07 | Critical | liveScanner.js:820 | finishAndBuild3D accepts degenerate scan |
| C-08 | Critical | slam_core.py:557 | coverage_percent hardcoded as 100 |
| C-09 | Critical | server.py:182 | depth is assumed range, not metric |
| C-10 | Critical | liveScanner.js:544 | Dual response schemas for slam-depth |
| C-11 | Critical | semantic3DBuilder.js:173 | Fabricated fallback room dimensions |
| C-12 | Critical | main.js:851 | Destructive restore without confirmation |
| C-13 | Critical | deploy-pages.yml | Pages not enabled in workflow |
| C-14 | Critical | slam_core.py:466 | Voxel hash collision risk |
| H-01 | High | pathfinding.js:82 | findNearestWalkable returns blocked cell |
| H-02 | High | main.js:480 | Poll stops on first network error |
| H-03 | High | slam_core.py:476 | Floater fallback threshold too low |
| H-04 | High | liveScanner.js:379 | GPU resources not disposed on reset |
| H-05 | High | main.js:882 | Object URL not revoked after GLB load |
| H-06 | High | semantic3DBuilder.js:263 | All detections become obstacles |
| H-07 | High | slam_core.py:282 | regularize_room() applied unconditionally |
| H-08 | High | main.js:536 | No validation of backend sceneGraph |
| H-09 | High | liveScanner.js:574 | "Scanning" shown without actual points |
| M-01..11 | Medium | various | Performance, labeling, minor correctness |
| L-01..06 | Low | various | Path errors, cosmetic issues |
