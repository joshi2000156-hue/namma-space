# Namma Space — System Architecture

## 1. Module Dependency Map

### Frontend (`src/`)
- **`src/main.js`**: Application entry point. Initializes Three.js `WebGLRenderer`, `PerspectiveCamera`, `OrbitControls`, `IndoorPathfinder`, POI state (`localStorage`), search, first-person WASD walkthrough, video upload modal, sample scan loader, and `LiveScanner`.
- **`src/indoorScene.js`**:
  - `buildDefaultDigitalTwin(scene, pathfinder)` — builds the procedural sandbox office environment (`24m × 18m`) with rooms, furniture obstacles, and default POIs.
  - `rebuildOccupancyFromCustomModel(modelRoot, pathfinder)` — populates `IndoorPathfinder` obstacles from imported `.GLB` / `.PLY` bounding boxes.
- **`src/semantic3DBuilder.js`**:
  - `buildFinalized3DScene(sceneGraph, scene, pathfinder)` — consumes validated `sceneGraph` JSON, renders the point cloud (`THREE.Points`), camera trajectory line, and registers furniture-class obstacles into `IndoorPathfinder`.
- **`src/liveScanner.js`**:
  - `LiveScanner` — manages `getUserMedia` camera capture, split-screen Three.js SLAM viewport (`DynamicDrawUsage` point cloud & trajectory buffers), KLT/optical-flow pose estimation, `POST /api/slam-depth` polling, and `finishAndBuild3D()` export.
- **`src/pathfinding.js`**:
  - `IndoorPathfinder` — 2D floor occupancy grid (`0 = FREE`, `1 = OCCUPIED`, `2 = UNKNOWN`), coordinate conversion (`worldToGrid`, `gridToWorld`), BFS nearest-walkable search, and 8-directional A* pathfinding with corner-cutting prevention and line-of-sight smoothing.
- **`src/types/sceneSchema.js`**:
  - `validateSceneGraph()`, `isSceneUsable()`, `countNonFinitePositions()` — shared validation contract enforced before rendering any reconstructed or sample scene.
- **`src/arNavigation.js`**: Mobile camera AR navigation overlay.

### Backend (`pipeline/`)
- **`pipeline/server.py`**: HTTP server (`ThreadingHTTPServer`, configurable `HOST` / `PORT`, default `127.0.0.1:8000`) hosting `YOLOv8n` and `MiDaS_small`. Exposes:
  - `POST /api/slam-depth` — live frame RGB-D SLAM + object detection.
  - `POST /api/reconstruct-scan` — full video-frame batch reconstruction via `slam_core.process_scan()`.
  - `GET /api/progress` — live reconstruction progress & stage telemetry.
- **`pipeline/slam_core.py`**:
  - `SlamSession`, `process_live_frame()`, `process_scan()`, `regularize_room()`.
  - KLT feature tracking → Essential matrix / Homography → translation scale chaining → affine-locked MiDaS depth → pinhole unprojection → overflow-safe voxel fusion → conditional room regularization → schema validation.
- **`pipeline/scene_schema.py`**: Python mirror of `src/types/sceneSchema.js` (`validate_scene_graph`).
- **`pipeline/reconstruct.py`**: CLI video-to-3D reconstructor and SOP blur/sharpness auditor.

---

## 2. Data Flow

```text
Live Camera / Uploaded Video
        │
        ▼ (JPEG keyframes)
Python Backend (server.py → slam_core.py)
  ├─ KLT Optical Flow + Essential Matrix VO
  ├─ MiDaS_small relative inverse depth (mapped to assumed range)
  ├─ YOLOv8n object detection
  └─ Voxel Fusion + Conditional Room Regularization
        │
        ▼ (JSON sceneGraph, validated by scene_schema.py)
Frontend Validation (src/types/sceneSchema.js: validateSceneGraph & isSceneUsable)
        │
        ▼
Three.js Renderer (src/semantic3DBuilder.js) + Pathfinder (src/pathfinding.js)
  ├─ Resizes IndoorPathfinder to reconstructed room_dimensions (+2m padding)
  ├─ Registers furniture obstacles on 0.25m occupancy grid (0=FREE, 1=OCCUPIED, 2=UNKNOWN)
  └─ Enables A* route calculation & 3D path visualization
```

---

## 3. Coordinate System & Units

- **Coordinate System**: Right-handed, **Y-up** (`+X` right, `+Y` up, `-Z` forward in camera/viewer space).
- **Units**: Meters (`m`) for all positions, room dimensions, trajectory coordinates, and grid cell sizes (`0.25 m` default).
- **Grid Mapping**: World `(x, z)` maps to `(col, row)` centered at `(0, 0)` spanning `[-widthMeters/2, +widthMeters/2] × [-depthMeters/2, +depthMeters/2]`. Out-of-bounds coordinates are explicitly flagged and rejected by `IndoorPathfinder.findPath()`.
