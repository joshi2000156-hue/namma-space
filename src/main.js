/**
 * Namma Space - Main 3D Web Application Controller (Hybrid AI Frontend + Backend)
 * ===============================================================================
 * Integrates:
 *   1. Live Guided Smartphone Scanner with 360° Direction Ring & Telemetry (`src/liveScanner.js`)
 *   2. Python AI Backend (`POST /api/reconstruct-scan` -> YOLOv8n + Depth + Multi-Room Stitcher)
 *   3. Clean Semantic Multi-Room & 3D Furniture Mesh Builder (`src/semantic3DBuilder.js`)
 *   4. First-Person WASD + Mobile Touch D-Pad Roaming with Sliding Wall/Obstacle Collision
 *   5. 3D Raycast POI Tagging, Instant Search, 8-Way A* Pathfinding & Live Camera AR Navigation
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';

import { IndoorPathfinder, computeRouteInstructions } from './pathfinding.js';
import {
  DEFAULT_POIS,
  buildDefaultDigitalTwin,
  rebuildOccupancyFromCustomModel
} from './indoorScene.js';
import { ARNavigationController } from './arNavigation.js';
import { LiveGuidedScanner } from './liveScanner.js';
import { buildFinalized3DScene, disposeSceneGroup, setSceneLayerVisibility } from './semantic3DBuilder.js';
import { validateSceneGraph, isSceneUsable } from './types/sceneSchema.js';
import { MapEditor2D } from './mapEditor.js';
import { LocalisationManager } from './localisation.js';
import {
  DEFAULT_SCAN_SETTINGS,
  validateScanSettings,
  loadScanSettings,
  saveScanSettings,
  analyzeFrameCaptureDiagnostics,
  summarizeCaptureDiagnostics,
  buildReconstructionReportData,
  formatReconstructionReportHtml
} from './captureStudio.js';

// --- Configurable API base URL (set VITE_API_BASE_URL env var for production backend) ---
const API_BASE = (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_BASE_URL) || '';

// --- 1. Initialize 3D Scene, Camera & Renderer ---
const container = document.getElementById('canvas-container');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x090d16);
scene.fog = new THREE.FogExp2(0x090d16, 0.014);

const camera = new THREE.PerspectiveCamera(
  65,
  window.innerWidth / window.innerHeight,
  0.1,
  160
);
const EYE_HEIGHT = 1.65;
camera.position.set(0, 8.0, 12.0);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
container.appendChild(renderer.domElement);

// --- 2. Lighting Setup ---
const ambientLight = new THREE.AmbientLight(0xdbeafe, 0.9);
scene.add(ambientLight);

const dirLight = new THREE.DirectionalLight(0xffffff, 1.35);
dirLight.position.set(10, 18, 12);
dirLight.castShadow = true;
dirLight.shadow.mapSize.set(2048, 2048);
dirLight.shadow.camera.left = -20;
dirLight.shadow.camera.right = 20;
dirLight.shadow.camera.top = 20;
dirLight.shadow.camera.bottom = -20;
scene.add(dirLight);

const pointLight1 = new THREE.PointLight(0x38bdf8, 0.8, 20);
pointLight1.position.set(-6, 2.7, -4);
scene.add(pointLight1);

const pointLight2 = new THREE.PointLight(0xa855f7, 0.7, 20);
pointLight2.position.set(6, 2.7, 4);
scene.add(pointLight2);

// --- 3. Controls: Orbit (Overview) & PointerLock (First-Person WASD) ---
const orbitControls = new OrbitControls(camera, renderer.domElement);
orbitControls.enableDamping = true;
orbitControls.dampingFactor = 0.06;
orbitControls.maxPolarAngle = Math.PI / 2 - 0.04;
orbitControls.target.set(0, 1.0, 0);

const fpControls = new PointerLockControls(camera, document.body);
let isFirstPerson = false;
let isTagMode = false;
let isAutoWalking = false;
let autoWalkProgress = 0;

const playerPos = new THREE.Vector3(0, EYE_HEIGHT, 7.6);

// Player Avatar Marker
const avatarGroup = new THREE.Group();
const avatarBody = new THREE.Mesh(
  new THREE.CylinderGeometry(0.26, 0.26, 1.4, 20),
  new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.4 })
);
avatarBody.position.y = 0.7;
const avatarRing = new THREE.Mesh(
  new THREE.RingGeometry(0.35, 0.48, 32),
  new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide })
);
avatarRing.rotation.x = -Math.PI / 2;
avatarRing.position.y = 0.03;
avatarGroup.add(avatarBody, avatarRing);
avatarGroup.position.set(playerPos.x, 0, playerPos.z);
scene.add(avatarGroup);

// --- 4. Build Default Digital Twin & A* Pathfinder (36m x 36m supports multi-room stitching!) ---
const pathfinder = new IndoorPathfinder(36, 36, 0.25);
let { rootGroup: currentModelGroup, interactableMeshes } = buildDefaultDigitalTwin(scene, pathfinder);

// --- 5. Spatial POI Management ---
const STORAGE_KEY = 'namma_space_pois_v1';
let pois = loadStoredPois();
let activePoi = null;
let currentPathPoints = [];
let pendingTagCoords = null;

function loadStoredPois() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    }
  } catch {
    // Fallback to default POIs
  }
  return structuredClone(DEFAULT_POIS);
}

function savePois() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(pois));
  } catch {
    // Ignore storage quota errors
  }
}

const poiMeshGroup = new THREE.Group();
scene.add(poiMeshGroup);
const labelsContainer = document.getElementById('poi-labels-container');
const poiDomMarkers = new Map();

function rebuildPoiVisuals() {
  while (poiMeshGroup.children.length > 0) {
    const child = poiMeshGroup.children[0];
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
      else child.material.dispose();
    }
    poiMeshGroup.remove(child);
  }
  labelsContainer.innerHTML = '';
  poiDomMarkers.clear();

  pois.forEach((poi) => {
    const isSelected = activePoi && activePoi.id === poi.id;
    const pinMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.2, 20, 20),
      new THREE.MeshStandardMaterial({
        color: isSelected ? 0x22c55e : 0x38bdf8,
        emissive: isSelected ? 0x16a34a : 0x0284c7,
        emissiveIntensity: 0.75
      })
    );
    pinMesh.position.set(poi.x, poi.y, poi.z);
    pinMesh.userData = { poiId: poi.id };
    poiMeshGroup.add(pinMesh);

    const stemGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(poi.x, 0.05, poi.z),
      new THREE.Vector3(poi.x, poi.y, poi.z)
    ]);
    const stemLine = new THREE.Line(
      stemGeo,
      new THREE.LineBasicMaterial({ color: isSelected ? 0x22c55e : 0x38bdf8 })
    );
    poiMeshGroup.add(stemLine);

    const badge = document.createElement('div');
    badge.className = `poi-marker-3d ${isSelected ? 'active-dest' : ''}`;
    badge.innerHTML = `<span>📍</span><span>${poi.name}</span>`;
    badge.addEventListener('click', (e) => {
      e.stopPropagation();
      navigateToPoi(poi.id);
    });
    labelsContainer.appendChild(badge);
    poiDomMarkers.set(poi.id, badge);
  });

  renderSidebarPoiList();
}

let labelsVisible = true;
let allowUnknownPaths = false;
let activeCategoryFilter = 'All';
let mapEditMode = null; // null | 'free' | 'block'
let editingPoiId = null;

function updateEnvironmentPill(mode) {
  const pill = document.getElementById('env-status-pill');
  if (!pill) return;
  pill.classList.remove('mode-reconstructed', 'mode-sample');
  if (mode === 'sample') {
    pill.textContent = 'Sample';
    pill.classList.add('mode-sample');
  } else if (mode === 'reconstructed') {
    pill.textContent = 'Reconstructed';
    pill.classList.add('mode-reconstructed');
  } else {
    pill.textContent = 'Sandbox';
  }
}

function fitCameraToModel(preset = 'iso') {
  if (!currentModelGroup) return;
  const box = new THREE.Box3();
  currentModelGroup.traverse((obj) => {
    if (obj.isMesh || obj.isPoints) {
      if (obj.name === 'SlamFloorGrid' || obj.parent?.name === 'SLAM_ReferenceGrid') return;
      box.expandByObject(obj);
    }
  });
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(2.0, size.x, size.y, size.z);
  const fovRad = THREE.MathUtils.degToRad(camera.fov);
  const dist = (maxDim / (2 * Math.tan(fovRad / 2))) * 1.35;

  isFirstPerson = false;
  orbitControls.target.copy(center);
  if (preset === 'top') {
    camera.position.set(center.x, center.y + dist * 1.15, center.z + 0.01);
  } else if (preset === 'front') {
    camera.position.set(center.x, center.y + size.y * 0.35, center.z + dist);
  } else if (preset === 'side') {
    camera.position.set(center.x + dist, center.y + size.y * 0.35, center.z);
  } else {
    camera.position.set(center.x + dist * 0.45, center.y + Math.max(2.4, dist * 0.65), center.z + dist * 0.85);
  }
  orbitControls.update();
}

function updatePoiScreenLabels() {
  if (!labelsVisible) {
    poiDomMarkers.forEach((b) => { b.style.display = 'none'; });
    return;
  }
  const halfW = window.innerWidth / 2;
  const halfH = window.innerHeight / 2;

  // Priority sort: active destination first, then nearest to camera
  const ordered = [...pois]
    .filter((p) => activeCategoryFilter === 'All' || p.category === activeCategoryFilter || (activePoi && activePoi.id === p.id))
    .map((poi) => {
      const wp = new THREE.Vector3(poi.x, poi.y + 0.28, poi.z);
      const camDist = wp.distanceTo(camera.position);
      return { poi, wp, camDist, isActive: Boolean(activePoi && activePoi.id === poi.id) };
    })
    .sort((a, b) => (a.isActive !== b.isActive ? (a.isActive ? -1 : 1) : a.camDist - b.camDist));

  const placedRects = [];
  const labelW = 136;
  const labelH = 30;

  // Hide any POIs filtered out first
  poiDomMarkers.forEach((b) => { b.style.display = 'none'; });

  for (const { poi, wp, camDist, isActive } of ordered) {
    const badge = poiDomMarkers.get(poi.id);
    if (!badge) continue;
    if (!isActive && camDist > 22) continue;

    wp.project(camera);
    if (wp.z > 1) continue;

    const x = wp.x * halfW + halfW;
    const y = -(wp.y * halfH) + halfH;
    if (x < 20 || x > window.innerWidth - 20 || y < 60 || y > window.innerHeight - 40) continue;

    // Screen-space collision avoidance
    const overlaps = !isActive && placedRects.some(
      (r) => Math.abs(x - r.x) < labelW && Math.abs(y - r.y) < labelH
    );
    if (overlaps) continue;

    placedRects.push({ x, y });
    badge.style.display = 'flex';
    badge.style.left = `${x}px`;
    badge.style.top = `${y}px`;
  }
}

// --- 6. 3D Glowing Path Visualization (A* Floor Ribbon + Animated Cones) ---
const pathVisualGroup = new THREE.Group();
scene.add(pathVisualGroup);
let pathCurve = null;
const chevronMeshes = [];

function clearNavigationPath({ keepActivePoi = false } = {}) {
  if (!keepActivePoi) activePoi = null;
  currentPathPoints = [];
  pathCurve = null;
  isAutoWalking = false;
  chevronMeshes.length = 0;

  while (pathVisualGroup.children.length > 0) {
    const c = pathVisualGroup.children[0];
    if (c.geometry) c.geometry.dispose();
    if (c.material) c.material.dispose();
    pathVisualGroup.remove(c);
  }

  document.getElementById('nav-status-card').classList.add('hidden');
  rebuildPoiVisuals();
}

function navigateToPoi(poiId) {
  const target = pois.find((p) => p.id === poiId);
  if (!target) return;

  activePoi = target;
  isAutoWalking = false;

  const routeRes = pathfinder.findPathWithStatus(playerPos.x, playerPos.z, target.x, target.z, {
    allowUnknown: allowUnknownPaths
  });
  const waypoints = routeRes.waypoints;
  if (routeRes.status !== 'ok' || waypoints.length < 2) {
    clearNavigationPath({ keepActivePoi: true });
    showToast(`⚠️ ${routeRes.reason || 'Could not compute an obstacle-free path to this POI.'}`);
    return;
  }

  currentPathPoints = waypoints;

  while (pathVisualGroup.children.length > 0) {
    const c = pathVisualGroup.children[0];
    if (c.geometry) c.geometry.dispose();
    if (c.material) c.material.dispose();
    pathVisualGroup.remove(c);
  }
  chevronMeshes.length = 0;

  const vecPoints = waypoints.map((pt) => new THREE.Vector3(pt.x, 0.08, pt.z));
  const candidateCurve = new THREE.CatmullRomCurve3(vecPoints, false, 'catmullrom', 0.25);
  const sampledPts = candidateCurve.getPoints(Math.max(16, waypoints.length * 6)).map((v) => ({ x: v.x, z: v.z }));
  const safeCheck = pathfinder.validateCurveOrFallback(waypoints, sampledPts, { allowUnknown: allowUnknownPaths });

  if (safeCheck.usedFallbackPolyline) {
    const polyPath = new THREE.CurvePath();
    for (let i = 0; i < vecPoints.length - 1; i++) {
      polyPath.add(new THREE.LineCurve3(vecPoints[i], vecPoints[i + 1]));
    }
    pathCurve = polyPath;
  } else {
    pathCurve = candidateCurve;
  }

  const curveLength = pathCurve.getLength();
  const tubeGeo = new THREE.TubeGeometry(
    pathCurve,
    Math.max(32, Math.floor(curveLength * 8)),
    0.11,
    12,
    false
  );
  const tubeMat = new THREE.MeshStandardMaterial({
    color: 0x22c55e,
    emissive: 0x16a34a,
    emissiveIntensity: 0.85,
    roughness: 0.25
  });
  const tubeMesh = new THREE.Mesh(tubeGeo, tubeMat);
  pathVisualGroup.add(tubeMesh);

  const numChevrons = Math.max(4, Math.floor(curveLength / 1.4));
  const coneGeo = new THREE.ConeGeometry(0.18, 0.42, 12);
  coneGeo.rotateX(Math.PI / 2);
  const coneMat = new THREE.MeshBasicMaterial({ color: 0xbbf7d0 });

  for (let i = 0; i < numChevrons; i++) {
    const cone = new THREE.Mesh(coneGeo, coneMat);
    cone.userData.baseOffset = i / numChevrons;
    pathVisualGroup.add(cone);
    chevronMeshes.push(cone);
  }

  const navCard = document.getElementById('nav-status-card');
  navCard.classList.remove('hidden');
  document.getElementById('nav-target-name').textContent = target.name;
  document.getElementById('nav-distance').textContent = `${curveLength.toFixed(1)} m`;
  document.getElementById('nav-eta').textContent = `${Math.max(2, Math.round(curveLength / 1.35))} sec`;
  document.getElementById('nav-waypoints').textContent = `${waypoints.length} nodes`;
  document.getElementById('nav-turn-instruction').textContent =
    `Obstacle-free route calculated (${waypoints.length} waypoints). Press WASD or click "Auto-Walk Path".`;

  rebuildPoiVisuals();
  showToast(`🧭 Path calculated to "${target.name}" (${curveLength.toFixed(1)}m)`);
}

// --- 7. Camera Teleport (Jump Straight to Room/Item) ---
let cameraTransition = null;

function teleportToPoi(poiId) {
  const target = pois.find((p) => p.id === poiId);
  if (!target) return;

  const cell = pathfinder.worldToGrid(target.x, target.z + 1.2);
  const safeCell = !cell.outOfBounds ? pathfinder.findNearestWalkableCell(cell.col, cell.row) : null;
  if (!safeCell) {
    showToast(`⚠️ Cannot teleport to "${target.name}" — destination is outside walkable area.`);
    return;
  }
  const safeWorld = pathfinder.gridToWorld(safeCell.col, safeCell.row);

  playerPos.set(safeWorld.x, EYE_HEIGHT, safeWorld.z);
  avatarGroup.position.set(playerPos.x, 0, playerPos.z);

  if (isFirstPerson) {
    camera.position.copy(playerPos);
    camera.lookAt(target.x, target.y, target.z);
  } else {
    cameraTransition = {
      startPos: camera.position.clone(),
      endPos: new THREE.Vector3(safeWorld.x, 4.2, safeWorld.z + 3.5),
      startTarget: orbitControls.target.clone(),
      endTarget: new THREE.Vector3(target.x, target.y, target.z),
      progress: 0
    };
  }

  navigateToPoi(poiId);
  showToast(`⚡ Teleported to ${target.name}`);
}

// --- 8. Apply Finalized AI Scene Graph from Backend (`pipeline/server.py`) ---
async function applyAiReconstructedSceneGraph(sceneGraph, isSample = false) {
  // Validate scene before doing anything
  const validation = validateSceneGraph(sceneGraph);
  if (!validation.valid) {
    showToast(`❌ Scene data invalid: ${validation.errors[0]}`);
    console.error('[Scene] Validation errors:', validation.errors);
    return;
  }
  if (!isSceneUsable(sceneGraph)) {
    showToast('❌ Reconstruction has insufficient data (too few points or room too small).');
    return;
  }

  clearNavigationPath();
  if (currentModelGroup) {
    scene.remove(currentModelGroup);
    disposeSceneGroup(currentModelGroup);
  }

  const dims = sceneGraph.room_dimensions;

  // Resize pathfinder in-place to match reconstructed room dimensions & center origin
  const padM = 2.0; // padding around room bounds
  const roomW = Math.max(5, (dims.max_x - dims.min_x) + padM * 2);
  const roomD = Math.max(5, (dims.max_z - dims.min_z) + padM * 2);
  const cx = Number(((dims.min_x + dims.max_x) / 2).toFixed(2)) || 0;
  const cz = Number(((dims.min_z + dims.max_z) / 2).toFixed(2)) || 0;
  pathfinder.resetForDimensions(roomW, roomD, 0.25, cx, cz);

  const built = await buildFinalized3DScene(sceneGraph, scene, pathfinder);
  syncManualObstaclesTo3D();
  mapEditor?.setEnvKey(isSample ? 'sample' : 'reconstructed');
  currentModelGroup = built.rootGroup;
  interactableMeshes = built.interactableMeshes;

  if (Array.isArray(sceneGraph.pois) && sceneGraph.pois.length > 0) {
    pois = sceneGraph.pois.map((p, idx) => ({
      ...p,
      id: p.id || `slam_poi_${idx + 1}`,
      x: typeof p.x === 'number' ? p.x : (Array.isArray(p.position) ? p.position[0] : 0),
      y: typeof p.y === 'number' ? p.y : (Array.isArray(p.position) ? p.position[1] : 0.85),
      z: typeof p.z === 'number' ? p.z : (Array.isArray(p.position) ? p.position[2] : -1.5)
    }));
    savePois();
  }

  // Initialize player at the first reliable observed camera position or nearest walkable cell
  const firstPose =
    (Array.isArray(sceneGraph.pose_history) && sceneGraph.pose_history.find((p) => p.reliable !== false)?.position) ||
    (Array.isArray(sceneGraph.trajectory) && sceneGraph.trajectory[0]) ||
    [cx, EYE_HEIGHT, cz];
  const rawSpawnX = Number(firstPose[0]) || 0;
  const rawSpawnZ = Number(firstPose[2]) || 0;
  const spawnCell = pathfinder.worldToGrid(rawSpawnX, rawSpawnZ);
  let playerSpawnValid = !spawnCell.outOfBounds && pathfinder.isWalkable(spawnCell.col, spawnCell.row);
  let spawnX = rawSpawnX;
  let spawnZ = rawSpawnZ;
  if (!playerSpawnValid) {
    const nearest = pathfinder.findNearestWalkableCell(spawnCell.col, spawnCell.row);
    if (nearest) {
      const w = pathfinder.gridToWorld(nearest.col, nearest.row);
      spawnX = w.x;
      spawnZ = w.z;
      playerSpawnValid = true;
    } else {
      showToast('⚠️ No walkable floor cell found near camera start position.');
    }
  }
  if (typeof pathfinder.getGridStats === 'function') {
    sceneGraph.nav_diagnostics = {
      ...pathfinder.getGridStats(),
      playerSpawnValid,
      playerSpawn: [Number(spawnX.toFixed(2)), Number(spawnZ.toFixed(2))]
    };
  }

  // Position player at validated spawn, hide avatar cylinder, and frame the 3D room
  isFirstPerson = false;
  playerPos.set(spawnX, EYE_HEIGHT, spawnZ);
  avatarGroup.position.set(playerPos.x, 0, playerPos.z);
  avatarGroup.visible = false;
  fitCameraToModel('iso');
  updateEnvironmentPill(isSample ? 'sample' : 'reconstructed');

  // Auto-collapse sidebar on mobile so the reconstructed 3D room is 100% visible immediately
  if (window.innerWidth <= 768) {
    document.getElementById('hud-sidebar')?.classList.add('collapsed-mobile');
  }

  const splatCount =
    sceneGraph.slam_telemetry?.total_map_points ||
    sceneGraph.gaussian_splat_count ||
    sceneGraph.gaussian_splats?.count ||
    0;
  const distTravelled = sceneGraph.slam_telemetry?.distance_travelled_m ?? 0;
  const subtitleEl = document.querySelector('.subtitle');
  const sampleTag = isSample ? ' [SAMPLE]' : '';
  if (subtitleEl && dims) {
    subtitleEl.textContent =
      `✨${sampleTag} 3D map • ~${distTravelled.toFixed(1)}m est. • ~${dims.width_m}m × ${dims.depth_m}m est. (${dims.floor_area_m2} m² bounds)`;
  }

  rebuildPoiVisuals();

  // Expose read-only diagnostic/layer-toggle hook for reproducible visual comparison
  if (typeof window !== 'undefined') {
    window.__nammaDebug = {
      setLayerVisibility: (opts) => setSceneLayerVisibility(currentModelGroup, opts),
      getSceneSummary: () => ({
        room_dimensions: sceneGraph.room_dimensions,
        quality: sceneGraph.quality,
        splat_count: splatCount,
        mesh_count: (sceneGraph.surface_meshes || []).length,
        mesh_triangles: (sceneGraph.surface_meshes || []).reduce((s, m) => s + (m.triangle_count || 0), 0),
        experimental_spatial_analysis: sceneGraph.experimental_spatial_analysis || null
      })
    };
  }

  const sampleNote = isSample ? ' (pre-built sample scene)' : '';
  showToast(
    `✨ 3D room map ready${sampleNote}! (${distTravelled.toFixed(1)}m walked, ${dims.width_m}m × ${dims.depth_m}m).`
  );
}

// --- 9. Live Split-Screen RGB-D SLAM Scanner Wiring (`src/liveScanner.js`) ---
const liveScanner = new LiveGuidedScanner({
  onStatus: (msg) => showToast(msg),
  onComplete: async (sceneGraph) => {
    await applyAiReconstructedSceneGraph(sceneGraph);
  }
});

document.getElementById('btn-live-scan')?.addEventListener('click', () => {
  liveScanner.start();
});

// --- 10. Uploaded Video -> AI Backend 3D Reconstruction Studio ---
const videoReconDialog = document.getElementById('video-recon-dialog');
const videoFileInput = document.getElementById('video-file-input');
const reconProgressBox = document.getElementById('video-recon-progress-box');
const reconPreviewImg = document.getElementById('recon-frame-preview');
const reconStageText = document.getElementById('recon-stage-text');
const reconProgressFill = document.getElementById('recon-progress-fill');
const reconMetricsSummary = document.getElementById('recon-metrics-summary');
const reconCaptureDiagEl = document.getElementById('recon-capture-diag');

const reconSettingsDetails = document.getElementById('recon-settings-details');
const cfgProfileEl = document.getElementById('cfg-profile');
const cfgHfovEl = document.getElementById('cfg-hfov');
const cfgCamHeightEl = document.getElementById('cfg-cam-height');
const cfgInitPitchEl = document.getElementById('cfg-init-pitch');
const cfgRangeMEl = document.getElementById('cfg-range-m');
const btnResetScanSettings = document.getElementById('btn-reset-scan-settings');
const reconSettingsErrorEl = document.getElementById('recon-settings-error');

const reconReportDialog = document.getElementById('recon-report-dialog');
const reconReportBody = document.getElementById('recon-report-body');
const btnOpenReconReport = document.getElementById('btn-open-recon-report');
const btnCloseReconReport = document.getElementById('btn-close-recon-report');

let lastReconReportData = null;

function applyScanSettingsToInputs(settings) {
  if (!cfgHfovEl) return;
  cfgProfileEl.value = settings.profile || DEFAULT_SCAN_SETTINGS.profile;
  cfgHfovEl.value = settings.hfov_deg;
  cfgCamHeightEl.value = settings.cam_height_m;
  cfgInitPitchEl.value = settings.init_pitch_deg;
  cfgRangeMEl.value = settings.range_m;
}

function readScanSettingsFromInputs() {
  return {
    profile: cfgProfileEl?.value || DEFAULT_SCAN_SETTINGS.profile,
    hfov_deg: Number(cfgHfovEl?.value),
    cam_height_m: Number(cfgCamHeightEl?.value),
    init_pitch_deg: Number(cfgInitPitchEl?.value),
    range_m: Number(cfgRangeMEl?.value)
  };
}

function validateAndPersistScanSettings() {
  const check = validateScanSettings(readScanSettingsFromInputs());
  if (!reconSettingsErrorEl) return check;
  if (!check.valid) {
    reconSettingsErrorEl.textContent = check.errors[0];
    reconSettingsErrorEl.classList.remove('hidden');
  } else {
    reconSettingsErrorEl.textContent = '';
    reconSettingsErrorEl.classList.add('hidden');
    saveScanSettings(check.normalized);
  }
  return check;
}

applyScanSettingsToInputs(loadScanSettings());

cfgProfileEl?.addEventListener('change', () => {
  if (cfgProfileEl.value === 'default_smartphone') {
    applyScanSettingsToInputs(DEFAULT_SCAN_SETTINGS);
  }
  validateAndPersistScanSettings();
});

[cfgHfovEl, cfgCamHeightEl, cfgInitPitchEl, cfgRangeMEl].forEach((el) => {
  el?.addEventListener('input', () => {
    if (cfgProfileEl) cfgProfileEl.value = 'custom';
    validateAndPersistScanSettings();
  });
});

btnResetScanSettings?.addEventListener('click', () => {
  applyScanSettingsToInputs(DEFAULT_SCAN_SETTINGS);
  validateAndPersistScanSettings();
});

function updateReconstructionReport(sceneGraph, captureSummary = null, openModal = false) {
  lastReconReportData = buildReconstructionReportData(sceneGraph, captureSummary);
  if (reconReportBody) {
    reconReportBody.innerHTML = formatReconstructionReportHtml(lastReconReportData);
  }
  if (openModal && reconReportDialog && !reconReportDialog.open) {
    reconReportDialog.showModal();
  }
}

btnOpenReconReport?.addEventListener('click', () => {
  if (reconReportBody && lastReconReportData) {
    reconReportBody.innerHTML = formatReconstructionReportHtml(lastReconReportData);
  }
  reconReportDialog?.showModal();
});

btnCloseReconReport?.addEventListener('click', () => {
  reconReportDialog?.close();
});

document.getElementById('btn-video-to-3d').addEventListener('click', () => {
  videoReconDialog.showModal();
});

document.getElementById('btn-close-video-recon').addEventListener('click', () => {
  videoReconDialog.close();
});

document.getElementById('btn-load-sample-test-scan')?.addEventListener('click', async () => {
  showToast('⏳ Loading sample reconstruction…');
  try {
    const resp = await fetch('./test/slam_scene.json');
    if (!resp.ok) throw new Error(`HTTP ${resp.status} — sample scene file not found`);
    const sceneGraph = await resp.json();

    // Validate before rendering
    const { valid, errors } = validateSceneGraph(sceneGraph);
    if (!valid) {
      showToast(`❌ Sample scene invalid: ${errors[0]}`);
      console.error('[Sample] Validation errors:', errors);
      return;
    }
    if (!isSceneUsable(sceneGraph)) {
      showToast('❌ Sample scene has insufficient data to display.');
      return;
    }

    videoReconDialog.close();
    await applyAiReconstructedSceneGraph(sceneGraph, /* isSample */ true);
    updateReconstructionReport(sceneGraph, null, false);
    showToast('✅ Sample reconstruction loaded! This is a pre-built example scene.');
  } catch (err) {
    showToast(`❌ Could not load sample scene: ${err.message}`);
    console.error('[Sample] Load error:', err);
  }
});

videoFileInput.addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;

  const cfgCheck = validateAndPersistScanSettings();
  if (!cfgCheck.valid) {
    if (reconSettingsDetails) reconSettingsDetails.open = true;
    showToast(`❌ Invalid scan settings: ${cfgCheck.errors[0]}`);
    e.target.value = '';
    return;
  }
  const scanConfig = cfgCheck.normalized;

  reconProgressBox.classList.remove('hidden');
  if (reconCaptureDiagEl) {
    reconCaptureDiagEl.classList.add('hidden');
    reconCaptureDiagEl.innerHTML = '';
  }
  reconProgressFill.style.width = '5%';
  reconStageText.textContent = 'Preparing your video…';

  try {
    const url = URL.createObjectURL(file);
    const vid = document.createElement('video');
    vid.src = url;
    vid.muted = true;
    vid.playsInline = true;

    await new Promise((res, rej) => {
      vid.onloadedmetadata = () => res();
      vid.onerror = () => rej(new Error('Could not decode video file'));
    });

    const duration = Math.min(vid.duration || 10, 26);
    // Dense, overlapping frames (~3 FPS, max 80). Large gaps between frames break feature tracking,
    // so we cap the analysed clip length instead of thinning frames out.
    const numSamples = Math.min(80, Math.max(18, Math.floor(duration * 3)));

    const vw = vid.videoWidth || 512;
    const vh = vid.videoHeight || 384;
    const snapW = 512;
    const snapH = Math.max(200, Math.round((snapW * vh) / vw) & ~1);
    const snapCanvas = document.createElement('canvas');
    snapCanvas.width = snapW;
    snapCanvas.height = snapH;
    const snapCtx = snapCanvas.getContext('2d');

    const frames = [];
    const frameStats = [];
    let prevLuma = null;
    for (let i = 0; i < numSamples; i++) {
      await new Promise((r) => {
        vid.onseeked = () => r();
        vid.currentTime = ((i + 0.5) / numSamples) * duration;
      });

      snapCtx.drawImage(vid, 0, 0, snapW, snapH);
      const imgData = snapCtx.getImageData(0, 0, snapW, snapH);
      const diag = analyzeFrameCaptureDiagnostics(imgData.data, snapW, snapH, prevLuma);
      prevLuma = diag.lumaArray;
      frameStats.push({
        sharpness: diag.sharpness,
        brightness: diag.brightness,
        contrast: diag.contrast,
        frameDiff: diag.frameDiff
      });
      const b64 = snapCanvas.toDataURL('image/jpeg', 0.80);

      frames.push({
        id: i,
        image_base64: b64,
        yaw_deg: 0.0,
        pitch_deg: 0.0,
        pos_x: 0.0,
        pos_z: 0.0,
        room_hint: 0,
        is_doorway: false,
        sharpness: diag.sharpness
      });

      const pct = Math.round(5 + ((i + 1) / numSamples) * 20);
      reconProgressFill.style.width = `${pct}%`;
      reconPreviewImg.src = b64;
      reconStageText.textContent = `Preparing your video… ${Math.round(((i + 1) / numSamples) * 100)}%`;
    }

    URL.revokeObjectURL(url);

    const captureSummary = summarizeCaptureDiagnostics(frameStats, {
      durationSec: vid.duration || duration,
      width: vw,
      height: vh
    });
    if (reconCaptureDiagEl) {
      const warnList = captureSummary.warnings.length
        ? `<ul>${captureSummary.warnings.map((w) => `<li>${w.message}</li>`).join('')}</ul>`
        : '';
      reconCaptureDiagEl.innerHTML =
        `<div><strong>Capture:</strong> ${captureSummary.width}×${captureSummary.height} • ` +
        `${captureSummary.durationSec}s • Sharpness ${captureSummary.meanSharpness} • ` +
        `Brightness ${captureSummary.meanBrightness}/255</div>${warnList}`;
      reconCaptureDiagEl.classList.remove('hidden');
    }

    let pollInFlight = false;
    let pollFailures = 0;
    const pollTimer = setInterval(async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const pr = await fetch(`${API_BASE}/api/progress`, {
          priority: 'low',
          signal: AbortSignal.timeout(1800)
        });
        if (pr.ok) {
          pollFailures = 0;
          const st = await pr.json();
          if (st.fallback) {
            clearInterval(pollTimer);
            return;
          }
          const scaledPct = Math.min(99, Math.round(25 + (st.percent || 0) * 0.74));
          reconProgressFill.style.width = `${scaledPct}%`;
          reconStageText.textContent = `Building your 3D map… ${scaledPct}%`;
          reconMetricsSummary.textContent = st.detail || '';
        }
      } catch {
        // Stop overlapping background progress polls after 3 consecutive failures
        pollFailures += 1;
        if (pollFailures >= 3) {
          clearInterval(pollTimer);
        }
      } finally {
        pollInFlight = false;
      }
    }, 550);

    let resp;
    try {
      resp = await fetch(`${API_BASE}/api/reconstruct-scan`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          frames,
          hfov_deg: scanConfig.hfov_deg,
          cam_height_m: scanConfig.cam_height_m,
          init_pitch_deg: scanConfig.init_pitch_deg,
          range_m: scanConfig.range_m,
          measure_angles_from_optical_flow: true
        })
      });
    } catch (networkErr) {
      clearInterval(pollTimer);
      reconStageText.textContent = '⚠️ Backend unavailable — trying in-browser reconstruction…';
      reconProgressBox.classList.remove('hidden');
      await liveScanner.startWithVideoFile(file);
      return;
    }

    clearInterval(pollTimer);

    if (!resp.ok) {
      let msg = 'Reconstruction failed on the AI backend';
      try { msg = (await resp.json()).message || msg; } catch {}
      reconStageText.textContent = `❌ ${msg}`;
      showToast(`❌ ${msg}`);
      return;
    }

    const sceneGraph = await resp.json();

    // Validate scene before rendering (H-08 fix)
    const validation = validateSceneGraph(sceneGraph);
    if (!validation.valid) {
      reconStageText.textContent = `❌ Invalid scene data: ${validation.errors[0]}`;
      showToast(`❌ Scene validation failed: ${validation.errors[0]}`);
      console.error('[Reconstruction] Validation errors:', validation.errors);
      return;
    }
    if (!isSceneUsable(sceneGraph)) {
      reconStageText.textContent = '❌ Reconstruction produced insufficient data. Try scanning more of the room.';
      showToast('❌ Reconstruction too sparse. Film slowly and cover more of the room.');
      return;
    }

    const dims = sceneGraph.room_dimensions;
    const splats = sceneGraph.gaussian_splat_count || sceneGraph.gaussian_splats?.count || 0;
    reconProgressFill.style.width = '100%';
    reconStageText.textContent = '✅ 3D map ready!';
    reconMetricsSummary.textContent =
      `Room: ${dims.width_m}m × ${dims.depth_m}m × ${dims.height_m}m`;

    await applyAiReconstructedSceneGraph(sceneGraph);
    setTimeout(() => {
      videoReconDialog.close();
      updateReconstructionReport(sceneGraph, captureSummary, true);
    }, 650);
  } catch (err) {
    reconStageText.textContent = `❌ Error: ${err.message}`;
    showToast(`❌ Reconstruction error: ${err.message}`);
  }
});

// --- 11. Sidebar & Spatial Search UI ---
function renderSidebarPoiList() {
  const listEl = document.getElementById('poi-list');
  const countBadge = document.getElementById('poi-count-badge');
  const filtered = activeCategoryFilter === 'All'
    ? pois
    : pois.filter((p) => p.category === activeCategoryFilter);
  countBadge.textContent = `${filtered.length} POIs`;
  listEl.innerHTML = '';

  if (filtered.length === 0) {
    listEl.innerHTML = `<p class="panel-subtext">No POIs in "${activeCategoryFilter}". Use Tag POI to add one.</p>`;
    return;
  }

  filtered.forEach((poi) => {
    const isActive = activePoi && activePoi.id === poi.id;
    const card = document.createElement('div');
    card.className = `poi-card ${isActive ? 'active' : ''}`;
    card.innerHTML = `
      <div class="poi-info">
        <h4>${poi.name}</h4>
        <p>${poi.category} • (${poi.x.toFixed(1)}, ${poi.z.toFixed(1)})</p>
      </div>
      <div class="poi-actions poi-item-actions">
        <button class="icon-btn btn-route" title="Compute Walking Path">🧭 Route</button>
        <button class="icon-btn btn-jump" title="Jump Straight Here">⚡ Jump</button>
        <button class="icon-btn btn-edit" title="Edit POI">✏️</button>
        <button class="icon-btn btn-del" title="Delete POI">🗑️</button>
      </div>
    `;
    card.querySelector('.btn-route').addEventListener('click', () => navigateToPoi(poi.id));
    card.querySelector('.btn-jump').addEventListener('click', () => teleportToPoi(poi.id));
    card.querySelector('.btn-edit').addEventListener('click', () => {
      editingPoiId = poi.id;
      pendingTagCoords = { x: poi.x, y: poi.y, z: poi.z };
      document.getElementById('poi-dialog-title').textContent = '✏️ Edit Spatial POI';
      document.getElementById('poi-coords-preview').textContent = `3D Coordinates: (${poi.x}, ${poi.y}, ${poi.z})`;
      document.getElementById('poi-name-input').value = poi.name;
      document.getElementById('poi-category-input').value = poi.category || 'Room';
      document.getElementById('poi-desc-input').value = poi.description || '';
      poiDialog.showModal();
    });
    card.querySelector('.btn-del').addEventListener('click', () => {
      if (activePoi && activePoi.id === poi.id) clearNavigationPath();
      pois = pois.filter((p) => p.id !== poi.id);
      savePois();
      rebuildPoiVisuals();
      showToast(`🗑️ Removed "${poi.name}"`);
    });
    listEl.appendChild(card);
  });
}

document.querySelectorAll('#poi-category-filters .cat-chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    activeCategoryFilter = chip.dataset.cat || 'All';
    document.querySelectorAll('#poi-category-filters .cat-chip').forEach((c) => c.classList.remove('active'));
    chip.classList.add('active');
    renderSidebarPoiList();
  });
});

// Mobile Sidebar Drawer Toggle
const sidebarEl = document.getElementById('hud-sidebar');
if (window.innerWidth <= 768) {
  sidebarEl.classList.add('collapsed-mobile');
}
document.getElementById('btn-toggle-sidebar').addEventListener('click', () => {
  sidebarEl.classList.toggle('collapsed-mobile');
});

const searchInput = document.getElementById('poi-search-input');
const searchDropdown = document.getElementById('search-results-dropdown');

searchInput.addEventListener('input', () => {
  const q = searchInput.value.trim().toLowerCase();
  if (!q) {
    searchDropdown.classList.add('hidden');
    return;
  }

  const matches = pois.filter(
    (p) =>
      p.name.toLowerCase().includes(q) ||
      p.category.toLowerCase().includes(q) ||
      (p.description && p.description.toLowerCase().includes(q))
  );

  searchDropdown.innerHTML = '';
  if (matches.length === 0) {
    searchDropdown.innerHTML = `<div class="search-item"><span class="search-item-meta">No matching rooms or items found</span></div>`;
  } else {
    matches.forEach((m) => {
      const row = document.createElement('div');
      row.className = 'search-item';
      row.innerHTML = `
        <div>
          <div class="search-item-title">📍 ${m.name}</div>
          <div class="search-item-meta">${m.category} — ${m.description || ''}</div>
        </div>
        <span class="badge">Jump &amp; Route ↵</span>
      `;
      row.addEventListener('click', () => {
        searchDropdown.classList.add('hidden');
        searchInput.value = m.name;
        teleportToPoi(m.id);
      });
      searchDropdown.appendChild(row);
    });
  }
  searchDropdown.classList.remove('hidden');
});

document.addEventListener('click', (e) => {
  if (!e.target.closest('.search-wrapper')) {
    searchDropdown.classList.add('hidden');
  }
});

// --- 12. Raycasting for Interactive 3D POI Tagging ---
const raycaster = new THREE.Raycaster();
const mouseNDC = new THREE.Vector2();
const poiDialog = document.getElementById('poi-dialog');

renderer.domElement.addEventListener('pointerdown', (e) => {
  if ((!isTagMode && !mapEditMode) || e.button !== 0) return;

  const rect = renderer.domElement.getBoundingClientRect();
  mouseNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  mouseNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouseNDC, camera);
  const hits = raycaster.intersectObjects(interactableMeshes, true);

  if (hits.length > 0) {
    const pt = hits[0].point;
    if (mapEditMode) {
      const targetState = mapEditMode === 'free' ? 0 : 1;
      const ok = pathfinder.setCellStateWorld(pt.x, pt.z, targetState, 0.35);
      showToast(ok
        ? `🗺️ Marked (${pt.x.toFixed(1)}, ${pt.z.toFixed(1)}) as ${mapEditMode === 'free' ? 'Walkable' : 'Blocked'}`
        : '⚠️ Point is outside mapped navigation bounds.');
      return;
    }
    editingPoiId = null;
    pendingTagCoords = {
      x: Number(pt.x.toFixed(2)),
      y: Number(Math.max(1.1, pt.y + 0.5).toFixed(2)),
      z: Number(pt.z.toFixed(2))
    };
    document.getElementById('poi-dialog-title').textContent = '📍 Tag New Spatial POI';
    document.getElementById('poi-coords-preview').textContent =
      `3D Coordinates: (${pendingTagCoords.x}, ${pendingTagCoords.y}, ${pendingTagCoords.z})`;
    document.getElementById('poi-name-input').value = '';
    document.getElementById('poi-desc-input').value = '';
    poiDialog.showModal();
  }
});

document.getElementById('poi-form').addEventListener('submit', (e) => {
  e.preventDefault();
  if (!pendingTagCoords) return;

  const name = document.getElementById('poi-name-input').value.trim();
  const category = document.getElementById('poi-category-input').value;
  const description = document.getElementById('poi-desc-input').value.trim();

  if (!name) return;

  if (editingPoiId) {
    const existing = pois.find((p) => p.id === editingPoiId);
    if (existing) {
      existing.name = name;
      existing.category = category;
      existing.description = description || existing.description;
    }
    editingPoiId = null;
    savePois();
    poiDialog.close();
    rebuildPoiVisuals();
    showToast(`✅ Updated POI: "${name}"`);
    return;
  }

  const newPoi = {
    id: `poi-${Date.now()}`,
    name,
    category,
    description: description || 'User-tagged spatial point of interest',
    ...pendingTagCoords
  };

  pois.push(newPoi);
  savePois();
  poiDialog.close();
  toggleTagMode(false);
  rebuildPoiVisuals();
  navigateToPoi(newPoi.id);
  showToast(`✅ Tagged new POI: "${name}"`);
});

document.getElementById('btn-cancel-poi').addEventListener('click', () => {
  poiDialog.close();
});

function toggleTagMode(forceState) {
  isTagMode = typeof forceState === 'boolean' ? forceState : !isTagMode;
  const btn = document.getElementById('btn-tag-mode');
  btn.classList.toggle('active', isTagMode);
  renderer.domElement.style.cursor = isTagMode ? 'crosshair' : 'default';
  if (isTagMode) {
    showToast('📍 Tag Mode ON: Click any room, wall, or furniture in the 3D model to label it');
  }
}

document.getElementById('btn-tag-mode').addEventListener('click', () => toggleTagMode());

// --- 13. First-Person WASD + Mobile Touch D-Pad Movement ---
const moveKeys = { forward: false, backward: false, left: false, right: false, sprint: false };

document.querySelectorAll('.dpad-btn').forEach((btn) => {
  const dir = btn.dataset.dir;
  const startMove = (e) => {
    e.preventDefault();
    moveKeys[dir] = true;
  };
  const stopMove = (e) => {
    e.preventDefault();
    moveKeys[dir] = false;
  };
  btn.addEventListener('pointerdown', startMove);
  btn.addEventListener('pointerup', stopMove);
  btn.addEventListener('pointerleave', stopMove);
  btn.addEventListener('pointercancel', stopMove);
});

document.getElementById('btn-first-person').addEventListener('click', () => {
  if (isFirstPerson) {
    fpControls.unlock();
  } else {
    camera.position.copy(playerPos);
    if (typeof document.body.requestPointerLock === 'function') {
      fpControls.lock();
    } else {
      isFirstPerson = true;
      avatarGroup.visible = false;
      showToast('🎮 First-Person View Active (Use Touch D-Pad to Walk)');
    }
  }
});

fpControls.addEventListener('lock', () => {
  isFirstPerson = true;
  orbitControls.enabled = false;
  avatarGroup.visible = false;
  document.getElementById('crosshair').classList.remove('hidden');
  document.getElementById('btn-first-person').textContent = '🔓 Exit Walk (ESC)';
});

fpControls.addEventListener('unlock', () => {
  isFirstPerson = false;
  orbitControls.enabled = true;
  avatarGroup.visible = true;
  document.getElementById('crosshair').classList.add('hidden');
  document.getElementById('btn-first-person').textContent = '🎮 Walk (WASD)';
  camera.position.set(playerPos.x, playerPos.y + 4.5, playerPos.z + 5.5);
  orbitControls.target.set(playerPos.x, 1.0, playerPos.z);
});

window.addEventListener('keydown', (e) => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) {
    if (e.key === 'Escape') document.activeElement.blur();
    return;
  }

  switch (e.code) {
    case 'KeyW':
    case 'ArrowUp':
      moveKeys.forward = true;
      break;
    case 'KeyS':
    case 'ArrowDown':
      moveKeys.backward = true;
      break;
    case 'KeyA':
    case 'ArrowLeft':
      moveKeys.left = true;
      break;
    case 'KeyD':
    case 'ArrowRight':
      moveKeys.right = true;
      break;
    case 'ShiftLeft':
    case 'ShiftRight':
      moveKeys.sprint = true;
      break;
    case 'Slash':
      e.preventDefault();
      searchInput.focus();
      break;
    case 'KeyT':
      toggleTagMode();
      break;
  }
});

window.addEventListener('keyup', (e) => {
  switch (e.code) {
    case 'KeyW':
    case 'ArrowUp':
      moveKeys.forward = false;
      break;
    case 'KeyS':
    case 'ArrowDown':
      moveKeys.backward = false;
      break;
    case 'KeyA':
    case 'ArrowLeft':
      moveKeys.left = false;
      break;
    case 'KeyD':
    case 'ArrowRight':
      moveKeys.right = false;
      break;
    case 'ShiftLeft':
    case 'ShiftRight':
      moveKeys.sprint = false;
      break;
  }
});

document.getElementById('btn-auto-walk').addEventListener('click', () => {
  if (!pathCurve) return;
  isAutoWalking = !isAutoWalking;
  autoWalkProgress = 0;
  document.getElementById('btn-auto-walk').textContent = isAutoWalking
    ? '⏸️ Pause Walk'
    : '🚶 Auto-Walk Path';
});

document.getElementById('btn-teleport-dest').addEventListener('click', () => {
  if (activePoi) teleportToPoi(activePoi.id);
});

document.getElementById('btn-clear-nav').addEventListener('click', () => {
  clearNavigationPath();
});

// --- 14. Custom Scaniverse / Polycam .GLB / .PLY Scan Loader & Restore Default ---
const uploadDialog = document.getElementById('upload-dialog');
document.getElementById('btn-load-scaniverse')?.addEventListener('click', () => {
  uploadDialog.showModal();
});
document.getElementById('btn-open-load-glb').addEventListener('click', () => {
  videoReconDialog.close();
  uploadDialog.showModal();
});
document.getElementById('btn-close-upload').addEventListener('click', () => uploadDialog.close());

function restoreDefaultDigitalTwin() {
  scene.remove(currentModelGroup);
  disposeSceneGroup(currentModelGroup);
  pathfinder.resetForDimensions(36, 36, 0.25);
  const built = buildDefaultDigitalTwin(scene, pathfinder);
  syncManualObstaclesTo3D();
  mapEditor?.setEnvKey('sandbox');
  currentModelGroup = built.rootGroup;
  interactableMeshes = built.interactableMeshes;
  pois = structuredClone(DEFAULT_POIS);
  savePois();
  playerPos.set(0, EYE_HEIGHT, 7.6);
  updateEnvironmentPill('sandbox');
  rebuildPoiVisuals();
  navigateToPoi('poi-meeting-4');
  showToast('🔄 Restored default Namma Space Digital Twin');
}

document.getElementById('btn-restore-default-from-vid').addEventListener('click', () => {
  restoreDefaultDigitalTwin();
  videoReconDialog.close();
});

document.getElementById('btn-reset-demo-scene').addEventListener('click', () => {
  restoreDefaultDigitalTwin();
  uploadDialog.close();
});

document.getElementById('model-file-input').addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (!file) return;

  const url = URL.createObjectURL(file);
  const ext = file.name.split('.').pop().toLowerCase();

  if (ext === 'glb' || ext === 'gltf') {
    const loader = new GLTFLoader();
    loader.load(url, (gltf) => {
      URL.revokeObjectURL(url); // H-05 fix: release object URL after load
      scene.remove(currentModelGroup);
      currentModelGroup = gltf.scene;

      // Auto-center X/Z and align lowest floor vertex to Y = 0 (Scaniverse / Polycam standard)
      const box = new THREE.Box3().setFromObject(currentModelGroup);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      currentModelGroup.position.set(-center.x, -box.min.y, -center.z);
      currentModelGroup.updateMatrixWorld(true);

      interactableMeshes = [];
      currentModelGroup.traverse((child) => {
        if (child.isMesh) {
          child.castShadow = true;
          child.receiveShadow = true;
          interactableMeshes.push(child);
        }
      });

      scene.add(currentModelGroup);
      rebuildOccupancyFromCustomModel(currentModelGroup, pathfinder);

      const w = Number(size.x.toFixed(2));
      const d = Number(size.z.toFixed(2));
      const h = Number(size.y.toFixed(2));
      const area = Number((w * d).toFixed(1));

      pois = [
        {
          id: 'poi-scaniverse-center',
          name: `Scaniverse Center (${w}m × ${d}m)`,
          category: 'Room',
          description: `Imported 3D Mesh "${file.name}" (${area} m²)`,
          x: 0,
          y: 1.2,
          z: 0
        }
      ];
      savePois();
      rebuildPoiVisuals();

      playerPos.set(0, EYE_HEIGHT, Math.min(4.0, d * 0.35));
      camera.position.set(0, Math.max(4.5, h * 1.4), Math.max(5.5, d * 0.75));
      orbitControls.target.set(0, 1.0, 0);

      const subtitleEl = document.querySelector('.subtitle');
      if (subtitleEl) {
        subtitleEl.textContent = `📦 [SCANIVERSE MESH] Measured: ${w}m × ${d}m × ${h}m (${area} m²) • Click "📍 Tag POI" to label rooms & items`;
      }

      uploadDialog.close();
      showToast(`✅ Loaded Scaniverse 3D Mesh "${file.name}" (${w}m × ${d}m)! Click "📍 Tag POI" to add markers.`);
    });
  } else if (ext === 'ply') {
    const loader = new PLYLoader();
    loader.load(url, (geometry) => {
      geometry.computeVertexNormals();
      geometry.computeBoundingBox();
      const box = geometry.boundingBox;
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      geometry.translate(-center.x, -box.min.y, -center.z);

      scene.remove(currentModelGroup);
      const mat = new THREE.PointsMaterial({
        size: 0.045,
        vertexColors: geometry.hasAttribute('color')
      });
      const points = new THREE.Points(geometry, mat);
      currentModelGroup = new THREE.Group();
      currentModelGroup.add(points);

      // Add an invisible raycast floor plane so user can still click to Tag POIs on Point Clouds!
      const hitFloor = new THREE.Mesh(
        new THREE.PlaneGeometry(size.x * 1.2, size.z * 1.2),
        new THREE.MeshBasicMaterial({ visible: false })
      );
      hitFloor.rotation.x = -Math.PI / 2;
      currentModelGroup.add(hitFloor);
      interactableMeshes = [hitFloor];

      scene.add(currentModelGroup);
      uploadDialog.close();
      showToast(`✅ Loaded Scaniverse 3D Point Cloud "${file.name}" (${size.x.toFixed(1)}m × ${size.z.toFixed(1)}m)!`);
    });
  }
});

// --- 15. SOP Modal & Native Dialog Fallback ---
const sopDialog = document.getElementById('sop-dialog');
document.getElementById('btn-sop-modal').addEventListener('click', () => sopDialog.showModal());
document.getElementById('btn-close-sop').addEventListener('click', () => sopDialog.close());

document.getElementById('btn-export-pois').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(pois, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'namma_space_pois.json';
  a.click();
});

document.querySelectorAll('dialog.modal-dialog').forEach((dialog) => {
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    dialog.addEventListener('click', (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const isDialogContent =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (isDialogContent) return;
      dialog.close();
    });
  }
});

// --- 16. Mobile Camera AR Navigation (Bonus Deliverable) ---
const arController = new ARNavigationController({
  overlayEl: document.getElementById('ar-overlay'),
  videoEl: document.getElementById('ar-camera-video'),
  canvasEl: document.getElementById('ar-hud-canvas'),
  directionEl: document.getElementById('ar-direction-banner'),
  subInfoEl: document.getElementById('ar-sub-info')
});

document.getElementById('btn-ar-mode').addEventListener('click', () => {
  if (!activePoi && pois.length > 0) {
    navigateToPoi(pois[0].id);
  }
  arController.start(() => {
    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    const playerYaw = Math.atan2(-forward.x, -forward.z);
    return {
      playerPos,
      playerYaw,
      path: currentPathPoints,
      activePoi
    };
  });
});

document.getElementById('btn-exit-ar').addEventListener('click', () => {
  arController.stop();
});

// --- 17. 2D Top-Down Occupancy & Pathfinding Radar Minimap ---
const minimapCanvas = document.getElementById('minimap-canvas');
const minimapCtx = minimapCanvas.getContext('2d');
const coordsLabel = document.getElementById('player-coords');

function drawMinimap() {
  const cw = minimapCanvas.width;
  const ch = minimapCanvas.height;
  minimapCtx.clearRect(0, 0, cw, ch);

  const scaleX = cw / pathfinder.widthMeters;
  const scaleZ = ch / pathfinder.depthMeters;

  const toCanvasX = (wx) => (wx - (pathfinder.originX || 0) + pathfinder.widthMeters / 2) * scaleX;
  const toCanvasY = (wz) => (wz - (pathfinder.originZ || 0) + pathfinder.depthMeters / 2) * scaleZ;

  // Render occupancy grid cells (0=FREE, 1=OCCUPIED, 2=UNKNOWN)
  const cellW = cw / pathfinder.cols;
  const cellH = ch / pathfinder.rows;
  for (let r = 0; r < pathfinder.rows; r++) {
    for (let c = 0; c < pathfinder.cols; c++) {
      const st = pathfinder.grid[r * pathfinder.cols + c];
      if (st === 0) {
        minimapCtx.fillStyle = '#162032';
      } else if (st === 1) {
        minimapCtx.fillStyle = '#475569';
      } else {
        minimapCtx.fillStyle = '#090e1a';
      }
      minimapCtx.fillRect(c * cellW, r * cellH, Math.ceil(cellW), Math.ceil(cellH));
    }
  }

  if (currentPathPoints.length > 1) {
    minimapCtx.strokeStyle = '#22c55e';
    minimapCtx.lineWidth = 3;
    minimapCtx.beginPath();
    currentPathPoints.forEach((pt, idx) => {
      const px = toCanvasX(pt.x);
      const py = toCanvasY(pt.z);
      if (idx === 0) minimapCtx.moveTo(px, py);
      else minimapCtx.lineTo(px, py);
    });
    minimapCtx.stroke();
  }

  pois.forEach((poi) => {
    const px = toCanvasX(poi.x);
    const py = toCanvasY(poi.z);
    minimapCtx.fillStyle = activePoi && activePoi.id === poi.id ? '#22c55e' : '#f59e0b';
    minimapCtx.beginPath();
    minimapCtx.arc(px, py, 4.5, 0, Math.PI * 2);
    minimapCtx.fill();
  });

  const userX = toCanvasX(playerPos.x);
  const userY = toCanvasY(playerPos.z);

  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  const angle = Math.atan2(forward.z, forward.x);

  minimapCtx.fillStyle = 'rgba(56, 189, 248, 0.25)';
  minimapCtx.beginPath();
  minimapCtx.moveTo(userX, userY);
  minimapCtx.arc(userX, userY, 24, angle - 0.5, angle + 0.5);
  minimapCtx.closePath();
  minimapCtx.fill();

  minimapCtx.fillStyle = '#38bdf8';
  minimapCtx.beginPath();
  minimapCtx.arc(userX, userY, 5, 0, Math.PI * 2);
  minimapCtx.fill();
  minimapCtx.strokeStyle = '#ffffff';
  minimapCtx.lineWidth = 1.5;
  minimapCtx.stroke();

  coordsLabel.textContent = `${localisation.getStatusLabel()} • X: ${playerPos.x.toFixed(1)}m, Z: ${playerPos.z.toFixed(1)}m`;
}

// --- 18. Toast Helper ---
let toastTimer = null;
function showToast(msg) {
  const banner = document.getElementById('toast-banner');
  banner.textContent = msg;
  banner.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => banner.classList.add('hidden'), 3800);
}

// --- 19. Main Animation & Physics Loop ---
const clock = new THREE.Clock();

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  const elapsed = clock.getElapsedTime();

  const speed = (moveKeys.sprint ? 5.6 : 3.2) * dt;
  const isMoving =
    moveKeys.forward || moveKeys.backward || moveKeys.left || moveKeys.right;

  if (isMoving) {
    isAutoWalking = false;
    const forward = new THREE.Vector3();
    camera.getWorldDirection(forward);
    forward.y = 0;
    forward.normalize();

    const right = new THREE.Vector3().crossVectors(forward, new THREE.Vector3(0, 1, 0)).normalize();

    const moveVec = new THREE.Vector3();
    if (moveKeys.forward) moveVec.add(forward);
    if (moveKeys.backward) moveVec.sub(forward);
    if (moveKeys.right) moveVec.add(right);
    if (moveKeys.left) moveVec.sub(right);
    moveVec.normalize().multiplyScalar(speed);

    const nextX = playerPos.x + moveVec.x;
    const nextZ = playerPos.z + moveVec.z;

    if (pathfinder.isWorldPointWalkable(nextX, nextZ)) {
      playerPos.x = nextX;
      playerPos.z = nextZ;
    } else if (pathfinder.isWorldPointWalkable(nextX, playerPos.z)) {
      playerPos.x = nextX;
    } else if (pathfinder.isWorldPointWalkable(playerPos.x, nextZ)) {
      playerPos.z = nextZ;
    }

    if (isFirstPerson) {
      camera.position.set(playerPos.x, EYE_HEIGHT, playerPos.z);
    } else {
      camera.position.x += moveVec.x;
      camera.position.z += moveVec.z;
      orbitControls.target.set(playerPos.x, 1.0, playerPos.z);
    }
  }

  if (isAutoWalking && pathCurve) {
    const pathLen = pathCurve.getLength();
    autoWalkProgress += (2.8 * dt) / Math.max(1, pathLen);

    if (autoWalkProgress >= 1) {
      autoWalkProgress = 1;
      isAutoWalking = false;
      document.getElementById('btn-auto-walk').textContent = '🚶 Auto-Walk Path';
      showToast(`🎉 Reached destination: ${activePoi?.name || 'POI'}`);
    }

    const pt = pathCurve.getPointAt(autoWalkProgress);
    const lookPt = pathCurve.getPointAt(Math.min(1, autoWalkProgress + 0.06));
    playerPos.set(pt.x, EYE_HEIGHT, pt.z);

    if (isFirstPerson) {
      camera.position.copy(playerPos);
      camera.lookAt(lookPt.x, EYE_HEIGHT, lookPt.z);
    } else {
      orbitControls.target.set(pt.x, 1.0, pt.z);
    }
  }

  if (cameraTransition) {
    cameraTransition.progress += dt * 2.2;
    const t = Math.min(1, cameraTransition.progress);
    const ease = 1 - Math.pow(1 - t, 3);
    camera.position.lerpVectors(cameraTransition.startPos, cameraTransition.endPos, ease);
    orbitControls.target.lerpVectors(cameraTransition.startTarget, cameraTransition.endTarget, ease);
    if (t >= 1) cameraTransition = null;
  }

  if (pathCurve && chevronMeshes.length > 0) {
    chevronMeshes.forEach((cone) => {
      const u = (cone.userData.baseOffset + elapsed * 0.18) % 1;
      const pos = pathCurve.getPointAt(u);
      const tangent = pathCurve.getTangentAt(u);
      cone.position.set(pos.x, 0.16, pos.z);
      cone.lookAt(pos.x + tangent.x, 0.16, pos.z + tangent.z);
    });
  }

  avatarGroup.position.set(playerPos.x, 0, playerPos.z);
  if (!isFirstPerson) orbitControls.update();

  updatePoiScreenLabels();
  drawMinimap();
  renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// --- 20. Phase 2.4 Viewer Toolbar, Map Editor, Minimap Toggle & Mobile Bar ---
const layerState = { mesh: true, pointCloud: true, trajectory: true, pois: true, referenceGrid: true };

function bindLayerBtn(id, key, onToggle) {
  const btn = document.getElementById(id);
  if (!btn) return;
  btn.addEventListener('click', () => {
    layerState[key] = !layerState[key];
    btn.classList.toggle('active', layerState[key]);
    if (onToggle) {
      onToggle(layerState[key]);
    } else {
      setSceneLayerVisibility(currentModelGroup, { [key]: layerState[key] });
    }
  });
}

bindLayerBtn('btn-layer-mesh', 'mesh');
bindLayerBtn('btn-layer-points', 'pointCloud');
bindLayerBtn('btn-layer-traj', 'trajectory');
bindLayerBtn('btn-layer-grid', 'referenceGrid');
bindLayerBtn('btn-layer-pois', 'pois', (vis) => {
  labelsVisible = vis;
  poiMeshGroup.visible = vis;
});

document.getElementById('btn-cam-fit')?.addEventListener('click', () => fitCameraToModel('iso'));
document.getElementById('btn-cam-top')?.addEventListener('click', () => fitCameraToModel('top'));
document.getElementById('btn-cam-reset')?.addEventListener('click', () => fitCameraToModel('iso'));

const btnMapFree = document.getElementById('btn-map-free');
const btnMapBlock = document.getElementById('btn-map-block');
function setMapEditMode(mode) {
  mapEditMode = mapEditMode === mode ? null : mode;
  btnMapFree?.classList.toggle('active-tool', mapEditMode === 'free');
  btnMapBlock?.classList.toggle('active-tool', mapEditMode === 'block');
  if (mapEditMode) toggleTagMode(false);
  renderer.domElement.style.cursor = mapEditMode ? 'cell' : (isTagMode ? 'crosshair' : 'default');
  if (mapEditMode) {
    showToast(`🗺️ Map Edit: Click 3D floor to mark ${mapEditMode === 'free' ? 'Walkable (FREE)' : 'Blocked (OCCUPIED)'}`);
  }
}
btnMapFree?.addEventListener('click', () => setMapEditMode('free'));
btnMapBlock?.addEventListener('click', () => setMapEditMode('block'));
document.getElementById('btn-map-undo')?.addEventListener('click', () => {
  if (pathfinder.undoLastEdit()) {
    showToast('↶ Undid last navigation map edit');
  } else {
    showToast('Nothing to undo');
  }
});
document.getElementById('chk-allow-unknown')?.addEventListener('change', (e) => {
  allowUnknownPaths = Boolean(e.target.checked);
  if (activePoi) navigateToPoi(activePoi.id);
});

const minimapPanel = document.getElementById('minimap-panel');
const btnToggleMinimap = document.getElementById('btn-toggle-minimap');
if (window.innerWidth <= 768 && minimapPanel) {
  minimapPanel.classList.add('collapsed');
  if (btnToggleMinimap) btnToggleMinimap.textContent = '▴';
}
btnToggleMinimap?.addEventListener('click', () => {
  if (!minimapPanel) return;
  const collapsed = minimapPanel.classList.toggle('collapsed');
  btnToggleMinimap.textContent = collapsed ? '▴' : '▾';
});

document.getElementById('mob-btn-scan')?.addEventListener('click', () => document.getElementById('btn-live-scan')?.click());
document.getElementById('mob-btn-video')?.addEventListener('click', () => document.getElementById('btn-video-to-3d')?.click());
document.getElementById('mob-btn-pois')?.addEventListener('click', () => sidebarEl.classList.toggle('collapsed-mobile'));
document.getElementById('mob-btn-map')?.addEventListener('click', () => btnToggleMinimap?.click());
document.getElementById('mob-btn-walk')?.addEventListener('click', () => document.getElementById('btn-first-person')?.click());

document.querySelector('.dpad-stop')?.addEventListener('click', () => {
  isAutoWalking = false;
  moveKeys.forward = moveKeys.backward = moveKeys.left = moveKeys.right = false;
  showToast('⏹️ Movement stopped');
});

// --- 21. Phase 2.5 Dedicated 2D Map Editor, 3D Obstacle Sync & Localisation ---
const localisation = new LocalisationManager({ x: playerPos.x, y: playerPos.y, z: playerPos.z });
const manualObstacles3DGroup = new THREE.Group();
manualObstacles3DGroup.name = 'ManualObstacles3D';
scene.add(manualObstacles3DGroup);

function syncManualObstaclesTo3D() {
  while (manualObstacles3DGroup.children.length > 0) {
    const ch = manualObstacles3DGroup.children[0];
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) ch.material.dispose();
    manualObstacles3DGroup.remove(ch);
  }
  for (const obs of pathfinder.manualObstacles || []) {
    const w = Math.max(0.2, obs.maxX - obs.minX);
    const d = Math.max(0.2, obs.maxZ - obs.minZ);
    const h = 1.2;
    const box = new THREE.Mesh(
      new THREE.BoxGeometry(w, h, d),
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.45, roughness: 0.6 })
    );
    box.position.set((obs.minX + obs.maxX) / 2, h / 2, (obs.minZ + obs.maxZ) / 2);
    manualObstacles3DGroup.add(box);
  }
}

const mapEditor = new MapEditor2D({
  pathfinder,
  getPois: () => pois,
  onSelectPoi: (poiId) => navigateToPoi(poiId),
  onMapChanged: () => {
    syncManualObstaclesTo3D();
    if (activePoi) navigateToPoi(activePoi.id);
  },
  onStatus: (msg) => showToast(msg)
});

document.getElementById('btn-open-map-editor')?.addEventListener('click', () => {
  mapEditor.open();
});

rebuildPoiVisuals();
navigateToPoi('poi-meeting-4');
animate();
