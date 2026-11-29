/**
 * Namma Space - Split-Screen Live RGB-D SLAM Engine (`src/liveScanner.js`)
 * =========================================================================
 * Implements the Syntheta-style Real-Time Split-Screen RGB-D SLAM Scanner:
 *   - TOP PANE (`SLAM | map + trajectory`):
 *       Live Three.js 3D viewport accumulating up to 450,000 crisp RGB-D 3D map points
 *       in real time as you roam around the room, complete with:
 *         • White 3D Wireframe Camera Frustum Pyramid + Pink Camera Center Dot (`0xff2a85`)
 *         • Cyan 3D Camera Trajectory Path (`0x38bdf8`) tracking `m travelled`
 *         • Sub-pixel Halton jittered point accumulation so the longer you hold the camera
 *           on any object or wall, the denser, sharper, and more complete the 3D model becomes!
 *   - BOTTOM PANE (`ego`):
 *       Live camera video stream with `ego` badge, live `00:24` timer, and roaming controls.
 *   - AI BACKEND CALIBRATION (`/api/slam-depth`):
 *       Continuously queries `pipeline/server.py` (`MiDaS_small` + KLT 3D Registration
 *       + `YOLOv8n`) in the background to refine metric depth and detect 3D POIs.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const GRID_W = 64;
const GRID_H = 48;
const MAX_MAP_POINTS = 450000;
const SCAN_TARGET_POINTS = 120000; // point count at which the scan progress bar reads 100%
const API_BASE = (typeof import.meta !== 'undefined' && import.meta.env?.VITE_API_BASE_URL) || '';

export class LiveGuidedScanner {
  constructor({ onComplete, onStatus }) {
    this.onComplete = onComplete;
    this.onStatus = onStatus || (() => {});

    this.overlay = document.getElementById('live-scanner-overlay');
    this.mapContainer = document.getElementById('slam-map-container');
    this.video = document.getElementById('scanner-video');
    this.hudCanvas = document.getElementById('scanner-hud-canvas');

    this.timeValEl = document.getElementById('slam-time-val');
    this.pointsValEl = document.getElementById('slam-points-val');
    this.distValEl = document.getElementById('slam-dist-val');
    this.egoTimerEl = document.getElementById('ego-timer-text');

    this.roomBadge = document.getElementById('scanner-room-badge');
    this.sectorCountEl = document.getElementById('scanner-sector-count');
    this.instructionEl = document.getElementById('scanner-instruction');
    this.btnScanMode = document.getElementById('btn-scan-mode');
    this.btnSnapManual = document.getElementById('btn-snap-manual');
    this.btnRotateSim = document.getElementById('btn-rotate-sim');
    this.btnMarkDoorway = document.getElementById('btn-mark-doorway');
    this.btnFinishScan = document.getElementById('btn-finish-scan');
    this.btnCancel = document.getElementById('btn-cancel-scanner');
    this.fallbackInput = document.getElementById('scanner-fallback-video');

    this.stream = null;
    this.isRunning = false;
    this.isPaused = false;
    this.rafId = null;

    // Room wall scale presets (2.8m compact room, 3.4m standard room, 4.6m large hall)
    this.wallScalePresets = [2.8, 3.4, 4.6];
    this.wallScaleIdx = 1;
    this.wallDistM = this.wallScalePresets[this.wallScaleIdx];

    // Live Camera Pose in 3D World Coordinates (meters & radians)
    this.camPos = new THREE.Vector3(0, 1.28, 0);
    this.camYaw = 0.0;
    this.camPitch = -0.244;
    this.prevFlowGray = null;
    this.initialAlpha = null;
    this.lockedRgbSnapshot = null;

    // Trajectory & Telemetry
    this.startTimeMs = 0;
    this.distanceTravelled = 0.0;
    this.trajectoryPoints = [];
    this.detectedPois = [];
    this.detectedObstacles = [];
    this.surfaceSnapFrames = [];
    this.lastSnapTimeMs = 0;

    // Calibrated 64x48 Depth Grid (updated continuously by Python MiDaS + local relief)
    this.currentDepthGrid = new Float32Array(GRID_W * GRID_H);
    this.hasBackendDepth = false;
    this.backendBusy = false;
    this.lastBackendCallMs = 0;
    this.backendRetryAfterMs = 0;
    this.lastPointEmitMs = 0;
    this.emitPassIndex = 0;

    // Offscreen capture canvases
    this.captureCanvas = document.createElement('canvas');
    this.captureCanvas.width = 384;
    this.captureCanvas.height = 288;
    this.captureCtx = this.captureCanvas.getContext('2d', { willReadFrequently: true });

    this.flowCanvas = document.createElement('canvas');
    this.flowCanvas.width = 64;
    this.flowCanvas.height = 48;
    this.flowCtx = this.flowCanvas.getContext('2d', { willReadFrequently: true });

    // Three.js Split-Screen Top Viewport Objects
    this.slamRenderer = null;
    this.slamScene = null;
    this.slamCamera = null;
    this.slamControls = null;
    this.followCamMode = true;

    this.pointPositions = new Float32Array(MAX_MAP_POINTS * 3);
    this.pointColors = new Float32Array(MAX_MAP_POINTS * 3);
    this.pointScales = new Float32Array(MAX_MAP_POINTS);
    this.pointFrameIds = new Int32Array(MAX_MAP_POINTS);
    this.pointCount = 0;
    this.writeCursor = 0;
    this.minY = Infinity;
    this.maxY = -Infinity;

    this.pointsGeometry = null;
    this.pointsMesh = null;
    this.frustumGroup = null;
    this.trajectoryLine = null;

    this.minX = -1.5;
    this.maxX = 1.5;
    this.minY = Infinity;
    this.maxY = -Infinity;
    this.minZ = -2.5;
    this.maxZ = 1.0;

    this._initDefaultEnvelopeDepth();
    this._bindEvents();
  }

  _initDefaultEnvelopeDepth() {
    const camHeightM = 1.28;
    const ceilHeightM = 2.65;
    const hfov = (62.0 * Math.PI) / 180.0;
    const vfov = (48.0 * Math.PI) / 180.0;
    const tanH = Math.tan(hfov * 0.5);
    const tanV = Math.tan(vfov * 0.5);

    for (let r = 0; r < GRID_H; r++) {
      const vNorm = (r + 0.5) / GRID_H;
      const ny = (0.5 - vNorm) * 2.0;
      const rayY = ny * tanV - 0.12;

      for (let c = 0; c < GRID_W; c++) {
        const uNorm = (c + 0.5) / GRID_W;
        const nx = (uNorm - 0.5) * 2.0;
        const cornerProfile = 1.0 - 0.16 * Math.pow(Math.abs(nx), 1.35);
        const zWall = this.wallDistM * cornerProfile;
        const zFloor = rayY < -0.045 ? camHeightM / Math.max(0.045, -rayY) : 99.0;
        const zCeil = rayY > 0.06 ? (ceilHeightM - camHeightM) / Math.max(0.06, rayY) : 99.0;
        const zEnv = Math.min(zWall, zFloor, zCeil);
        this.currentDepthGrid[r * GRID_W + c] = Math.max(0.55, Math.min(this.wallDistM * 1.15, zEnv));
      }
    }
  }

  _initSlam3DViewport() {
    if (!this.mapContainer) return;

    // H-04 fix: dispose previous Three.js scene resources on re-init/reset
    if (this.slamScene) {
      this.slamScene.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
          else obj.material.dispose();
        }
      });
    }
    if (this.slamControls) {
      this.slamControls.dispose();
    }

    const width = Math.max(320, this.mapContainer.clientWidth || window.innerWidth);
    const height = Math.max(220, this.mapContainer.clientHeight || Math.round(window.innerHeight * 0.54));

    if (!this.slamRenderer) {
      this.slamRenderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
      this.slamRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.slamContainerResizeHandler = () => {
        if (!this.isRunning || !this.mapContainer || !this.slamRenderer) return;
        const w = Math.max(300, this.mapContainer.clientWidth);
        const h = Math.max(200, this.mapContainer.clientHeight);
        this.slamCamera.aspect = w / h;
        this.slamCamera.updateProjectionMatrix();
        this.slamRenderer.setSize(w, h);
      };
      window.addEventListener('resize', this.slamContainerResizeHandler);
    }

    this.slamRenderer.setSize(width, height);
    this.mapContainer.innerHTML = '';
    this.mapContainer.appendChild(this.slamRenderer.domElement);

    this.slamScene = new THREE.Scene();
    this.slamScene.background = new THREE.Color(0x16161a);

    this.slamCamera = new THREE.PerspectiveCamera(55, width / height, 0.05, 80);
    this.slamCamera.position.set(0.0, 2.55, 1.85);

    this.slamControls = new OrbitControls(this.slamCamera, this.slamRenderer.domElement);
    this.slamControls.enableDamping = true;
    this.slamControls.dampingFactor = 0.08;
    this.slamControls.target.set(0, 1.0, -1.5);
    this.slamControls.addEventListener('start', () => {
      this.followCamMode = false;
    });

    // Subtle dark floor reference grid
    const grid = new THREE.GridHelper(12, 24, 0x2dd4bf, 0x262630);
    grid.position.y = 0.0;
    grid.material.opacity = 0.22;
    grid.material.transparent = true;
    this.slamScene.add(grid);

    // 1. Live Crisp 3D Map Point Cloud BufferGeometry (`MAX_MAP_POINTS = 450,000`)
    this.pointsGeometry = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(this.pointPositions, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const colAttr = new THREE.BufferAttribute(this.pointColors, 3);
    colAttr.setUsage(THREE.DynamicDrawUsage);

    this.pointsGeometry.setAttribute('position', posAttr);
    this.pointsGeometry.setAttribute('color', colAttr);
    this.pointsGeometry.setDrawRange(0, 0);

    const pointsMat = new THREE.PointsMaterial({
      size: 0.017,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: false
    });

    this.pointsMesh = new THREE.Points(this.pointsGeometry, pointsMat);
    this.pointsMesh.frustumCulled = false;
    this.slamScene.add(this.pointsMesh);

    // 2. White 3D Wireframe Camera Frustum Pyramid + Pink Camera Center Dot (`0xff2a85`)
    this.frustumGroup = this._createCameraFrustumVisual();
    this.slamScene.add(this.frustumGroup);

    // 3. Cyan 3D Camera Trajectory Line (`0x38bdf8`) using reusable DynamicDrawUsage buffer (M-02 fix)
    const MAX_TRAJ_POINTS = 2048;
    const trajPositions = new Float32Array(MAX_TRAJ_POINTS * 3);
    const trajGeom = new THREE.BufferGeometry();
    const trajAttr = new THREE.BufferAttribute(trajPositions, 3);
    trajAttr.setUsage(THREE.DynamicDrawUsage);
    trajGeom.setAttribute('position', trajAttr);
    trajGeom.setDrawRange(0, 0);
    const trajMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, linewidth: 2 });
    this.trajectoryLine = new THREE.Line(trajGeom, trajMat);
    this.trajectoryLine.frustumCulled = false;
    this.slamScene.add(this.trajectoryLine);
    this._updateTrajectoryLine();
  }

  _createCameraFrustumVisual() {
    const group = new THREE.Group();

    const fZ = -0.32;
    const fW = 0.21;
    const fH = 0.15;
    const verts = new Float32Array([
      0, 0, 0, -fW, -fH, fZ,
      0, 0, 0,  fW, -fH, fZ,
      0, 0, 0,  fW,  fH, fZ,
      0, 0, 0, -fW,  fH, fZ,
      -fW, -fH, fZ,  fW, -fH, fZ,
       fW, -fH, fZ,  fW,  fH, fZ,
       fW,  fH, fZ, -fW,  fH, fZ,
      -fW,  fH, fZ, -fW, -fH, fZ
    ]);

    const lineGeom = new THREE.BufferGeometry();
    lineGeom.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.92 });
    const frustumLines = new THREE.LineSegments(lineGeom, lineMat);
    group.add(frustumLines);

    const dotGeom = new THREE.SphereGeometry(0.028, 12, 12);
    const dotMat = new THREE.MeshBasicMaterial({ color: 0xff2a85 });
    const centerDot = new THREE.Mesh(dotGeom, dotMat);
    group.add(centerDot);

    return group;
  }

  _bindEvents() {
    this.btnCancel?.addEventListener('click', () => this.stop());

    this.btnScanMode?.addEventListener('click', () => {
      this.wallScaleIdx = (this.wallScaleIdx + 1) % this.wallScalePresets.length;
      this.wallDistM = this.wallScalePresets[this.wallScaleIdx];
      this._initDefaultEnvelopeDepth();
      if (this.btnScanMode) {
        this.btnScanMode.textContent = `📏 Wall: ${this.wallDistM.toFixed(1)}m`;
      }
    });

    this.btnSnapManual?.addEventListener('click', () => {
      const stepM = 0.35;
      const forwardX = -Math.sin(this.camYaw) * stepM;
      const forwardZ = -Math.cos(this.camYaw) * stepM;
      this._advanceCameraPose(forwardX, forwardZ, 0);
    });

    this.btnRotateSim?.addEventListener('click', () => {
      const deg20 = (20 * Math.PI) / 180;
      this._advanceCameraPose(0, 0, -deg20);
    });

    this.btnMarkDoorway?.addEventListener('click', () => {
      this.followCamMode = true;
      if (this.instructionEl) {
        this.instructionEl.textContent = '🎯 Top SLAM viewport locked behind live camera frustum • Roam or hold steady to densify';
      }
    });

    this.btnFinishScan?.addEventListener('click', () => {
      this.finishAndBuild3D();
    });

    window.addEventListener('keydown', (e) => {
      if (!this.isRunning) return;
      if (e.code === 'ArrowUp' || e.code === 'KeyW') {
        this._advanceCameraPose(-Math.sin(this.camYaw) * 0.18, -Math.cos(this.camYaw) * 0.18, 0);
      } else if (e.code === 'ArrowDown' || e.code === 'KeyS') {
        this._advanceCameraPose(Math.sin(this.camYaw) * 0.18, Math.cos(this.camYaw) * 0.18, 0);
      } else if (e.code === 'ArrowLeft' || e.code === 'KeyA') {
        this._advanceCameraPose(0, 0, (8 * Math.PI) / 180);
      } else if (e.code === 'ArrowRight' || e.code === 'KeyD') {
        this._advanceCameraPose(0, 0, -(8 * Math.PI) / 180);
      }
    });

    this.fallbackInput?.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      await this.startWithVideoFile(file);
      e.target.value = '';
    });
  }

  async startWithVideoFile(file) {
    try {
      if (!this.isRunning) {
        this.overlay?.classList.remove('hidden');
        this.isRunning = true;
        this._resetSlamState();
        this._initSlam3DViewport();
      } else {
        this._resetSlamState();
      }
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      this.video.srcObject = null;
      const fileUrl = URL.createObjectURL(file);
      this.video.src = fileUrl;
      this.video.loop = true;
      this.video.muted = true;
      await this.video.play();
      this.startTimeMs = performance.now();
      if (this.instructionEl) {
        this.instructionEl.textContent = `📹 Reconstructing 3D structure from "${file.name}" • Drag top view to orbit 3D model!`;
      }
      if (!this.rafId) {
        this._loop();
      }
    } catch (err) {
      this.onStatus(`Video playback failed: ${err.message}`);
    }
  }

  _resetSlamState() {
    this.camPos.set(0, 1.28, 0);
    this.camYaw = 0.0;
    this.camPitch = -0.244; // -14 deg natural handheld downward pitch
    this.prevFlowGray = null;
    this.initialAlpha = null;
    this.lockedRgbSnapshot = null;

    this.startTimeMs = performance.now();
    this.distanceTravelled = 0.0;
    this.trajectoryPoints = [this.camPos.clone()];
    this.detectedPois = [];
    this.detectedObstacles = [];
    this.surfaceSnapFrames = [];
    this.lastSnapTimeMs = 0;

    this.pointCount = 0;
    this.writeCursor = 0;
    this.emitPassIndex = 0;
    this.hasBackendDepth = false;
    this.followCamMode = true;

    this.minX = -1.5;
    this.maxX = 1.5;
    this.minY = Infinity;
    this.maxY = -Infinity;
    this.minZ = -2.5;
    this.maxZ = 1.0;

    if (this.pointsGeometry) {
      this.pointsGeometry.setDrawRange(0, 0);
    }
    this._initDefaultEnvelopeDepth();
  }

  _updateTrajectoryLine() {
    if (!this.trajectoryLine) return;
    const attr = this.trajectoryLine.geometry.getAttribute('position');
    if (!attr) return;
    const maxPts = Math.floor(attr.array.length / 3);
    const count = Math.min(this.trajectoryPoints.length, maxPts);
    for (let i = 0; i < count; i++) {
      const pt = this.trajectoryPoints[i];
      attr.array[i * 3] = pt.x;
      attr.array[i * 3 + 1] = pt.y;
      attr.array[i * 3 + 2] = pt.z;
    }
    attr.needsUpdate = true;
    this.trajectoryLine.geometry.setDrawRange(0, count >= 2 ? count : 0);
  }

  _advanceCameraPose(dx, dz, dYaw) {
    const dist = Math.hypot(dx, dz);
    this.camPos.x += dx;
    this.camPos.z += dz;
    this.camYaw += dYaw;
    this.distanceTravelled += dist;

    const lastPt = this.trajectoryPoints[this.trajectoryPoints.length - 1];
    if (!lastPt || lastPt.distanceTo(this.camPos) > 0.04) {
      this.trajectoryPoints.push(this.camPos.clone());
      this._updateTrajectoryLine();
    }
  }

  async start() {
    this.overlay?.classList.remove('hidden');
    this.isRunning = true;
    this.isPaused = false;

    this._resetSlamState();
    this._initSlam3DViewport();

    this._orientationHandler = (e) => {
      if (typeof e.alpha === 'number') {
        const rad = (e.alpha * Math.PI) / 180;
        if (this.initialAlpha === null) this.initialAlpha = rad;
        const rawDelta = rad - this.initialAlpha;
        this.camYaw = Math.max(-1.9, Math.min(1.9, rawDelta));
      }
      if (typeof e.beta === 'number') {
        const pitchDeg = Math.max(-28, Math.min(10, e.beta - 82));
        this.camPitch = (pitchDeg * Math.PI) / 180;
      }
    };
    // Gyro/compass yaw is intentionally NOT used: the SLAM server estimates the full 6-DoF pose visually.

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (this.instructionEl) {
        this.instructionEl.textContent = '📱 Tap "📹 Video File" below to reconstruct from a recorded room walk';
      }
      return;
    }

    try {
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: 'environment' },
            width: { ideal: 1280 },
            height: { ideal: 720 }
          },
          audio: false
        });
      } catch {
        this.stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }

      this.video.srcObject = this.stream;
      await this.video.play();
      this._loop();
    } catch (err) {
      if (this.instructionEl) {
        this.instructionEl.textContent = `Camera blocked (${err.message}). Use "📹 Video File" button below.`;
      }
    }
  }

  stop() {
    this.isRunning = false;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this._orientationHandler) {
      window.removeEventListener('deviceorientation', this._orientationHandler, true);
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
    }
    this.overlay?.classList.add('hidden');
  }

  _updateVisualOdometry() {
    if (this.hasBackendDepth) return; // Backend 6-DoF SLAM owns pose once active
    if (!this.video || this.video.readyState < 2) return;
    this.flowCtx.drawImage(this.video, 0, 0, 64, 48);
    const rgba = this.flowCtx.getImageData(0, 0, 64, 48).data;
    const gray = new Float32Array(64 * 48);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j++) {
      gray[j] = 0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2];
    }

    if (this.prevFlowGray) {
      let bestShiftX = 0;
      let bestShiftY = 0;
      let bestSad = Infinity;

      for (let sy = -3; sy <= 3; sy++) {
        for (let sx = -6; sx <= 6; sx++) {
          let sad = 0;
          let count = 0;
          for (let y = 10; y < 38; y += 2) {
            for (let x = 10; x < 54; x += 2) {
              const d = Math.abs(gray[y * 64 + x] - this.prevFlowGray[(y + sy) * 64 + (x + sx)]);
              sad += d;
              count++;
            }
          }
          const avgSad = sad / Math.max(1, count);
          if (avgSad < bestSad) {
            bestSad = avgSad;
            bestShiftX = sx;
            bestShiftY = sy;
          }
        }
      }

      if (bestSad < 32) {
        if (Math.abs(bestShiftX) >= 1 && this.initialAlpha === null) {
          const dYaw = (bestShiftX / 64.0) * ((62.0 * Math.PI) / 180.0) * 0.16;
          this.camYaw = Math.max(-1.6, Math.min(1.6, this.camYaw + dYaw));
        }
        if (Math.abs(bestShiftY) >= 1 && Math.abs(bestShiftX) <= 3) {
          const forwardStep = Math.min(0.04, Math.abs(bestShiftY) * 0.009);
          const dx = -Math.sin(this.camYaw) * forwardStep;
          const dz = -Math.cos(this.camYaw) * forwardStep;
          this._advanceCameraPose(dx, dz, 0);
        }
      }
    }
    this.prevFlowGray = gray;
  }

  async _pollBackendSlamDepth(nowMs) {
    const minInterval = this.adaptivePollMs || 210;
    if (this.backendBusy || nowMs - this.lastBackendCallMs < minInterval) return;
    if (!this.video || this.video.readyState < 2) return;

    this.lastBackendCallMs = nowMs;

    // Circuit breaker: if Python backend is offline or warming up, run in-browser SLAM without flooding port 8000
    if (nowMs < this.backendRetryAfterMs) {
      this._backendOfflineNotice();
      return;
    }

    this.backendBusy = true;

    try {
      const vw = this.video.videoWidth || 384;
      const vh = this.video.videoHeight || 288;
      const capW = 384;
      const capH = Math.max(160, Math.round((capW * vh) / vw) & ~1);
      if (this.captureCanvas.width !== capW || this.captureCanvas.height !== capH) {
        this.captureCanvas.width = capW;
        this.captureCanvas.height = capH;
      }
      this.captureCtx.drawImage(this.video, 0, 0, capW, capH);
      const dataUrl = this.captureCanvas.toDataURL('image/jpeg', 0.78);
      const isFirstFrame = !this.hasBackendDepth;
      this.frameSeq = (this.frameSeq || 0) + 1;
      const seq = this.frameSeq;

      const resp = await fetch(`${API_BASE}/api/slam-depth`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        priority: 'low',
        signal: AbortSignal.timeout(4000),
        body: JSON.stringify({
          image_base64: dataUrl,
          frame_seq: seq,
          timestamp_ms: Math.round(nowMs),
          wall_dist_m: this.wallDistM,
          grid_w: GRID_W,
          grid_h: GRID_H,
          reset: isFirstFrame
        })
      });

      if (resp.ok) {
        this.backendRetryAfterMs = 0;
        const data = await resp.json();

        // Reject out-of-order responses
        if (typeof data.frame_seq === 'number' && data.frame_seq < (this.lastAppliedSeq || 0)) {
          return;
        }
        if (typeof data.frame_seq === 'number') {
          this.lastAppliedSeq = data.frame_seq;
        }
        if (typeof data.latency_ms === 'number') {
          this.adaptivePollMs = Math.max(180, Math.min(600, Math.round(data.latency_ms * 1.15)));
        }

        const reason = data.telemetry?.status_reason;
        const statusMessages = {
          tracking_stable: 'Tracking stable ✓',
          tracking_weak: 'Tracking weak — move slower',
          pure_rotation: 'Mostly rotation — step sideways/forward',
          insufficient_texture: 'Low texture — aim at furniture/edges',
          excessive_motion_jump: 'Too much motion — slow down',
          reseeded_after_loss: 'Recovering tracking…',
          initialized: 'Initialized ✓'
        };

        if (data.tracking === false) {
          if (this.sectorCountEl) {
            this.sectorCountEl.textContent = statusMessages[reason] || 'Tracking lost — move slower / aim at texture';
          }
        } else {
          // Full 6-DoF pose + world-space points are computed server-side (pose chained, depth scale-locked)
          if (data.pose) {
            this._setCameraPose(data.pose.position, data.pose.yaw, data.pose.pitch, data.pose.distance_m);
          }
          if (Array.isArray(data.points_xyz) && data.points_xyz.length > 0) {
            const obsFrameId = typeof data.frame_seq === 'number' ? data.frame_seq : (this.emitPassIndex + 1);
            this._ingestWorldPoints(data.points_xyz, data.colors_rgb, obsFrameId);
            this.hasBackendDepth = true;
            if (this.sectorCountEl) {
              this.sectorCountEl.textContent = statusMessages[reason] || 'Scanning ✓';
            }
          } else if (this.sectorCountEl) {
            this.sectorCountEl.textContent = 'Tracking (no depth)';
          }
          if (Array.isArray(data.detections)) {
            this._integrateDetections(data.detections);
          }
        }
      } else {
        this.backendRetryAfterMs = performance.now() + 5000;
        this._backendOfflineNotice();
      }
    } catch {
      this.backendRetryAfterMs = performance.now() + 5000;
      this._backendOfflineNotice();
    } finally {
      this.backendBusy = false;
    }
  }

  _setCameraPose(position, yaw, pitch, distM) {
    this.camPos.set(position[0], position[1], position[2]);
    this.camYaw = yaw;
    this.camPitch = pitch;
    this.distanceTravelled = distM;
    const lastPt = this.trajectoryPoints[this.trajectoryPoints.length - 1];
    if (!lastPt || lastPt.distanceTo(this.camPos) > 0.04) {
      this.trajectoryPoints.push(this.camPos.clone());
      this._updateTrajectoryLine();
    }
  }

  _ingestWorldPoints(xyz, rgb, frameId = 0) {
    if (!this.pointsGeometry) return;
    const n = Math.floor(xyz.length / 3);
    for (let i = 0; i < n; i++) {
      const i3 = this.writeCursor * 3;
      const s3 = i * 3;
      const x = xyz[s3];
      const y = xyz[s3 + 1];
      const z = xyz[s3 + 2];
      this.pointPositions[i3] = x;
      this.pointPositions[i3 + 1] = y;
      this.pointPositions[i3 + 2] = z;
      this.pointColors[i3] = rgb[s3] / 255.0;
      this.pointColors[i3 + 1] = rgb[s3 + 1] / 255.0;
      this.pointColors[i3 + 2] = rgb[s3 + 2] / 255.0;
      this.pointScales[this.writeCursor] = 0.016;
      this.pointFrameIds[this.writeCursor] = frameId;
      if (x < this.minX) this.minX = x;
      if (x > this.maxX) this.maxX = x;
      if (y < this.minY) this.minY = y;
      if (y > this.maxY) this.maxY = y;
      if (z < this.minZ) this.minZ = z;
      if (z > this.maxZ) this.maxZ = z;
      this.writeCursor = (this.writeCursor + 1) % MAX_MAP_POINTS;
      if (this.pointCount < MAX_MAP_POINTS) this.pointCount++;
    }
    this.pointsGeometry.attributes.position.needsUpdate = true;
    this.pointsGeometry.attributes.color.needsUpdate = true;
    this.pointsGeometry.setDrawRange(0, this.pointCount);
  }

  // No fabricated geometry: without the AI depth backend we do NOT draw a fake room envelope.
  _backendOfflineNotice() {
    if (this.instructionEl) {
      this.instructionEl.textContent = '⏳ Scanner is starting up — please wait a moment…';
    }
    if (this.sectorCountEl) this.sectorCountEl.textContent = 'Connecting…';
  }

  _integrateDetections(detections) {
    // Server already localises detections in world space with the full SLAM pose + metric depth
    for (const det of detections) {
      const wx = det.x;
      const wy = det.y;
      const wz = det.z;
      if (![wx, wy, wz].every(Number.isFinite)) continue;

      const labelTitle = (det.class_name || 'Object').replace(/\b\w/g, (c) => c.toUpperCase());
      const alreadyExists = this.detectedPois.some(
        (p) => p.baseClass === det.class_name && Math.hypot(p.position[0] - wx, p.position[2] - wz) < 1.15
      );

      if (!alreadyExists) {
        const idx = this.detectedPois.filter((p) => p.baseClass === det.class_name).length + 1;
        this.detectedPois.push({
          id: `slam_poi_${this.detectedPois.length + 1}`,
          name: idx > 1 ? `${labelTitle} #${idx}` : labelTitle,
          baseClass: det.class_name,
          category: 'Furniture & Assets',
          description: `3D SLAM Localized ${labelTitle} (${Math.round((det.confidence || 0.7) * 100)}% conf)`,
          keywords: [det.class_name, labelTitle.toLowerCase(), 'scanned', 'slam'],
          position: [Number(wx.toFixed(2)), Number(wy.toFixed(2)), Number(wz.toFixed(2))],
          color: '#38bdf8'
        });
        this.detectedObstacles.push({
          class_name: det.class_name,
          label: labelTitle,
          x: Number(wx.toFixed(2)),
          y: 0.0,
          z: Number(wz.toFixed(2)),
          radius: 0.34
        });
      }
    }
  }

  _emitLiveSlamMapPoints(optionalRgba = null) {
    if (!this.pointsGeometry) return;
    let imgData = optionalRgba || this.lockedRgbSnapshot;
    if (!imgData) {
      if (!this.video || this.video.readyState < 2) return;
      this.captureCtx.drawImage(this.video, 0, 0, 384, 288);
      imgData = this.captureCtx.getImageData(0, 0, 384, 288).data;
    }

    this.emitPassIndex++;
    const jx = ((this.emitPassIndex * 0.61803398875) % 1.0) - 0.5;
    const jy = ((this.emitPassIndex * 0.38196601125) % 1.0) - 0.5;

    const hfov = (62.0 * Math.PI) / 180.0;
    const vfov = (48.0 * Math.PI) / 180.0;
    const tanH = Math.tan(hfov * 0.5);
    const tanV = Math.tan(vfov * 0.5);

    const cosY = Math.cos(this.camYaw);
    const sinY = Math.sin(this.camYaw);
    const cosP = Math.cos(this.camPitch);
    const sinP = Math.sin(this.camPitch);

    const posArr = this.pointPositions;
    const colArr = this.pointColors;

    for (let r = 0; r < GRID_H; r++) {
      const vNorm = Math.max(0.002, Math.min(0.998, (r + 0.5 + jy * 0.85) / GRID_H));
      const py = Math.min(287, Math.floor(vNorm * 288));
      const ny = (0.5 - vNorm) * 2.0;

      for (let c = 0; c < GRID_W; c++) {
        const uNorm = Math.max(0.002, Math.min(0.998, (c + 0.5 + jx * 0.85) / GRID_W));
        const px = Math.min(383, Math.floor(uNorm * 384));
        const nx = (uNorm - 0.5) * 2.0;

        const pIdx = (py * 384 + px) * 4;
        const R = imgData[pIdx] / 255.0;
        const G = imgData[pIdx + 1] / 255.0;
        const B = imgData[pIdx + 2] / 255.0;

        const baseZ = this.currentDepthGrid[r * GRID_W + c];
        const luma = 0.299 * R + 0.587 * G + 0.114 * B;
        const microRelief = (0.5 - luma) * 0.035;
        const zDepth = Math.max(0.45, baseZ + microRelief);

        const xc = nx * zDepth * tanH;
        const ycRaw = ny * zDepth * tanV;
        const zcRaw = -zDepth;

        const yc = ycRaw * cosP - zcRaw * sinP;
        const zcPitched = ycRaw * sinP + zcRaw * cosP;

        const wx = this.camPos.x + (xc * cosY + zcPitched * sinY);
        const wy = Math.max(0.0, Math.min(2.75, this.camPos.y + yc));
        const wz = this.camPos.z + (-xc * sinY + zcPitched * cosY);

        const idx3 = this.writeCursor * 3;
        posArr[idx3] = wx;
        posArr[idx3 + 1] = wy;
        posArr[idx3 + 2] = wz;

        colArr[idx3] = R;
        colArr[idx3 + 1] = G;
        colArr[idx3 + 2] = B;

        this.pointScales[this.writeCursor] = Math.max(0.009, Math.min(0.022, zDepth * 0.0055));

        if (wx < this.minX) this.minX = wx;
        if (wx > this.maxX) this.maxX = wx;
        if (wz < this.minZ) this.minZ = wz;
        if (wz > this.maxZ) this.maxZ = wz;

        this.writeCursor = (this.writeCursor + 1) % MAX_MAP_POINTS;
        if (this.pointCount < MAX_MAP_POINTS) {
          this.pointCount++;
        }
      }
    }

    this.pointsGeometry.attributes.position.needsUpdate = true;
    this.pointsGeometry.attributes.color.needsUpdate = true;
    this.pointsGeometry.setDrawRange(0, this.pointCount);
  }

  _updateTopSlamScene(nowMs) {
    if (!this.slamRenderer || !this.slamScene || !this.slamCamera) return;

    if (this.frustumGroup) {
      this.frustumGroup.position.copy(this.camPos);
      this.frustumGroup.rotation.order = 'YXZ';
      this.frustumGroup.rotation.y = this.camYaw;
      this.frustumGroup.rotation.x = this.camPitch;
    }

    if (this.followCamMode && this.slamControls) {
      const lookX = this.camPos.x - Math.sin(this.camYaw) * 1.65;
      const lookZ = this.camPos.z - Math.cos(this.camYaw) * 1.65;
      this.slamControls.target.lerp(new THREE.Vector3(lookX, 0.95, lookZ), 0.12);

      const desiredCamX = this.camPos.x + Math.sin(this.camYaw) * 1.65 + 0.35;
      const desiredCamZ = this.camPos.z + Math.cos(this.camYaw) * 1.65;
      this.slamCamera.position.lerp(new THREE.Vector3(desiredCamX, 2.35, desiredCamZ), 0.08);
    }

    this.slamControls?.update();
    this.slamRenderer.render(this.slamScene, this.slamCamera);

    const elapsedSec = Math.max(0, (nowMs - this.startTimeMs) / 1000.0);
    if (this.timeValEl) {
      this.timeValEl.textContent = `${elapsedSec.toFixed(1)} s`;
    }

    // C-06 fix: multi-indicator progress instead of misleading point-count %
    // Show distance-based coverage estimate + tracking status separately
    const distM = this.distanceTravelled;
    const ptCount = this.pointCount;
    const bbArea = Math.max(0, (this.maxX - this.minX) * (this.maxZ - this.minZ));
    const areaEst = bbArea.toFixed(1);

    if (this.pointsValEl) {
      // Show actual point count, not a fake % that maxes out without coverage
      this.pointsValEl.textContent = ptCount.toLocaleString();
    }
    const fillEl = document.getElementById('scan-progress-fill');
    if (fillEl) {
      // Progress bar now represents estimated spatial coverage (distance walked)
      // 5m of walking roughly covers a small room; cap at 95% (never 100% until user confirms)
      const coveragePct = Math.min(95, (distM / 5.0) * 100);
      fillEl.style.width = `${coveragePct}%`;
    }
    if (this.distValEl) {
      this.distValEl.textContent = `${distM.toFixed(1)} m`;
    }
    if (this.egoTimerEl) {
      const mins = Math.floor(elapsedSec / 60);
      const secs = Math.floor(elapsedSec % 60);
      this.egoTimerEl.textContent = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
    }
  }

  _loop() {
    if (!this.isRunning) return;
    const nowMs = performance.now();

    this._pollBackendSlamDepth(nowMs);

    this._updateTopSlamScene(nowMs);

    this.rafId = requestAnimationFrame(() => this._loop());
  }

  async finishAndBuild3D() {
    // C-07 fix: enforce meaningful minimum thresholds
    if (this.pointCount < 2000) {
      this.onStatus('Not enough data yet — scan more of the room (walk around, cover walls and floor).');
      return;
    }

    const extentW = this.maxX - this.minX;
    const extentD = this.maxZ - this.minZ;
    if (extentW < 1.0 || extentD < 1.0) {
      this.onStatus('Room extent too small — walk further away from walls and cover more area.');
      return;
    }
    if (this.distanceTravelled < 0.5) {
      this.onStatus('Camera has not moved enough — walk around the room slowly while scanning.');
      return;
    }

    const count = this.pointCount;
    const stride = Math.max(1, Math.floor(count / 180000));
    const exportedCount = Math.floor(count / stride);

    const positions = new Array(exportedCount * 3);
    const colors = new Array(exportedCount * 3);
    const scales = new Array(exportedCount);
    const opacities = new Array(exportedCount);
    const frameIds = new Array(exportedCount);

    for (let i = 0, outIdx = 0; i < count && outIdx < exportedCount; i += stride, outIdx++) {
      const i3 = i * 3;
      const o3 = outIdx * 3;
      positions[o3] = Number(this.pointPositions[i3].toFixed(3));
      positions[o3 + 1] = Number(this.pointPositions[i3 + 1].toFixed(3));
      positions[o3 + 2] = Number(this.pointPositions[i3 + 2].toFixed(3));

      colors[o3] = Number(this.pointColors[i3].toFixed(3));
      colors[o3 + 1] = Number(this.pointColors[i3 + 1].toFixed(3));
      colors[o3 + 2] = Number(this.pointColors[i3 + 2].toFixed(3));

      scales[outIdx] = Number((this.pointScales[i] || 0.014).toFixed(4));
      opacities[outIdx] = 0.96;
      frameIds[outIdx] = this.pointFrameIds[i] || 0;
    }

    // Use actual observed bounds without fabricating 2.4m minimum or 2.65m height
    const widthM = Number(Math.max(0.01, this.maxX - this.minX).toFixed(2));
    const depthM = Number(Math.max(0.01, this.maxZ - this.minZ).toFixed(2));
    const observedSpanY = Number.isFinite(this.minY) && Number.isFinite(this.maxY) ? (this.maxY - this.minY) : 0;
    const heightM = observedSpanY >= 0.2 ? Number(observedSpanY.toFixed(2)) : null;
    const areaM2 = Number((widthM * depthM).toFixed(1));

    const trajectoryCoords = this.trajectoryPoints.map((pt) => [
      Number(pt.x.toFixed(3)),
      Number(pt.y.toFixed(3)),
      Number(pt.z.toFixed(3))
    ]);

    // Do not invent a synthetic Room Center POI if no real object/landmark was detected
    const pois = [...this.detectedPois];

    let surfaceMeshes = [];
    let fusionStats = null;
    let poseConsistency = null;
    const qualityWarnings = [];
    try {
      this.onStatus('Reconstructing 3D surface mesh from observation-aware fused scan…');
      const surfResp = await fetch(`${API_BASE}/api/finalize-surface`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          positions,
          colors,
          frame_ids: frameIds,
          trajectory: trajectoryCoords,
          voxel_size_m: 0.08
        }),
        signal: AbortSignal.timeout(12000)
      });
      if (surfResp.ok) {
        const surfData = await surfResp.json();
        if (Array.isArray(surfData.surface_meshes)) {
          surfaceMeshes = surfData.surface_meshes;
        }
        fusionStats = surfData.fusion_stats || null;
        poseConsistency = surfData.pose_consistency || null;
      } else {
        qualityWarnings.push(`Surface meshing returned HTTP ${surfResp.status}; rendering point cloud only.`);
      }
    } catch {
      qualityWarnings.push('Surface meshing backend unavailable; rendering point cloud only.');
    }

    const sceneGraph = {
      schema_version: 1,
      status: 'ok',
      coordinate_system: 'right-handed',
      units: 'meters',
      engine: 'NammaSpace-Live-RGBD-SLAM-v8',
      frames_processed: this.emitPassIndex,
      room_dimensions: {
        width_m: widthM,
        depth_m: depthM,
        height_m: heightM,
        height_is_observed: heightM !== null,
        floor_area_m2: areaM2,
        is_estimate: true,
        scale_note: 'relative_assumed',
        min_x: Number(this.minX.toFixed(2)),
        max_x: Number(this.maxX.toFixed(2)),
        min_z: Number(this.minZ.toFixed(2)),
        max_z: Number(this.maxZ.toFixed(2)),
        angular_coverage_deg: Math.round(Math.min(360, Math.abs((this.camYaw * 180) / Math.PI) + 62)),
        coverage_percent: null
      },
      slam_telemetry: {
        total_map_points: count,
        distance_travelled_m: Number(this.distanceTravelled.toFixed(2)),
        trajectory: trajectoryCoords,
        final_camera_pose: {
          position: [this.camPos.x, this.camPos.y, this.camPos.z],
          yaw: this.camYaw,
          pitch: this.camPitch
        }
      },
      quality: {
        depth_confidence: 'relative_assumed',
        surface_confidence: surfaceMeshes[0]?.quality?.confidence ?? null,
        surface_triangle_count: surfaceMeshes[0]?.triangle_count ?? 0,
        observed_coverage: 'unknown',
        fusion_stats: fusionStats,
        pose_consistency: poseConsistency,
        warnings: qualityWarnings
      },
      gaussian_splats: {
        count: exportedCount,
        positions,
        colors,
        scales,
        opacities
      },
      surface_meshes: surfaceMeshes,
      obstacles: this.detectedObstacles,
      pois
    };

    this.stop();
    if (this.onComplete) {
      this.onComplete(sceneGraph);
    }
  }
}
