/**
 * Namma Space - Dedicated 2D Top-Down Spatial Map Editor (`src/mapEditor.js`)
 * Supports Pan/Zoom, Brush Painting (FREE / OCCUPIED), Rectangular Obstacles,
 * Undo/Redo, Versioned Persistence (localStorage + JSON Export/Import), and 2D/3D sync.
 */

import { CELL_STATE } from './pathfinding.js';

const STORAGE_PREFIX = 'namma_space_map_edits_v1_';

export class MapEditor2D {
  constructor({ pathfinder, getPois, onSelectPoi, onMapChanged, onStatus }) {
    this.pathfinder = pathfinder;
    this.getPois = getPois;
    this.onSelectPoi = onSelectPoi || (() => {});
    this.onMapChanged = onMapChanged || (() => {});
    this.onStatus = onStatus || (() => {});

    this.dialog = document.getElementById('map-editor-dialog');
    this.canvas = document.getElementById('map-editor-canvas');
    this.ctx = this.canvas ? this.canvas.getContext('2d') : null;

    this.tool = 'select'; // 'select' | 'free' | 'block' | 'rect' | 'del_obs'
    this.brushRadiusM = 0.35;
    this.envKey = 'sandbox';

    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;

    this.isDragging = false;
    this.dragStart = null;
    this.rectPreview = null;

    if (this.dialog && this.canvas) {
      this._bindEvents();
    }
  }

  setEnvKey(key) {
    this.envKey = String(key || 'sandbox').replace(/[^a-zA-Z0-9_-]/g, '_');
  }

  open() {
    if (!this.dialog) return;
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.dialog.showModal();
    this._resizeCanvas();
    this.render();
  }

  close() {
    this.dialog?.close();
  }

  _resizeCanvas() {
    if (!this.canvas) return;
    const rect = this.canvas.parentElement?.getBoundingClientRect();
    if (rect && rect.width > 100 && rect.height > 100) {
      this.canvas.width = Math.floor(rect.width);
      this.canvas.height = Math.floor(rect.height);
    }
  }

  _canvasToWorld(cx, cy) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const baseScale = Math.min(cw / this.pathfinder.widthMeters, ch / this.pathfinder.depthMeters) * 0.9;
    const scale = baseScale * this.zoom;
    const ox = this.pathfinder.originX || 0;
    const oz = this.pathfinder.originZ || 0;
    const wx = ox + (cx - cw / 2 - this.panX) / scale;
    const wz = oz + (cy - ch / 2 - this.panY) / scale;
    return { wx, wz };
  }

  _worldToCanvas(wx, wz) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const baseScale = Math.min(cw / this.pathfinder.widthMeters, ch / this.pathfinder.depthMeters) * 0.9;
    const scale = baseScale * this.zoom;
    const ox = this.pathfinder.originX || 0;
    const oz = this.pathfinder.originZ || 0;
    return {
      x: cw / 2 + this.panX + (wx - ox) * scale,
      y: ch / 2 + this.panY + (wz - oz) * scale,
      scale
    };
  }

  _bindEvents() {
    document.getElementById('btn-close-map-editor')?.addEventListener('click', () => this.close());

    document.querySelectorAll('.me-tool-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.tool = btn.dataset.tool || 'select';
        document.querySelectorAll('.me-tool-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.onStatus(`Map Editor Tool: ${btn.textContent.trim()}`);
      });
    });

    const brushInput = document.getElementById('me-brush-radius');
    const brushVal = document.getElementById('me-brush-val');
    brushInput?.addEventListener('input', () => {
      this.brushRadiusM = Number(brushInput.value) || 0.35;
      if (brushVal) brushVal.textContent = `${this.brushRadiusM.toFixed(2)}m`;
    });

    document.getElementById('me-btn-undo')?.addEventListener('click', () => {
      if (this.pathfinder.undoLastEdit()) {
        this.render();
        this.onMapChanged();
        this.onStatus('↶ Undid edit');
      }
    });
    document.getElementById('me-btn-redo')?.addEventListener('click', () => {
      if (this.pathfinder.redoLastEdit()) {
        this.render();
        this.onMapChanged();
        this.onStatus('↷ Redid edit');
      }
    });
    document.getElementById('me-btn-reset')?.addEventListener('click', () => {
      this.pathfinder.resetToAutomaticMap();
      localStorage.removeItem(STORAGE_PREFIX + this.envKey);
      this.render();
      this.onMapChanged();
      this.onStatus('🔄 Reset to automatic map');
    });
    document.getElementById('me-btn-save')?.addEventListener('click', () => {
      const ok = this.saveToStorage();
      this.onStatus(ok ? '💾 Saved manual map edits' : '⚠️ Could not save map edits');
    });
    document.getElementById('me-btn-export')?.addEventListener('click', () => {
      const data = this.pathfinder.exportMapState();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `namma-space-map-${this.envKey}.json`;
      a.click();
      URL.revokeObjectURL(url);
      this.onStatus('📤 Exported 2D navigation map JSON');
    });

    const importInput = document.getElementById('me-import-file');
    document.getElementById('me-btn-import')?.addEventListener('click', () => importInput?.click());
    importInput?.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        if (this.pathfinder.importMapState(parsed)) {
          this.render();
          this.onMapChanged();
          this.onStatus('📥 Imported navigation map');
        } else {
          this.onStatus('❌ Map dimensions or schema version mismatch');
        }
      } catch {
        this.onStatus('❌ Invalid map JSON file');
      }
    });

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      this.zoom = Math.max(0.4, Math.min(5.0, this.zoom * factor));
      this.render();
    }, { passive: false });

    this.canvas.addEventListener('pointerdown', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      this.isDragging = true;
      this.dragStart = { cx, cy, panX: this.panX, panY: this.panY };
      this.canvas.setPointerCapture(e.pointerId);

      const { wx, wz } = this._canvasToWorld(cx, cy);
      if (this.tool === 'free' || this.tool === 'block') {
        const st = this.tool === 'free' ? CELL_STATE.FREE : CELL_STATE.OCCUPIED;
        if (this.pathfinder.setCellStateWorld(wx, wz, st, this.brushRadiusM)) {
          this.render();
          this.onMapChanged();
        }
      } else if (this.tool === 'rect') {
        this.rectPreview = { x0: wx, z0: wz, x1: wx, z1: wz };
      } else if (this.tool === 'del_obs') {
        const hit = this.pathfinder.manualObstacles.find(
          (o) => wx >= o.minX && wx <= o.maxX && wz >= o.minZ && wz <= o.maxZ
        );
        if (hit && this.pathfinder.removeManualObstacle(hit.id)) {
          this.render();
          this.onMapChanged();
          this.onStatus(`🗑️ Removed "${hit.label}"`);
        }
      } else if (this.tool === 'select') {
        const pois = this.getPois() || [];
        const hitPoi = pois.find((p) => Math.hypot(p.x - wx, p.z - wz) < 0.55);
        if (hitPoi) {
          this.onSelectPoi(hitPoi.id);
          this.render();
        }
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.isDragging || !this.dragStart) return;
      const rect = this.canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      const { wx, wz } = this._canvasToWorld(cx, cy);

      if (this.tool === 'select') {
        this.panX = this.dragStart.panX + (cx - this.dragStart.cx);
        this.panY = this.dragStart.panY + (cy - this.dragStart.cy);
        this.render();
      } else if (this.tool === 'free' || this.tool === 'block') {
        const st = this.tool === 'free' ? CELL_STATE.FREE : CELL_STATE.OCCUPIED;
        if (this.pathfinder.setCellStateWorld(wx, wz, st, this.brushRadiusM)) {
          this.render();
          this.onMapChanged();
        }
      } else if (this.tool === 'rect' && this.rectPreview) {
        this.rectPreview.x1 = wx;
        this.rectPreview.z1 = wz;
        this.render();
      }
    });

    this.canvas.addEventListener('pointerup', () => {
      if (this.tool === 'rect' && this.rectPreview) {
        const { x0, z0, x1, z1 } = this.rectPreview;
        if (Math.abs(x1 - x0) > 0.15 && Math.abs(z1 - z0) > 0.15) {
          this.pathfinder.addManualObstacleRect(x0, z0, x1, z1, 'Manual Obstacle');
          this.onMapChanged();
          this.onStatus('🧱 Added rectangular obstacle');
        }
        this.rectPreview = null;
        this.render();
      }
      this.isDragging = false;
      this.dragStart = null;
    });
  }

  saveToStorage() {
    try {
      const state = this.pathfinder.exportMapState();
      localStorage.setItem(STORAGE_PREFIX + this.envKey, JSON.stringify(state));
      return true;
    } catch {
      return false;
    }
  }

  loadFromStorage() {
    try {
      const raw = localStorage.getItem(STORAGE_PREFIX + this.envKey);
      if (!raw) return false;
      return this.pathfinder.importMapState(JSON.parse(raw));
    } catch {
      return false;
    }
  }

  render() {
    if (!this.ctx || !this.canvas) return;
    const ctx = this.ctx;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = '#070b14';
    ctx.fillRect(0, 0, cw, ch);

    const origin = this._worldToCanvas(-this.pathfinder.widthMeters / 2, -this.pathfinder.depthMeters / 2);
    const cellPx = this.pathfinder.cellSize * origin.scale;

    for (let r = 0; r < this.pathfinder.rows; r++) {
      for (let c = 0; c < this.pathfinder.cols; c++) {
        const st = this.pathfinder.grid[r * this.pathfinder.cols + c];
        if (st === CELL_STATE.FREE) ctx.fillStyle = '#1e293b';
        else if (st === CELL_STATE.OCCUPIED) ctx.fillStyle = '#475569';
        else ctx.fillStyle = '#0b1120';
        ctx.fillRect(origin.x + c * cellPx, origin.y + r * cellPx, Math.ceil(cellPx), Math.ceil(cellPx));
      }
    }

    // Highlight manual obstacles
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2;
    for (const obs of this.pathfinder.manualObstacles) {
      const p0 = this._worldToCanvas(obs.minX, obs.minZ);
      const p1 = this._worldToCanvas(obs.maxX, obs.maxZ);
      ctx.strokeRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
    }

    // Draw POIs
    for (const poi of this.getPois() || []) {
      const p = this._worldToCanvas(poi.x, poi.z);
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '11px Inter, sans-serif';
      ctx.fillText(poi.name, p.x + 8, p.y + 4);
    }

    // Rect preview
    if (this.rectPreview) {
      const p0 = this._worldToCanvas(this.rectPreview.x0, this.rectPreview.z0);
      const p1 = this._worldToCanvas(this.rectPreview.x1, this.rectPreview.z1);
      ctx.fillStyle = 'rgba(239, 68, 68, 0.32)';
      ctx.strokeStyle = '#ef4444';
      ctx.fillRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
      ctx.strokeRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
    }
  }
}
