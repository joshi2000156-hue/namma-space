/**
 * Namma Space - 2D Floor Occupancy Grid & Obstacle-Aware A* Pathfinding Engine
 * Computes non-colliding walkable indoor routes around walls and furniture.
 *
 * Grid state values:
 *   0 = FREE (verified walkable floor)
 *   1 = OCCUPIED (physical obstacle: wall / furniture)
 *   2 = UNKNOWN (not observed; non-traversable by default)
 */

export const CELL_STATE = {
  FREE: 0,
  OCCUPIED: 1,
  UNKNOWN: 2
};

export const CELL_SOURCE = {
  UNOBSERVED: 0,
  FLOOR_WEAK: 1,
  FLOOR_STRONG: 2,
  TRAJECTORY_HINT: 3,
  AUTO_OBSTACLE: 4,
  MANUAL_FREE: 5,
  MANUAL_BLOCKED: 6
};

export const MAP_SCHEMA_VERSION = 1;

class MinHeap {
  constructor(scoreFn) {
    this.data = [];
    this.scoreFn = scoreFn;
  }
  get size() {
    return this.data.length;
  }
  push(item) {
    this.data.push(item);
    this._bubbleUp(this.data.length - 1);
  }
  pop() {
    const top = this.data[0];
    const last = this.data.pop();
    if (this.data.length > 0) {
      this.data[0] = last;
      this._sinkDown(0);
    }
    return top;
  }
  _bubbleUp(idx) {
    const item = this.data[idx];
    const score = this.scoreFn(item);
    while (idx > 0) {
      const parentIdx = (idx - 1) >> 1;
      const parent = this.data[parentIdx];
      if (score >= this.scoreFn(parent)) break;
      this.data[idx] = parent;
      idx = parentIdx;
    }
    this.data[idx] = item;
  }
  _sinkDown(idx) {
    const len = this.data.length;
    const item = this.data[idx];
    const score = this.scoreFn(item);
    while (true) {
      const left = (idx << 1) + 1;
      const right = left + 1;
      let smallest = idx;
      let smallestScore = score;
      if (left < len && this.scoreFn(this.data[left]) < smallestScore) {
        smallest = left;
        smallestScore = this.scoreFn(this.data[left]);
      }
      if (right < len && this.scoreFn(this.data[right]) < smallestScore) {
        smallest = right;
      }
      if (smallest === idx) break;
      this.data[idx] = this.data[smallest];
      this.data[smallest] = item;
      idx = smallest;
    }
  }
}

export class IndoorPathfinder {
  /**
   * @param {number} widthMeters Total floor width in meters (X axis: -width/2 to +width/2)
   * @param {number} depthMeters Total floor depth in meters (Z axis: -depth/2 to +depth/2)
   * @param {number} cellSize Grid resolution in meters (default 0.25m per cell)
   */
  constructor(widthMeters = 24, depthMeters = 18, cellSize = 0.25, originX = 0, originZ = 0) {
    this.widthMeters = widthMeters;
    this.depthMeters = depthMeters;
    this.cellSize = cellSize;
    this.originX = Number.isFinite(originX) ? originX : 0;
    this.originZ = Number.isFinite(originZ) ? originZ : 0;

    this.cols = Math.ceil(widthMeters / cellSize);
    this.rows = Math.ceil(depthMeters / cellSize);

    // 0 = FREE, 1 = OCCUPIED, 2 = UNKNOWN
    this.grid = new Uint8Array(this.cols * this.rows);
    this.sourceGrid = new Uint8Array(this.cols * this.rows);
    this.autoGrid = new Uint8Array(this.cols * this.rows);
    this.autoSourceGrid = new Uint8Array(this.cols * this.rows);

    this.autoObstacles = [];
    this.manualObstacles = [];
    this.undoStack = [];
    this.redoStack = [];
  }

  get obstacles() {
    return [...this.autoObstacles, ...this.manualObstacles];
  }

  clearObstacles() {
    this.grid.fill(CELL_STATE.FREE);
    this.sourceGrid.fill(CELL_SOURCE.FLOOR_STRONG);
    this.autoGrid.set(this.grid);
    this.autoSourceGrid.set(this.sourceGrid);
    this.autoObstacles = [];
    this.manualObstacles = [];
    this.undoStack = [];
    this.redoStack = [];
  }

  /**
   * Reinitializes the pathfinder in-place for new room dimensions while
   * preserving object identity for external references (e.g. MapEditor2D).
   * Initializes all cells to UNKNOWN (2) so unobserved space is never assumed FREE.
   */
  resetForDimensions(widthMeters, depthMeters, cellSize = this.cellSize, originX = 0, originZ = 0) {
    if (!Number.isFinite(widthMeters) || widthMeters <= 0) {
      throw new RangeError(`Invalid widthMeters: ${widthMeters}`);
    }
    if (!Number.isFinite(depthMeters) || depthMeters <= 0) {
      throw new RangeError(`Invalid depthMeters: ${depthMeters}`);
    }
    if (!Number.isFinite(cellSize) || cellSize <= 0) {
      throw new RangeError(`Invalid cellSize: ${cellSize}`);
    }

    this.widthMeters = widthMeters;
    this.depthMeters = depthMeters;
    this.cellSize = cellSize;
    this.originX = Number.isFinite(originX) ? originX : 0;
    this.originZ = Number.isFinite(originZ) ? originZ : 0;
    this.cols = Math.ceil(widthMeters / cellSize);
    this.rows = Math.ceil(depthMeters / cellSize);

    const len = this.cols * this.rows;
    this.grid = new Uint8Array(len);
    this.sourceGrid = new Uint8Array(len);
    this.autoGrid = new Uint8Array(len);
    this.autoSourceGrid = new Uint8Array(len);

    this.grid.fill(CELL_STATE.UNKNOWN);
    this.sourceGrid.fill(CELL_SOURCE.UNOBSERVED);
    this.autoGrid.set(this.grid);
    this.autoSourceGrid.set(this.sourceGrid);

    this.autoObstacles = [];
    this.manualObstacles = [];
    this.undoStack = [];
    this.redoStack = [];
    return this;
  }

  markAllUnknown() {
    this.grid.fill(CELL_STATE.UNKNOWN);
    this.sourceGrid.fill(CELL_SOURCE.UNOBSERVED);
    this.autoGrid.set(this.grid);
    this.autoSourceGrid.set(this.sourceGrid);
  }

  snapshotAutoLayer() {
    this.autoGrid.set(this.grid);
    this.autoSourceGrid.set(this.sourceGrid);
  }

  resetToAutomaticMap() {
    this.grid.set(this.autoGrid);
    this.sourceGrid.set(this.autoSourceGrid);
    this.manualObstacles = [];
    this.undoStack = [];
    this.redoStack = [];
  }

  /**
   * Populates FREE floor cells from observed 3D points near the floor plane.
   * Requires >= minDensity points per cell (or upward normal if provided) so
   * single outlier points cannot fabricate walkable floor.
   */
  markObservedFloorFromPoints(positionsFlat, floorY = 0.0, toleranceM = 0.24, minDensity = 2, normalsFlat = null) {
    if (!positionsFlat || positionsFlat.length < 3) return 0;
    const cellCounts = new Uint16Array(this.cols * this.rows);
    const hasNormals = normalsFlat && normalsFlat.length === positionsFlat.length;

    for (let i = 0; i < positionsFlat.length; i += 3) {
      const x = positionsFlat[i];
      const y = positionsFlat[i + 1];
      const z = positionsFlat[i + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      if (Math.abs(y - floorY) > toleranceM) continue;
      if (hasNormals && Math.abs(normalsFlat[i + 1]) < 0.70) continue;

      const g = this.worldToGrid(x, z);
      if (!g.outOfBounds) {
        const idx = g.row * this.cols + g.col;
        if (cellCounts[idx] < 65535) cellCounts[idx]++;
      }
    }

    const newlyFree = [];
    for (let idx = 0; idx < cellCounts.length; idx++) {
      if (cellCounts[idx] >= minDensity && this.grid[idx] === CELL_STATE.UNKNOWN) {
        this.grid[idx] = CELL_STATE.FREE;
        this.sourceGrid[idx] = CELL_SOURCE.FLOOR_STRONG;
        newlyFree.push({ col: idx % this.cols, row: Math.floor(idx / this.cols) });
      }
    }

    // 1-cell morphological closing for minor sub-cell floor gaps without bridging large voids
    for (const { col, row } of newlyFree) {
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          const nc = col + dc;
          const nr = row + dr;
          if (nc >= 0 && nc < this.cols && nr >= 0 && nr < this.rows) {
            const nIdx = nr * this.cols + nc;
            if (this.grid[nIdx] === CELL_STATE.UNKNOWN) {
              this.grid[nIdx] = CELL_STATE.FREE;
              this.sourceGrid[nIdx] = CELL_SOURCE.FLOOR_WEAK;
            }
          }
        }
      }
    }

    this.snapshotAutoLayer();
    return newlyFree.length;
  }

  /**
   * Manual map correction: mark a circular world region as FREE (0) or OCCUPIED (1).
   * Supports full Undo and Redo.
   */
  setCellStateWorld(x, z, state, radiusM = 0.35) {
    const center = this.worldToGrid(x, z);
    if (center.outOfBounds) return false;

    const rCells = Math.max(0, Math.round(radiusM / this.cellSize));
    const newSource = state === CELL_STATE.FREE ? CELL_SOURCE.MANUAL_FREE : CELL_SOURCE.MANUAL_BLOCKED;
    const changes = [];

    for (let dr = -rCells; dr <= rCells; dr++) {
      for (let dc = -rCells; dc <= rCells; dc++) {
        if (dc * dc + dr * dr > rCells * rCells + 0.5) continue;
        const c = center.col + dc;
        const r = center.row + dr;
        if (c < 0 || c >= this.cols || r < 0 || r >= this.rows) continue;
        const idx = r * this.cols + c;
        if (this.grid[idx] !== state || this.sourceGrid[idx] !== newSource) {
          changes.push({
            idx,
            prevState: this.grid[idx],
            prevSource: this.sourceGrid[idx],
            nextState: state,
            nextSource: newSource
          });
          this.grid[idx] = state;
          this.sourceGrid[idx] = newSource;
        }
      }
    }

    if (changes.length > 0) {
      this.undoStack.push({ type: 'cells', changes });
      this.redoStack = [];
      return true;
    }
    return false;
  }

  /**
   * Adds a manual rectangular obstacle with full Undo/Redo support.
   */
  addManualObstacleRect(minX, minZ, maxX, maxZ, label = 'Manual Obstacle', inflateMeters = 0.15) {
    const x0 = Math.min(minX, maxX);
    const x1 = Math.max(minX, maxX);
    const z0 = Math.min(minZ, maxZ);
    const z1 = Math.max(minZ, maxZ);

    const g0 = this.worldToGrid(x0, z0);
    const g1 = this.worldToGrid(x1, z1);
    if (g0.outOfBounds && g1.outOfBounds) return null;

    const obs = {
      id: `manual-obs-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
      minX: x0,
      minZ: z0,
      maxX: x1,
      maxZ: z1,
      inflateMeters,
      label,
      source: 'manual'
    };

    const changes = this._applyObstacleCells(obs, CELL_STATE.OCCUPIED, CELL_SOURCE.MANUAL_BLOCKED);
    this.manualObstacles.push(obs);
    this.undoStack.push({ type: 'add_obs', obs, changes });
    this.redoStack = [];
    return obs;
  }

  removeManualObstacle(obsId) {
    const idx = this.manualObstacles.findIndex((o) => o.id === obsId);
    if (idx === -1) return false;
    const obs = this.manualObstacles[idx];
    this.manualObstacles.splice(idx, 1);

    // Restore underlying autoGrid cells inside this obstacle's footprint
    const changes = [];
    const start = this.worldToGrid(obs.minX - (obs.inflateMeters || 0), obs.minZ - (obs.inflateMeters || 0));
    const end = this.worldToGrid(obs.maxX + (obs.inflateMeters || 0), obs.maxZ + (obs.inflateMeters || 0));
    for (let r = start.row; r <= end.row; r++) {
      for (let c = start.col; c <= end.col; c++) {
        const ci = r * this.cols + c;
        changes.push({
          idx: ci,
          prevState: this.grid[ci],
          prevSource: this.sourceGrid[ci],
          nextState: this.autoGrid[ci],
          nextSource: this.autoSourceGrid[ci]
        });
        this.grid[ci] = this.autoGrid[ci];
        this.sourceGrid[ci] = this.autoSourceGrid[ci];
      }
    }
    this.undoStack.push({ type: 'del_obs', obs, changes });
    this.redoStack = [];
    return true;
  }

  _applyObstacleCells(obs, state, source) {
    const inf = obs.inflateMeters || 0;
    const start = this.worldToGrid(obs.minX - inf, obs.minZ - inf);
    const end = this.worldToGrid(obs.maxX + inf, obs.maxZ + inf);
    const changes = [];
    for (let r = start.row; r <= end.row; r++) {
      for (let c = start.col; c <= end.col; c++) {
        const ci = r * this.cols + c;
        changes.push({
          idx: ci,
          prevState: this.grid[ci],
          prevSource: this.sourceGrid[ci],
          nextState: state,
          nextSource: source
        });
        this.grid[ci] = state;
        this.sourceGrid[ci] = source;
      }
    }
    return changes;
  }

  undoLastEdit() {
    const action = this.undoStack.pop();
    if (!action) return false;

    for (const ch of action.changes) {
      this.grid[ch.idx] = ch.prevState;
      this.sourceGrid[ch.idx] = ch.prevSource;
    }
    if (action.type === 'add_obs') {
      this.manualObstacles = this.manualObstacles.filter((o) => o.id !== action.obs.id);
    } else if (action.type === 'del_obs') {
      this.manualObstacles.push(action.obs);
    }
    this.redoStack.push(action);
    return true;
  }

  redoLastEdit() {
    const action = this.redoStack.pop();
    if (!action) return false;

    for (const ch of action.changes) {
      this.grid[ch.idx] = ch.nextState;
      this.sourceGrid[ch.idx] = ch.nextSource;
    }
    if (action.type === 'add_obs') {
      this.manualObstacles.push(action.obs);
    } else if (action.type === 'del_obs') {
      this.manualObstacles = this.manualObstacles.filter((o) => o.id !== action.obs.id);
    }
    this.undoStack.push(action);
    return true;
  }

  exportMapState() {
    return {
      schema_version: MAP_SCHEMA_VERSION,
      coordinate_system: 'right-handed',
      units: 'meters',
      widthMeters: this.widthMeters,
      depthMeters: this.depthMeters,
      cellSize: this.cellSize,
      cols: this.cols,
      rows: this.rows,
      grid: Array.from(this.grid),
      sourceGrid: Array.from(this.sourceGrid),
      manualObstacles: structuredClone(this.manualObstacles)
    };
  }

  importMapState(data) {
    if (!data || data.schema_version !== MAP_SCHEMA_VERSION) return false;
    if (!Array.isArray(data.grid) || data.grid.length !== this.cols * this.rows) return false;
    this.grid.set(data.grid);
    if (Array.isArray(data.sourceGrid) && data.sourceGrid.length === this.cols * this.rows) {
      this.sourceGrid.set(data.sourceGrid);
    }
    this.manualObstacles = Array.isArray(data.manualObstacles) ? structuredClone(data.manualObstacles) : [];
    return true;
  }

  /**
   * Convert world (x, z) in meters to grid (col, row).
   * Returns { col, row, outOfBounds } — callers MUST check outOfBounds.
   */
  worldToGrid(x, z) {
    const col = Math.floor(((x - (this.originX || 0)) + this.widthMeters / 2) / this.cellSize);
    const row = Math.floor(((z - (this.originZ || 0)) + this.depthMeters / 2) / this.cellSize);
    const outOfBounds = col < 0 || col >= this.cols || row < 0 || row >= this.rows;
    return {
      col: Math.max(0, Math.min(this.cols - 1, col)),
      row: Math.max(0, Math.min(this.rows - 1, row)),
      outOfBounds
    };
  }

  /**
   * Convert grid (col, row) back to world (x, z) in meters
   */
  gridToWorld(col, row) {
    const x = (this.originX || 0) + (col + 0.5) * this.cellSize - this.widthMeters / 2;
    const z = (this.originZ || 0) + (row + 0.5) * this.cellSize - this.depthMeters / 2;
    return { x, z };
  }

  /**
   * Register an axis-aligned bounding box obstacle (wall, sofa, desk, pillar)
   * with safety inflation radius. Rejects boxes completely outside map bounds.
   */
  addObstacleBox(minX, minZ, maxX, maxZ, inflateMeters = 0.32, label = 'Obstacle') {
    const halfW = this.widthMeters / 2;
    const halfD = this.depthMeters / 2;
    const ox = this.originX || 0;
    const oz = this.originZ || 0;
    if (maxX + inflateMeters < ox - halfW || minX - inflateMeters > ox + halfW ||
        maxZ + inflateMeters < oz - halfD || minZ - inflateMeters > oz + halfD) {
      return false;
    }

    this.autoObstacles.push({ minX, minZ, maxX, maxZ, label, source: 'auto' });

    const start = this.worldToGrid(minX - inflateMeters, minZ - inflateMeters);
    const end = this.worldToGrid(maxX + inflateMeters, maxZ + inflateMeters);

    for (let r = start.row; r <= end.row; r++) {
      for (let c = start.col; c <= end.col; c++) {
        const ci = r * this.cols + c;
        this.grid[ci] = CELL_STATE.OCCUPIED;
        this.sourceGrid[ci] = CELL_SOURCE.AUTO_OBSTACLE;
      }
    }
    this.snapshotAutoLayer();
    return true;
  }

  isWalkable(col, row, allowUnknown = false) {
    if (col < 0 || col >= this.cols || row < 0 || row >= this.rows) return false;
    const v = this.grid[row * this.cols + col];
    return v === CELL_STATE.FREE || (allowUnknown && v === CELL_STATE.UNKNOWN);
  }

  isWorldPointWalkable(x, z, allowUnknown = false) {
    const { col, row, outOfBounds } = this.worldToGrid(x, z);
    if (outOfBounds) return false;
    return this.isWalkable(col, row, allowUnknown);
  }

  /**
   * True Euclidean-nearest walkable cell search around (col, row).
   * Returns null if no walkable cell is found within maxRadius cells.
   */
  findNearestWalkableCell(col, row, allowUnknown = false) {
    if (this.isWalkable(col, row, allowUnknown)) return { col, row };

    const maxRadius = 25;
    let best = null;
    let bestD2 = Infinity;

    for (let radius = 1; radius <= maxRadius; radius++) {
      if (best && radius * radius > bestD2) break;
      for (let dr = -radius; dr <= radius; dr++) {
        for (let dc = -radius; dc <= radius; dc++) {
          if (Math.abs(dr) !== radius && Math.abs(dc) !== radius) continue;
          const nc = col + dc;
          const nr = row + dr;
          if (this.isWalkable(nc, nr, allowUnknown)) {
            const d2 = dc * dc + dr * dr;
            if (d2 < bestD2) {
              bestD2 = d2;
              best = { col: nc, row: nr };
            }
          }
        }
      }
    }
    return best;
  }

  /**
   * Validates any polyline or sampled curve against occupancy grid & bounds.
   */
  validateRoute(waypoints, { allowUnknown = false } = {}) {
    if (!Array.isArray(waypoints) || waypoints.length < 2) {
      return {
        valid: false,
        intersectsOccupied: false,
        intersectsUnknown: false,
        outOfBounds: false,
        usesManualSpace: false,
        totalLengthM: 0,
        waypointCount: waypoints ? waypoints.length : 0
      };
    }

    let intersectsOccupied = false;
    let intersectsUnknown = false;
    let outOfBounds = false;
    let usesManualSpace = false;
    let totalLengthM = 0;

    const sampleStep = Math.max(0.05, this.cellSize * 0.25);
    for (let i = 0; i < waypoints.length - 1; i++) {
      const a = waypoints[i];
      const b = waypoints[i + 1];
      const segLen = Math.hypot(b.x - a.x, b.z - a.z);
      totalLengthM += segLen;
      const steps = Math.max(1, Math.ceil(segLen / sampleStep));
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const wx = a.x + (b.x - a.x) * t;
        const wz = a.z + (b.z - a.z) * t;
        const g = this.worldToGrid(wx, wz);
        if (g.outOfBounds) {
          outOfBounds = true;
          continue;
        }
        const ci = g.row * this.cols + g.col;
        const st = this.grid[ci];
        if (st === CELL_STATE.OCCUPIED) intersectsOccupied = true;
        if (st === CELL_STATE.UNKNOWN && !allowUnknown) intersectsUnknown = true;
        if (this.sourceGrid[ci] === CELL_SOURCE.MANUAL_FREE) usesManualSpace = true;
      }
    }

    return {
      valid: !intersectsOccupied && !intersectsUnknown && !outOfBounds,
      intersectsOccupied,
      intersectsUnknown,
      outOfBounds,
      usesManualSpace,
      totalLengthM: Number(totalLengthM.toFixed(2)),
      waypointCount: waypoints.length
    };
  }

  /**
   * Validates a smoothed curve against occupancy; falls back to safe polyline if invalid.
   */
  validateCurveOrFallback(safePolyline, sampledCurvePoints, opts = {}) {
    const check = this.validateRoute(sampledCurvePoints, opts);
    if (check.valid) {
      return { points: sampledCurvePoints, usedFallbackPolyline: false, validation: check };
    }
    const polyCheck = this.validateRoute(safePolyline, opts);
    return { points: safePolyline, usedFallbackPolyline: true, validation: polyCheck };
  }

  /**
   * Computes optimal 8-directional A* path and returns structured status + waypoints.
   */
  findPathWithStatus(startX, startZ, targetX, targetZ, { allowUnknown = false } = {}) {
    const rawStart = this.worldToGrid(startX, startZ);
    const rawEnd = this.worldToGrid(targetX, targetZ);

    if (rawStart.outOfBounds) {
      return { status: 'out_of_bounds', waypoints: [], reason: 'Start position is outside mapped bounds.' };
    }
    if (rawEnd.outOfBounds) {
      return { status: 'out_of_bounds', waypoints: [], reason: 'Destination is outside mapped bounds.' };
    }

    const endRawState = this.grid[rawEnd.row * this.cols + rawEnd.col];
    if (!allowUnknown && endRawState === CELL_STATE.UNKNOWN) {
      const nearEnd = this.findNearestWalkableCell(rawEnd.col, rawEnd.row, false);
      if (!nearEnd || Math.hypot(nearEnd.col - rawEnd.col, nearEnd.row - rawEnd.row) > 3) {
        return { status: 'unknown_target', waypoints: [], reason: 'Destination lies in unmapped (UNKNOWN) space.' };
      }
    }

    const start = this.findNearestWalkableCell(rawStart.col, rawStart.row, allowUnknown);
    const end = this.findNearestWalkableCell(rawEnd.col, rawEnd.row, allowUnknown);

    if (start === null) {
      return { status: 'blocked_start', waypoints: [], reason: 'Start position is blocked or in unknown space.' };
    }
    if (end === null) {
      return {
        status: endRawState === CELL_STATE.UNKNOWN ? 'unknown_target' : 'blocked_target',
        waypoints: [],
        reason: endRawState === CELL_STATE.UNKNOWN
          ? 'Destination is in unmapped (UNKNOWN) space.'
          : 'Destination is blocked by obstacles.'
      };
    }

    const totalCells = this.cols * this.rows;
    const gScore = new Float32Array(totalCells).fill(Infinity);
    const fScore = new Float32Array(totalCells).fill(Infinity);
    const cameFrom = new Int32Array(totalCells).fill(-1);
    const closed = new Uint8Array(totalCells);

    const idx = (c, r) => r * this.cols + c;
    const startIdx = idx(start.col, start.row);
    const endIdx = idx(end.col, end.row);

    const heuristic = (c1, r1, c2, r2) => {
      const dx = Math.abs(c1 - c2);
      const dy = Math.abs(r1 - r2);
      return (dx + dy) + (Math.SQRT2 - 2) * Math.min(dx, dy);
    };

    gScore[startIdx] = 0;
    fScore[startIdx] = heuristic(start.col, start.row, end.col, end.row);

    const openHeap = new MinHeap((item) => item.f);
    openHeap.push({ cell: startIdx, f: fScore[startIdx] });

    const dirs = [
      [1, 0, 1],
      [-1, 0, 1],
      [0, 1, 1],
      [0, -1, 1],
      [1, 1, Math.SQRT2],
      [1, -1, Math.SQRT2],
      [-1, 1, Math.SQRT2],
      [-1, -1, Math.SQRT2]
    ];

    let found = false;
    while (openHeap.size > 0) {
      const { cell: current, f: poppedF } = openHeap.pop();
      if (closed[current] || poppedF > fScore[current] + 1e-6) continue;

      if (current === endIdx) {
        found = true;
        break;
      }
      closed[current] = 1;

      const curRow = Math.floor(current / this.cols);
      const curCol = current % this.cols;

      for (const [dc, dr, stepCost] of dirs) {
        const nc = curCol + dc;
        const nr = curRow + dr;

        if (!this.isWalkable(nc, nr, allowUnknown)) continue;
        if (dc !== 0 && dr !== 0) {
          if (!this.isWalkable(curCol + dc, curRow, allowUnknown) || !this.isWalkable(curCol, curRow + dr, allowUnknown)) {
            continue;
          }
        }

        const nIdx = idx(nc, nr);
        if (closed[nIdx]) continue;

        const tentativeG = gScore[current] + stepCost;
        if (tentativeG < gScore[nIdx]) {
          cameFrom[nIdx] = current;
          gScore[nIdx] = tentativeG;
          fScore[nIdx] = tentativeG + heuristic(nc, nr, end.col, end.row);
          openHeap.push({ cell: nIdx, f: fScore[nIdx] });
        }
      }
    }

    if (!found) {
      return { status: 'unreachable', waypoints: [], reason: 'No obstacle-free route exists to destination.' };
    }

    const rawCells = [];
    let curr = endIdx;
    while (curr !== -1) {
      rawCells.push({
        col: curr % this.cols,
        row: Math.floor(curr / this.cols)
      });
      curr = cameFrom[curr];
    }
    rawCells.reverse();

    const smoothed = this._smoothCellPath(rawCells, allowUnknown);
    const waypoints = smoothed.map((c) => {
      const w = this.gridToWorld(c.col, c.row);
      return { x: w.x, y: 0.06, z: w.z };
    });
    const validation = this.validateRoute(waypoints, { allowUnknown });

    return {
      status: 'ok',
      waypoints,
      distanceM: validation.totalLengthM,
      usesManualSpace: validation.usesManualSpace,
      validation,
      reason: 'Route found.'
    };
  }

  /**
   * Backward-compatible A* entry point returning array of 3D floor waypoints (or [] on failure).
   */
  findPath(startX, startZ, targetX, targetZ, opts = {}) {
    return this.findPathWithStatus(startX, startZ, targetX, targetZ, opts).waypoints;
  }

  _smoothCellPath(rawCells, allowUnknown = false) {
    if (rawCells.length <= 2) return rawCells;

    const result = [rawCells[0]];
    let anchor = 0;

    while (anchor < rawCells.length - 1) {
      let furthest = anchor + 1;
      for (let probe = rawCells.length - 1; probe > anchor + 1; probe--) {
        if (this.hasLineOfSight(rawCells[anchor], rawCells[probe], allowUnknown)) {
          furthest = probe;
          break;
        }
      }
      result.push(rawCells[furthest]);
      anchor = furthest;
    }

    return result;
  }

  hasLineOfSight(cellA, cellB, allowUnknown = false) {
    const dx = cellB.col - cellA.col;
    const dy = cellB.row - cellA.row;
    const dist = Math.hypot(dx, dy);
    const steps = Math.ceil(dist * 4);

    for (let i = 0; i <= steps; i++) {
      const t = steps === 0 ? 0 : i / steps;
      const c = Math.round(cellA.col + dx * t);
      const r = Math.round(cellA.row + dy * t);
      if (!this.isWalkable(c, r, allowUnknown)) return false;
    }
    return true;
  }

  /**
   * Marks OCCUPIED cells from dense vertical wall/obstacle points in [minH, maxH] above floorY.
   * Preserves doorway openings (points only above maxH or sparse) and never marks UNKNOWN
   * cells as OCCUPIED solely due to missing floor.
   */
  markWallObstaclesFromPoints(positionsFlat, floorY = 0.0, minH = 0.28, maxH = 1.75, minDensity = 5) {
    if (!positionsFlat || positionsFlat.length < 3) return 0;
    const wallCounts = new Uint16Array(this.cols * this.rows);
    for (let i = 0; i < positionsFlat.length; i += 3) {
      const x = positionsFlat[i];
      const y = positionsFlat[i + 1];
      const z = positionsFlat[i + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const h = y - floorY;
      if (h < minH || h > maxH) continue;
      const g = this.worldToGrid(x, z);
      if (!g.outOfBounds) {
        const idx = g.row * this.cols + g.col;
        if (wallCounts[idx] < 65535) wallCounts[idx]++;
      }
    }

    let marked = 0;
    for (let idx = 0; idx < wallCounts.length; idx++) {
      if (wallCounts[idx] >= minDensity && this.sourceGrid[idx] !== CELL_SOURCE.MANUAL_FREE) {
        this.grid[idx] = CELL_STATE.OCCUPIED;
        this.sourceGrid[idx] = CELL_SOURCE.AUTO_OBSTACLE;
        marked++;
      }
    }
    this.snapshotAutoLayer();
    return marked;
  }

  /**
   * Returns grid coverage & connected walkable component stats.
   */
  getGridStats() {
    const total = Math.max(1, this.grid.length);
    let free = 0;
    let occ = 0;
    let unk = 0;
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === CELL_STATE.FREE) free++;
      else if (this.grid[i] === CELL_STATE.OCCUPIED) occ++;
      else unk++;
    }

    // Connected walkable components (4-connected FREE cells)
    const visited = new Uint8Array(this.grid.length);
    let components = 0;
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] !== CELL_STATE.FREE || visited[i]) continue;
      components++;
      const stack = [i];
      visited[i] = 1;
      while (stack.length > 0) {
        const cur = stack.pop();
        const r = Math.floor(cur / this.cols);
        const c = cur % this.cols;
        const nbs = [
          r > 0 ? cur - this.cols : -1,
          r + 1 < this.rows ? cur + this.cols : -1,
          c > 0 ? cur - 1 : -1,
          c + 1 < this.cols ? cur + 1 : -1
        ];
        for (const nb of nbs) {
          if (nb >= 0 && !visited[nb] && this.grid[nb] === CELL_STATE.FREE) {
            visited[nb] = 1;
            stack.push(nb);
          }
        }
      }
    }

    const ox = this.originX || 0;
    const oz = this.originZ || 0;
    return {
      freeCount: free,
      occupiedCount: occ,
      unknownCount: unk,
      freePct: Number(((100 * free) / total).toFixed(1)),
      occupiedPct: Number(((100 * occ) / total).toFixed(1)),
      unknownPct: Number(((100 * unk) / total).toFixed(1)),
      connectedWalkableComponents: components,
      bounds: {
        originX: ox,
        originZ: oz,
        minX: Number((ox - this.widthMeters / 2).toFixed(2)),
        maxX: Number((ox + this.widthMeters / 2).toFixed(2)),
        minZ: Number((oz - this.depthMeters / 2).toFixed(2)),
        maxZ: Number((oz + this.depthMeters / 2).toFixed(2))
      }
    };
  }
}

/**
 * Generates turn-by-turn navigation instructions from a validated XZ path.
 */
export function computeRouteInstructions(pathPoints = []) {
  if (!Array.isArray(pathPoints) || pathPoints.length < 2) return [];
  const instructions = [];
  for (let i = 0; i < pathPoints.length - 1; i++) {
    const a = pathPoints[i];
    const b = pathPoints[i + 1];
    const dx = b.x - a.x;
    const dz = b.z - a.z;
    const dist = Math.hypot(dx, dz);
    if (dist < 0.05) continue;

    if (i === 0) {
      instructions.push({
        type: 'straight',
        text: `Continue straight (${dist.toFixed(1)} m)`,
        distance_m: Number(dist.toFixed(2)),
        position: { x: a.x, z: a.z }
      });
    } else {
      const prev = pathPoints[i - 1];
      const pdx = a.x - prev.x;
      const pdz = a.z - prev.z;
      const pLen = Math.hypot(pdx, pdz);
      if (pLen > 0.05) {
        const cross = pdx * dz - pdz * dx;
        const dot = pdx * dx + pdz * dz;
        const angDeg = (Math.atan2(cross, dot) * 180) / Math.PI;
        if (Math.abs(angDeg) >= 22) {
          const dir = angDeg > 0 ? 'Turn right' : 'Turn left';
          instructions.push({
            type: angDeg > 0 ? 'turn_right' : 'turn_left',
            angle_deg: Number(angDeg.toFixed(1)),
            text: `${dir} (${Math.abs(angDeg).toFixed(0)}°) and walk ${dist.toFixed(1)} m`,
            distance_m: Number(dist.toFixed(2)),
            position: { x: a.x, z: a.z }
          });
        } else {
          instructions.push({
            type: 'straight',
            text: `Continue straight (${dist.toFixed(1)} m)`,
            distance_m: Number(dist.toFixed(2)),
            position: { x: a.x, z: a.z }
          });
        }
      }
    }
  }
  const last = pathPoints[pathPoints.length - 1];
  instructions.push({
    type: 'arrive',
    text: 'Destination ahead',
    distance_m: 0,
    position: { x: last.x, z: last.z }
  });
  return instructions;
}
