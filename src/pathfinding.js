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
  constructor(widthMeters = 24, depthMeters = 18, cellSize = 0.25) {
    this.widthMeters = widthMeters;
    this.depthMeters = depthMeters;
    this.cellSize = cellSize;

    this.cols = Math.ceil(widthMeters / cellSize);
    this.rows = Math.ceil(depthMeters / cellSize);

    // 0 = FREE, 1 = OCCUPIED, 2 = UNKNOWN
    this.grid = new Uint8Array(this.cols * this.rows);
    this.obstacles = [];
    this.manualEdits = [];
    this.undoStack = [];
  }

  clearObstacles() {
    this.grid.fill(CELL_STATE.FREE);
    this.obstacles = [];
    this.manualEdits = [];
    this.undoStack = [];
  }

  markAllUnknown() {
    this.grid.fill(CELL_STATE.UNKNOWN);
  }

  /**
   * Populates FREE floor cells from observed 3D points near the floor plane.
   * Unobserved cells remain UNKNOWN (2) rather than being marked FREE.
   */
  markObservedFloorFromPoints(positionsFlat, floorY = 0.0, toleranceM = 0.24) {
    if (!positionsFlat || positionsFlat.length < 3) return 0;
    const newlyFree = [];
    for (let i = 0; i < positionsFlat.length; i += 3) {
      const x = positionsFlat[i];
      const y = positionsFlat[i + 1];
      const z = positionsFlat[i + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      if (Math.abs(y - floorY) <= toleranceM) {
        const g = this.worldToGrid(x, z);
        if (!g.outOfBounds) {
          const idx = g.row * this.cols + g.col;
          if (this.grid[idx] === CELL_STATE.UNKNOWN) {
            this.grid[idx] = CELL_STATE.FREE;
            newlyFree.push(g);
          }
        }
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
            }
          }
        }
      }
    }
    return newlyFree.length;
  }

  /**
   * Manual map correction: mark a circular world region as FREE (0) or OCCUPIED (1).
   * Stores undo snapshot separately from auto-detected geometry.
   */
  setCellStateWorld(x, z, state, radiusM = 0.35) {
    const center = this.worldToGrid(x, z);
    if (center.outOfBounds) return false;

    const rCells = Math.max(0, Math.round(radiusM / this.cellSize));
    const snapshot = [];
    for (let dr = -rCells; dr <= rCells; dr++) {
      for (let dc = -rCells; dc <= rCells; dc++) {
        if (dc * dc + dr * dr > rCells * rCells + 0.5) continue;
        const c = center.col + dc;
        const r = center.row + dr;
        if (c < 0 || c >= this.cols || r < 0 || r >= this.rows) continue;
        const idx = r * this.cols + c;
        if (this.grid[idx] !== state) {
          snapshot.push({ idx, prev: this.grid[idx] });
          this.grid[idx] = state;
        }
      }
    }
    if (snapshot.length > 0) {
      this.undoStack.push(snapshot);
      this.manualEdits.push({ x, z, state, radiusM });
      return true;
    }
    return false;
  }

  undoLastEdit() {
    const snapshot = this.undoStack.pop();
    if (!snapshot) return false;
    for (const { idx, prev } of snapshot) {
      this.grid[idx] = prev;
    }
    this.manualEdits.pop();
    return true;
  }

  /**
   * Convert world (x, z) in meters to grid (col, row).
   * Returns { col, row, outOfBounds } — callers MUST check outOfBounds.
   */
  worldToGrid(x, z) {
    const col = Math.floor((x + this.widthMeters / 2) / this.cellSize);
    const row = Math.floor((z + this.depthMeters / 2) / this.cellSize);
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
    const x = (col + 0.5) * this.cellSize - this.widthMeters / 2;
    const z = (row + 0.5) * this.cellSize - this.depthMeters / 2;
    return { x, z };
  }

  /**
   * Register an axis-aligned bounding box obstacle (wall, sofa, desk, pillar)
   * with safety inflation radius so walking paths keep a comfortable clearance.
   */
  addObstacleBox(minX, minZ, maxX, maxZ, inflateMeters = 0.32, label = 'Obstacle') {
    this.obstacles.push({ minX, minZ, maxX, maxZ, label });

    const start = this.worldToGrid(minX - inflateMeters, minZ - inflateMeters);
    const end = this.worldToGrid(maxX + inflateMeters, maxZ + inflateMeters);

    for (let r = start.row; r <= end.row; r++) {
      for (let c = start.col; c <= end.col; c++) {
        this.grid[r * this.cols + c] = CELL_STATE.OCCUPIED;
      }
    }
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
   * If start or target lies inside an inflated furniture/wall cell,
   * snap to the nearest walkable cell using Breadth-First Search.
   * Returns null if no walkable cell is found within maxRadius cells.
   */
  findNearestWalkableCell(col, row, allowUnknown = false) {
    if (this.isWalkable(col, row, allowUnknown)) return { col, row };

    const maxRadius = 25;
    for (let radius = 1; radius <= maxRadius; radius++) {
      for (let dr = -radius; dr <= radius; dr++) {
        for (let dc = -radius; dc <= radius; dc++) {
          if (Math.abs(dr) !== radius && Math.abs(dc) !== radius) continue;
          const nc = col + dc;
          const nr = row + dr;
          if (this.isWalkable(nc, nr, allowUnknown)) {
            return { col: nc, row: nr };
          }
        }
      }
    }
    return null;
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
      // Check if an adjacent free cell exists within 2 cells (0.5m) before rejecting as unknown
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
    const inOpen = new Uint8Array(totalCells);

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

    const openHeap = new MinHeap((cellIdx) => fScore[cellIdx]);
    openHeap.push(startIdx);
    inOpen[startIdx] = 1;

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
      const current = openHeap.pop();
      inOpen[current] = 0;

      if (current === endIdx) {
        found = true;
        break;
      }
      if (closed[current]) continue;
      closed[current] = 1;

      const curRow = Math.floor(current / this.cols);
      const curCol = current % this.cols;

      for (const [dc, dr, stepCost] of dirs) {
        const nc = curCol + dc;
        const nr = curRow + dr;

        if (!this.isWalkable(nc, nr, allowUnknown)) continue;
        // Prevent diagonal corner cutting across obstacles or unknown cells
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
          if (!inOpen[nIdx]) {
            openHeap.push(nIdx);
            inOpen[nIdx] = 1;
          } else {
            openHeap.push(nIdx);
          }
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
    let distanceM = 0;
    for (let i = 1; i < waypoints.length; i++) {
      distanceM += Math.hypot(waypoints[i].x - waypoints[i - 1].x, waypoints[i].z - waypoints[i - 1].z);
    }

    return { status: 'ok', waypoints, distanceM, reason: 'Route found.' };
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
    const steps = Math.ceil(dist * 3);

    for (let i = 0; i <= steps; i++) {
      const t = steps === 0 ? 0 : i / steps;
      const c = Math.round(cellA.col + dx * t);
      const r = Math.round(cellA.row + dy * t);
      if (!this.isWalkable(c, r, allowUnknown)) return false;
    }
    return true;
  }
}
