import test from 'node:test';
import assert from 'node:assert/strict';
import { IndoorPathfinder, CELL_STATE, computeRouteInstructions } from '../src/pathfinding.js';
import { validateSceneGraph, isSceneUsable, countNonFinitePositions } from '../src/types/sceneSchema.js';

test('1. Straight path on empty grid', () => {
  const pf = new IndoorPathfinder(10, 10, 0.25);
  const path = pf.findPath(-3, 0, 3, 0);
  assert.ok(path.length >= 2);
  assert.ok(Math.abs(path[0].x - (-3)) < 0.3);
  assert.ok(Math.abs(path[path.length - 1].x - 3) < 0.3);
});

test('2. Path around a single obstacle', () => {
  const pf = new IndoorPathfinder(12, 12, 0.25);
  pf.addObstacleBox(-0.5, -1.5, 0.5, 1.5, 0.25, 'Wall');
  const path = pf.findPath(-3, 0, 3, 0);
  assert.ok(path.length >= 3);
  // Every waypoint must be walkable
  for (const wp of path) {
    assert.equal(pf.isWorldPointWalkable(wp.x, wp.z), true);
  }
});

test('3. Path around multiple obstacles', () => {
  const pf = new IndoorPathfinder(16, 12, 0.25);
  pf.addObstacleBox(-2, -3, -1, 2, 0.2, 'Wall1');
  pf.addObstacleBox(1, -2, 2, 3, 0.2, 'Wall2');
  const path = pf.findPath(-5, 0, 5, 0);
  assert.ok(path.length >= 3);
  for (const wp of path) {
    assert.equal(pf.isWorldPointWalkable(wp.x, wp.z), true);
  }
});

test('4. Blocked destination with no nearby walkable cell returns []', () => {
  const pf = new IndoorPathfinder(10, 10, 0.5);
  // Fill entire grid as occupied
  pf.grid.fill(1);
  const path = pf.findPath(-2, -2, 2, 2);
  assert.deepEqual(path, []);
});

test('5. Blocked start with no nearby walkable cell returns []', () => {
  const pf = new IndoorPathfinder(30, 30, 0.5);
  pf.grid.fill(1);
  // Leave only far corner walkable (> 25 cells away from center)
  pf.grid[0] = 0;
  const path = pf.findPath(12, 12, -14.75, -14.75);
  assert.deepEqual(path, []);
});

test('6. Out-of-bounds destination is rejected', () => {
  const pf = new IndoorPathfinder(10, 10, 0.25);
  assert.deepEqual(pf.findPath(0, 0, 100, 100), []);
  assert.deepEqual(pf.findPath(-50, 0, 0, 0), []);
  assert.equal(pf.worldToGrid(100, 0).outOfBounds, true);
  assert.equal(pf.isWorldPointWalkable(100, 0), false);
});

test('7. Sealed room (no available route) returns []', () => {
  const pf = new IndoorPathfinder(10, 10, 0.25);
  // Full vertical wall dividing left and right halves
  pf.addObstacleBox(-0.3, -5, 0.3, 5, 0.25, 'Divider');
  const path = pf.findPath(-3, 0, 3, 0);
  assert.deepEqual(path, []);
});

test('8. Diagonal corner cutting is prevented', () => {
  const pf = new IndoorPathfinder(2, 2, 1.0);
  // 2x2 grid. Block (1, 0) and (0, 1) so the only way from (0,0) to (1,1) would be diagonal corner cutting
  pf.grid[0 * pf.cols + 1] = 1;
  pf.grid[1 * pf.cols + 0] = 1;
  const path = pf.findPath(-0.5, -0.5, 0.5, 0.5);
  assert.deepEqual(path, []);
});

test('9. Different grid resolutions & non-square environments', () => {
  const pf = new IndoorPathfinder(20, 8, 0.5);
  assert.equal(pf.cols, 40);
  assert.equal(pf.rows, 16);
  const path = pf.findPath(-8, -2, 8, 2);
  assert.ok(path.length >= 2);
});

test('10. UNKNOWN cells (state 2) are non-traversable', () => {
  const pf = new IndoorPathfinder(6, 6, 0.5);
  // Mark a vertical band of UNKNOWN cells
  const midCol = Math.floor(pf.cols / 2);
  for (let r = 0; r < pf.rows; r++) {
    pf.grid[r * pf.cols + midCol] = 2;
  }
  const path = pf.findPath(-2, 0, 2, 0);
  assert.deepEqual(path, []);
});

test('11. findNearestWalkableCell returns null when no cell exists', () => {
  const pf = new IndoorPathfinder(4, 4, 0.5);
  pf.grid.fill(1);
  assert.equal(pf.findNearestWalkableCell(4, 4), null);
});

test('12. Scene schema validation rejects malformed scenes and accepts valid ones', () => {
  assert.equal(validateSceneGraph(null).valid, false);
  assert.equal(validateSceneGraph({ status: 'error' }).valid, false);

  const validScene = {
    status: 'ok',
    room_dimensions: {
      width_m: 4.5,
      depth_m: 3.8,
      height_m: 2.6,
      min_x: -2.25,
      max_x: 2.25,
      min_z: -1.9,
      max_z: 1.9
    },
    gaussian_splats: {
      count: 2,
      positions: [0, 0, 0, 1, 1, 1],
      colors: [0.5, 0.5, 0.5, 0.8, 0.8, 0.8]
    }
  };
  assert.equal(validateSceneGraph(validScene).valid, true);
  assert.equal(countNonFinitePositions(validScene.gaussian_splats), 0);
  // Too few splats -> not usable
  assert.equal(isSceneUsable(validScene), false);
});

test('13. Observed floor projection keeps unobserved cells UNKNOWN and manual map edit/undo works', () => {
  const pf = new IndoorPathfinder(10, 10, 0.25);
  pf.markAllUnknown();
  assert.equal(pf.isWorldPointWalkable(0, 0), false);

  const floorPts = [];
  for (let x = -2.0; x <= 2.0; x += 0.2) {
    floorPts.push(x, 0.02, 0.0);
  }
  pf.markObservedFloorFromPoints(floorPts, 0.0, 0.2);
  assert.equal(pf.isWorldPointWalkable(0, 0), true);

  const resUnknown = pf.findPathWithStatus(-1.5, 0, 4.0, 4.0, { allowUnknown: false });
  assert.equal(resUnknown.status, 'unknown_target');
  assert.equal(resUnknown.waypoints.length, 0);

  assert.equal(pf.isWorldPointWalkable(3.0, 0.0), false);
  pf.setCellStateWorld(3.0, 0.0, CELL_STATE.FREE, 0.3);
  assert.equal(pf.isWorldPointWalkable(3.0, 0.0), true);
  assert.equal(pf.undoLastEdit(), true);
  assert.equal(pf.isWorldPointWalkable(3.0, 0.0), false);
});

test('14. Narrow passage between obstacles is navigated safely', () => {
  const pf = new IndoorPathfinder(10, 10, 0.25);
  pf.addObstacleBox(-0.5, -5, 0.5, -0.6, 0.1, 'NorthWall');
  pf.addObstacleBox(-0.5, 0.6, 0.5, 5, 0.1, 'SouthWall');
  const res = pf.findPathWithStatus(-3, 0, 3, 0);
  assert.equal(res.status, 'ok');
  assert.ok(res.waypoints.length >= 2);
});


test('15. Phase 2.7B: Coordinate offset originX/originZ, doorway preservation, disconnected corridors & route instructions', () => {
  // Coordinate offset (Case K): hallway centered at (12.5, -8.0)
  const pf = new IndoorPathfinder(6, 10, 0.25, 12.5, -8.0);
  pf.markAllUnknown();

  // Floor points along an L-shaped corridor inside offset bounds
  const floorPts = [];
  for (let z = -12.0; z <= -4.0; z += 0.15) {
    for (let x = 11.8; x <= 13.2; x += 0.15) {
      floorPts.push(x, 0.0, z);
    }
  }
  pf.markObservedFloorFromPoints(floorPts, 0.0, 0.24, 2);

  // World <-> grid inverse check
  const g = pf.worldToGrid(12.5, -11.5);
  assert.equal(g.outOfBounds, false);
  const w = pf.gridToWorld(g.col, g.row);
  assert.ok(Math.abs(w.x - 12.5) <= 0.13);
  assert.ok(Math.abs(w.z - (-11.5)) <= 0.13);

  // Doorway header points above 1.8m (y = 2.0m) must NOT block the doorway at z = -8.0 (Case I)
  const doorHeaderPts = [];
  for (let x = 11.8; x <= 13.2; x += 0.1) {
    for (let k = 0; k < 10; k++) {
      doorHeaderPts.push(x, 2.0, -8.0);
    }
  }
  pf.markWallObstaclesFromPoints(doorHeaderPts, 0.0, 0.28, 1.75, 5);
  const pathThroughDoor = pf.findPath(12.5, -4.5, 12.5, -11.5);
  assert.ok(pathThroughDoor.length >= 2);

  // Disconnected corridor separated by UNKNOWN/OCCUPIED (Case J)
  const pfDisc = new IndoorPathfinder(10, 10, 0.25, 0, 0);
  pfDisc.markAllUnknown();
  const c1 = [], c2 = [];
  for (let z = -3; z <= 3; z += 0.15) {
    c1.push(-2.5, 0.0, z, -2.4, 0.0, z);
    c2.push(2.5, 0.0, z, 2.4, 0.0, z);
  }
  pfDisc.markObservedFloorFromPoints([...c1, ...c2], 0.0, 0.24, 2);
  assert.equal(pfDisc.getGridStats().connectedWalkableComponents, 2);
  assert.equal(pfDisc.findPath(-2.5, 0, 2.5, 0).length, 0);

  // Turn-by-turn route instructions
  const instr = computeRouteInstructions([
    { x: 0, z: 0 },
    { x: 0, z: -3 },
    { x: 3, z: -3 }
  ]);
  assert.ok(instr.some((s) => s.type === 'turn_right' || s.type === 'turn_left'));
  assert.equal(instr[instr.length - 1].type, 'arrive');
});
