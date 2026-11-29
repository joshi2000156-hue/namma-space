import test from 'node:test';
import assert from 'node:assert/strict';
import { IndoorPathfinder, CELL_STATE, CELL_SOURCE, MAP_SCHEMA_VERSION } from '../src/pathfinding.js';
import { LocalisationManager } from '../src/localisation.js';

test('validateCurveOrFallback rejects curve clipping an obstacle and falls back to safe polyline', () => {
  const pf = new IndoorPathfinder(10, 10, 0.25);
  pf.addObstacleBox(-0.3, -0.3, 0.3, 0.3, 0.1, 'Pillar');

  const safePoly = [
    { x: -2.0, z: 0.0 },
    { x: -0.8, z: 1.0 },
    { x: 2.0, z: 0.0 }
  ];
  // Simulated curve sample that cuts right through the pillar at (0, 0)
  const badCurve = [
    { x: -2.0, z: 0.0 },
    { x: 0.0, z: 0.0 },
    { x: 2.0, z: 0.0 }
  ];

  const res = pf.validateCurveOrFallback(safePoly, badCurve);
  assert.equal(res.usedFallbackPolyline, true);
  assert.equal(res.validation.valid, true);
  assert.deepEqual(res.points, safePoly);
});

test('markObservedFloorFromPoints requires minDensity >= 2 and keeps single outliers UNKNOWN', () => {
  const pf = new IndoorPathfinder(6, 6, 0.25);
  pf.markAllUnknown();

  // Single outlier point at (0, 0, 0) -> must NOT become FREE
  pf.markObservedFloorFromPoints([0.0, 0.0, 0.0], 0.0, 0.24, 2);
  assert.equal(pf.isWorldPointWalkable(0.0, 0.0), false);

  // Two observations in the same cell -> becomes FREE
  pf.markObservedFloorFromPoints([0.0, 0.0, 0.0, 0.05, 0.01, 0.05], 0.0, 0.24, 2);
  assert.equal(pf.isWorldPointWalkable(0.0, 0.0), true);
});

test('Map Editor Undo/Redo works across consecutive cell painting and obstacle add/delete', () => {
  const pf = new IndoorPathfinder(10, 10, 0.25);
  pf.markAllUnknown();

  // 1. Paint free
  pf.setCellStateWorld(0, 0, CELL_STATE.FREE, 0.3);
  assert.equal(pf.isWorldPointWalkable(0, 0), true);

  // 2. Add manual obstacle over (0, 0)
  const obs = pf.addManualObstacleRect(-0.4, -0.4, 0.4, 0.4, 'Box');
  assert.ok(obs);
  assert.equal(pf.manualObstacles.length, 1);
  assert.equal(pf.isWorldPointWalkable(0, 0), false);

  // 3. Undo obstacle -> cell returns to FREE
  assert.equal(pf.undoLastEdit(), true);
  assert.equal(pf.manualObstacles.length, 0);
  assert.equal(pf.isWorldPointWalkable(0, 0), true);

  // 4. Redo obstacle -> obstacle restored
  assert.equal(pf.redoLastEdit(), true);
  assert.equal(pf.manualObstacles.length, 1);
  assert.equal(pf.isWorldPointWalkable(0, 0), false);

  // 5. Remove obstacle -> restores underlying autoGrid
  assert.equal(pf.removeManualObstacle(obs.id), true);
  assert.equal(pf.manualObstacles.length, 0);
});

test('Map persistence export/import/reset preserves schema version and auto layer', () => {
  const pf = new IndoorPathfinder(8, 8, 0.5);
  pf.markAllUnknown();
  pf.setCellStateWorld(1.0, 1.0, CELL_STATE.FREE, 0.5);
  pf.addManualObstacleRect(-1.0, -1.0, -0.5, -0.5, 'Crate');

  const exported = pf.exportMapState();
  assert.equal(exported.schema_version, MAP_SCHEMA_VERSION);
  assert.equal(exported.manualObstacles.length, 1);

  const pf2 = new IndoorPathfinder(8, 8, 0.5);
  pf2.markAllUnknown();
  assert.equal(pf2.importMapState(exported), true);
  assert.equal(pf2.isWorldPointWalkable(1.0, 1.0), true);
  assert.equal(pf2.manualObstacles.length, 1);

  // Reset to automatic map restores UNKNOWN
  pf2.resetToAutomaticMap();
  assert.equal(pf2.isWorldPointWalkable(1.0, 1.0), false);
  assert.equal(pf2.manualObstacles.length, 0);
});

test('Out-of-bounds obstacle is rejected rather than clamped to edge', () => {
  const pf = new IndoorPathfinder(10, 10, 0.25);
  const added = pf.addObstacleBox(50, 50, 52, 52, 0.2, 'FarAway');
  assert.equal(added, false);
  assert.equal(pf.autoObstacles.length, 0);
});

test('LocalisationManager separates simulated position from sensor stream', () => {
  const loc = new LocalisationManager({ x: 0, y: 1.55, z: 0 });
  assert.equal(loc.isRealTracking, false);
  assert.equal(loc.getStatusLabel(), 'Simulated Position');

  loc.setSimulatedPosition(1.2, 1.55, -0.8, 0.5);
  assert.equal(loc.position.x, 1.2);
  assert.equal(loc.isRealTracking, false);

  assert.equal(loc.ingestSensorPose({ x: 2.0, y: 1.5, z: -1.0, yaw: 0.1, confidence: 0.9 }), true);
  assert.equal(loc.isRealTracking, true);
  assert.equal(loc.getStatusLabel(), 'Sensor Tracking');
});

test('Phase 2.5.1: resetForDimensions resizes all typed arrays, clears stale state, preserves identity & getter', () => {
  const pf = new IndoorPathfinder(36, 36, 0.25);
  const editorRef = pf; // simulates MapEditor2D holding reference

  // Populate old room state
  pf.addObstacleBox(-1, -1, 1, 1, 0.2, 'OldAuto');
  pf.addManualObstacleRect(2, 2, 3, 3, 'OldManual');
  pf.setCellStateWorld(0, 0, CELL_STATE.FREE, 0.3);
  assert.ok(pf.undoStack.length > 0);
  assert.equal(pf.obstacles.length, 2);

  // Invalid dimensions rejected
  assert.throws(() => pf.resetForDimensions(0, 5, 0.25), RangeError);
  assert.throws(() => pf.resetForDimensions(5, -2, 0.25), RangeError);
  assert.throws(() => pf.resetForDimensions(5, 5, NaN), RangeError);

  // A. Dimension changes
  pf.resetForDimensions(6.4, 5.2, 0.25);
  const expectedCols = Math.ceil(6.4 / 0.25);
  const expectedRows = Math.ceil(5.2 / 0.25);
  const expectedLen = expectedCols * expectedRows;

  assert.equal(pf.cols, expectedCols);
  assert.equal(pf.rows, expectedRows);
  assert.equal(pf.grid.length, expectedLen);
  assert.equal(pf.sourceGrid.length, expectedLen);
  assert.equal(pf.autoGrid.length, expectedLen);
  assert.equal(pf.autoSourceGrid.length, expectedLen);

  // B. New-room state is UNKNOWN and stale history/obstacles cleared
  assert.equal(pf.autoObstacles.length, 0);
  assert.equal(pf.manualObstacles.length, 0);
  assert.equal(pf.obstacles.length, 0);
  assert.equal(pf.undoStack.length, 0);
  assert.equal(pf.redoStack.length, 0);
  assert.ok(pf.grid.every((v) => v === CELL_STATE.UNKNOWN));

  // D. Object identity preserved
  assert.strictEqual(editorRef, pf);
  assert.equal(editorRef.cols, expectedCols);

  // C. Post-resize operations work cleanly
  pf.markAllUnknown();
  pf.markObservedFloorFromPoints([0, 0, 0, 0.01, 0.01, 0.01], 0.0, 0.24, 2);
  assert.equal(pf.isWorldPointWalkable(0, 0), true);
  assert.equal(pf.addObstacleBox(1.0, 1.0, 1.4, 1.4, 0.1, 'Chair'), true);
  assert.ok(pf.addManualObstacleRect(-1.5, -1.5, -1.0, -1.0, 'Table'));
  pf.snapshotAutoLayer();
  const exported = pf.exportMapState();
  assert.equal(pf.importMapState(exported), true);
  pf.resetToAutomaticMap();
  assert.equal(pf.manualObstacles.length, 0);

  // E. Getter integrity: combines auto + manual and rejects direct assignment
  pf.addManualObstacleRect(-1.5, -1.5, -1.0, -1.0, 'Table2');
  assert.equal(pf.obstacles.length, pf.autoObstacles.length + pf.manualObstacles.length);
  assert.throws(() => {
    pf.obstacles = [];
  }, TypeError);
});
