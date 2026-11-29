import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { validateSurfaceMesh, validateSceneGraph } from '../src/types/sceneSchema.js';
import {
  createReconstructedSurfaceMesh,
  disposeSceneGroup,
  setSceneLayerVisibility,
  setMeshInspectionMode,
  exportSurfaceMeshToPly,
  computeGeometryDiagnostics
} from '../src/semantic3DBuilder.js';

test('validateSurfaceMesh accepts valid empty mesh and valid triangle mesh', () => {
  const emptyMesh = {
    vertices: [],
    indices: [],
    normals: [],
    colors: [],
    vertex_count: 0,
    triangle_count: 0,
    coordinate_system: 'right-handed',
    units: 'meters',
    quality: { confidence: 0, is_partial: true }
  };
  assert.equal(validateSurfaceMesh(emptyMesh).valid, true);

  const validMesh = {
    vertices: [0, 0, 0, 1, 0, 0, 0, 0, 1],
    indices: [0, 1, 2],
    normals: [0, 1, 0, 0, 1, 0, 0, 1, 0],
    colors: [0.5, 0.5, 0.5, 0.6, 0.6, 0.6, 0.7, 0.7, 0.7],
    vertex_count: 3,
    triangle_count: 1,
    coordinate_system: 'right-handed',
    units: 'meters',
    quality: { confidence: 0.9, is_partial: false }
  };
  assert.equal(validateSurfaceMesh(validMesh).valid, true);
});

test('validateSurfaceMesh rejects out-of-bounds indices, degenerate triangles, and non-finite vertices', () => {
  assert.equal(
    validateSurfaceMesh({
      vertices: [0, 0, 0, 1, 0, 0, 0, 0, 1],
      indices: [0, 1, 9],
      vertex_count: 3,
      triangle_count: 1
    }).valid,
    false
  );

  assert.equal(
    validateSurfaceMesh({
      vertices: [0, 0, 0, 1, 0, 0, 0, 0, 1],
      indices: [0, 1, 1],
      vertex_count: 3,
      triangle_count: 1
    }).valid,
    false
  );

  assert.equal(
    validateSurfaceMesh({
      vertices: [0, NaN, 0, 1, 0, 0, 0, 0, 1],
      indices: [0, 1, 2],
      vertex_count: 3,
      triangle_count: 1
    }).valid,
    false
  );
});

test('validateSceneGraph validates nested surface_meshes', () => {
  const sg = {
    status: 'ok',
    room_dimensions: {
      width_m: 4, depth_m: 4, height_m: 2.6,
      min_x: -2, max_x: 2, min_z: -2, max_z: 2
    },
    surface_meshes: [
      {
        vertices: [0, 0, 0, 1, 0, 0, 0, 0, 1],
        indices: [0, 1, 99],
        vertex_count: 3,
        triangle_count: 1
      }
    ]
  };
  const res = validateSceneGraph(sg);
  assert.equal(res.valid, false);
  assert.ok(res.errors.some((e) => e.includes('surface_meshes[0]')));
});

test('createReconstructedSurfaceMesh creates BufferGeometry with normals and colors, and disposeSceneGroup cleans up', async () => {
  const emptyResult = await createReconstructedSurfaceMesh({
    vertices: [],
    indices: [],
    vertex_count: 0,
    triangle_count: 0
  });
  assert.equal(emptyResult, null);

  const mesh = await createReconstructedSurfaceMesh({
    vertices: [0, 0, 0, 1, 0, 0, 0, 0, 1],
    indices: [0, 1, 2],
    normals: [0, 1, 0, 0, 1, 0, 0, 1, 0],
    colors: [0.2, 0.4, 0.8, 0.2, 0.4, 0.8, 0.2, 0.4, 0.8],
    vertex_count: 3,
    triangle_count: 1
  });
  assert.ok(mesh instanceof THREE.Mesh);
  assert.equal(mesh.geometry.getAttribute('position').count, 3);
  assert.equal(mesh.geometry.getAttribute('normal').count, 3);
  assert.equal(mesh.geometry.getAttribute('color').count, 3);
  assert.equal(mesh.geometry.getIndex().count, 3);

  const root = new THREE.Group();
  const meshGroup = new THREE.Group();
  meshGroup.add(mesh);
  root.add(meshGroup);
  root.userData.layers = {
    surfaceMeshGroup: meshGroup,
    pointCloud: new THREE.Points(),
    trajectoryLine: new THREE.Line(),
    frustumGroup: new THREE.Group(),
    referenceGridGroup: new THREE.Group()
  };

  setSceneLayerVisibility(root, { mesh: false, pointCloud: true, trajectory: false, frustum: true, referenceGrid: false });
  assert.equal(meshGroup.visible, false);
  assert.equal(root.userData.layers.pointCloud.visible, true);
  assert.equal(root.userData.layers.trajectoryLine.visible, false);

  setMeshInspectionMode(root, 'wireframe');
  assert.equal(mesh.material.wireframe, true);
  setMeshInspectionMode(root, 'normals');
  assert.ok(mesh.material instanceof THREE.MeshNormalMaterial);
  setMeshInspectionMode(root, 'solid');
  assert.equal(mesh.material.wireframe, false);

  const ply = exportSurfaceMeshToPly({
    vertices: [0, 0, 0, 1, 0, 0, 0, 0, 1],
    indices: [0, 1, 2],
    colors: [1, 0, 0, 0, 1, 0, 0, 0, 1]
  });
  assert.ok(ply.startsWith('ply\nformat ascii 1.0'));
  assert.ok(ply.includes('element vertex 3'));
  assert.ok(ply.includes('element face 1'));
  assert.ok(ply.includes('3 0 1 2'));

  const diag = computeGeometryDiagnostics({
    gaussian_splat_count: 100,
    room_dimensions: { min_x: -1, max_x: 1, min_z: -1, max_z: 1, height_m: 2.5 },
    quality: {
      fusion_stats: { raw_point_count: 500, fused_voxel_count: 100, independent_frame_count: 5, multiview_ratio: 0.6 },
      surface_quality: {
        connected_components: 1,
        surface_area_m2: 4.0,
        mesh_density_tri_per_m2: 25,
        fused_point_coverage_pct: 88.5,
        avg_edge_length_m: 0.09,
        max_edge_length_m: 0.14,
        normal_consistency_ratio: 0.96
      }
    },
    surface_meshes: [{ vertex_count: 3, triangle_count: 1 }]
  });
  assert.equal(diag.rawPointCount, 500);
  assert.equal(diag.fusedPointCoveragePct, 88.5);
  assert.equal(diag.normalConsistencyRatio, 0.96);
  assert.equal(root.userData.layers.frustumGroup.visible, true);
  assert.equal(root.userData.layers.referenceGridGroup.visible, false);

  // Should not throw when disposing
  disposeSceneGroup(root);
});
