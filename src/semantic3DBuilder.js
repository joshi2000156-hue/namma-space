/**
 * Namma Space - Solid 3D Surface + Overlapping Surfel & SLAM Trajectory Renderer (`src/semantic3DBuilder.js`)
 * ============================================================================================================
 * Renders:
 *   1. Stitched Solid 3D Depth-Relief Surface Keyframe Meshes (`surface_meshes`) so walls, floors,
 *      desks, beds, and furniture form continuous, gap-free photorealistic 3D surfaces (no dots!).
 *   2. Dense Overlapping 3D Surfels (`gaussian_splats`) with a flat-top disk kernel (`3.8px - 12.0px`)
 *      that fuses adjacent points without ever bloating into giant blurry balls.
 *   3. Cyan 3D Camera Trajectory Line + White 3D Wireframe Camera Frustum (`slam_telemetry`).
 */

import * as THREE from 'three';

const textureLoader = new THREE.TextureLoader();

function loadHighResTexture(base64Str) {
  return new Promise((resolve) => {
    if (!base64Str) {
      resolve(null);
      return;
    }
    textureLoader.load(
      base64Str,
      (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.minFilter = THREE.LinearFilter;
        tex.magFilter = THREE.LinearFilter;
        resolve(tex);
      },
      undefined,
      () => resolve(null)
    );
  });
}

/**
 * Creates a dense overlapping 3D Surfel Cloud (`THREE.Points`) with a flat-top disk kernel
 * (`3.8px – 12.0px`) so adjacent points touch seamlessly without giant blurry balls or tiny separated dots!
 */
export function create3DGaussianSplatCloud(splatData) {
  const count = splatData.count || 0;
  if (count === 0 || !splatData.positions) return null;

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(splatData.positions, 3));
  geom.setAttribute('aColor', new THREE.Float32BufferAttribute(splatData.colors, 3));

  const scales =
    splatData.scales && splatData.scales.length === count
      ? splatData.scales
      : new Float32Array(count).fill(0.028);
  const opacities =
    splatData.opacities && splatData.opacities.length === count
      ? splatData.opacities
      : new Float32Array(count).fill(0.96);

  geom.setAttribute('aScale', new THREE.Float32BufferAttribute(scales, 1));
  geom.setAttribute('aOpacity', new THREE.Float32BufferAttribute(opacities, 1));
  geom.computeBoundingSphere();

  const focalPx = Math.max(window.innerWidth, window.innerHeight) * 0.62;

  const splatMaterial = new THREE.ShaderMaterial({
    uniforms: {
      uFocal: { value: focalPx }
    },
    vertexShader: /* glsl */ `
      attribute vec3 aColor;
      attribute float aScale;
      attribute float aOpacity;
      uniform float uFocal;
      varying vec3 vColor;
      varying float vOpacity;

      void main() {
        vColor = aColor;
        vOpacity = aOpacity;
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        float dist = max(0.35, -mvPosition.z);
        // Overlapping surfel disk size: eliminates gaps between dots while staying crisp!
        gl_PointSize = clamp((aScale * uFocal) / dist, 3.8, 12.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vColor;
      varying float vOpacity;

      void main() {
        vec2 coord = (gl_PointCoord - vec2(0.5)) * 2.0;
        float r2 = dot(coord, coord);
        if (r2 > 1.0) discard;

        // Solid flat-top surfel core (r2 < 0.55 is 100% solid, smooth edge feathering on rim)
        float rim = 1.0 - smoothstep(0.55, 1.0, r2);
        float alpha = vOpacity * rim;
        if (alpha < 0.25) discard;

        gl_FragColor = vec4(vColor, alpha);
      }
    `,
    transparent: true,
    depthTest: true,
    depthWrite: true
  });

  const points = new THREE.Points(geom, splatMaterial);
  points.name = 'SLAMSurfelCloud_3D';
  return points;
}

/**
 * Creates the White 3D Wireframe Camera Frustum Pyramid + Pink Optical Center Dot (`0xff2a85`)
 * and Cyan 3D Camera Trajectory Line (`0x38bdf8`).
 */
function createSlamTrajectoryAndFrustumGroup(slamTelemetry) {
  const group = new THREE.Group();
  group.name = 'SLAM_TrajectoryAndFrustum';

  let trajectoryLine = null;
  if (Array.isArray(slamTelemetry?.trajectory) && slamTelemetry.trajectory.length >= 2) {
    const pts = slamTelemetry.trajectory.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    const trajGeom = new THREE.BufferGeometry().setFromPoints(pts);
    const trajMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, linewidth: 2 });
    trajectoryLine = new THREE.Line(trajGeom, trajMat);
    trajectoryLine.name = 'SLAM_TrajectoryLine';
    group.add(trajectoryLine);
  }

  let frustumGroup = null;
  const pose = slamTelemetry?.final_camera_pose;
  if (pose && Array.isArray(pose.position)) {
    const frustum = new THREE.Group();
    frustum.name = 'SLAM_CameraFrustum';
    const fZ = -0.34;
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
    frustum.add(new THREE.LineSegments(lineGeom, lineMat));

    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.03, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0xff2a85 })
    );
    frustum.add(dot);

    frustum.position.set(pose.position[0], pose.position[1], pose.position[2]);
    frustum.rotation.order = 'YXZ';
    frustum.rotation.y = pose.yaw || 0;
    frustum.rotation.x = pose.pitch || 0;
    frustumGroup = frustum;
    group.add(frustum);
  }

  group.userData.trajectoryLine = trajectoryLine;
  group.userData.frustumGroup = frustumGroup;
  return group;
}

/**
 * Builds a Three.js Mesh from a validated v1 surface_mesh object.
 * Returns null if the mesh is empty or has no triangles.
 */
export async function createReconstructedSurfaceMesh(sm, index = 0) {
  const verts = sm?.vertices || sm?.positions;
  const indices = sm?.indices;
  if (!verts || !indices || verts.length === 0 || indices.length === 0) {
    return null;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  geom.setIndex(indices);

  if (sm.normals && sm.normals.length === verts.length) {
    geom.setAttribute('normal', new THREE.Float32BufferAttribute(sm.normals, 3));
  } else {
    geom.computeVertexNormals();
  }

  const hasColors = Array.isArray(sm.colors) && sm.colors.length === verts.length;
  if (hasColors) {
    geom.setAttribute('color', new THREE.Float32BufferAttribute(sm.colors, 3));
  }

  if (sm.uvs && sm.uvs.length > 0) {
    geom.setAttribute('uv', new THREE.Float32BufferAttribute(sm.uvs, 2));
  }

  geom.computeBoundingSphere();

  const tex = sm.image_base64 ? await loadHighResTexture(sm.image_base64) : null;
  const mat = new THREE.MeshStandardMaterial({
    map: tex || null,
    color: hasColors || tex ? 0xffffff : 0x94a3b8,
    vertexColors: hasColors,
    roughness: 0.78,
    metalness: 0.05,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1
  });

  const mesh = new THREE.Mesh(geom, mat);
  mesh.name = sm.id || `ReconstructedSurfaceMesh_${index}`;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

/**
 * Disposes all geometries, materials, and textures inside a Three.js group.
 */
export function disposeSceneGroup(group) {
  if (!group) return;
  group.traverse((obj) => {
    if (obj.geometry) {
      obj.geometry.dispose();
    }
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (m.map) m.map.dispose();
        m.dispose();
      }
    }
  });
}

/**
 * Toggles visibility of reconstructed scene layers independently.
 */
export function setSceneLayerVisibility(rootGroup, { mesh, pointCloud, trajectory, frustum, referenceGrid } = {}) {
  const layers = rootGroup?.userData?.layers;
  if (!layers) return;
  if (typeof mesh === 'boolean' && layers.surfaceMeshGroup) layers.surfaceMeshGroup.visible = mesh;
  if (typeof pointCloud === 'boolean' && layers.pointCloud) layers.pointCloud.visible = pointCloud;
  if (typeof trajectory === 'boolean' && layers.trajectoryLine) layers.trajectoryLine.visible = trajectory;
  if (typeof frustum === 'boolean' && layers.frustumGroup) layers.frustumGroup.visible = frustum;
  if (typeof referenceGrid === 'boolean' && layers.referenceGridGroup) layers.referenceGridGroup.visible = referenceGrid;
}

/**
 * Switches surface mesh inspection mode: 'solid' | 'wireframe' | 'normals'.
 */
export function setMeshInspectionMode(rootGroup, mode = 'solid') {
  const meshGroup = rootGroup?.userData?.layers?.surfaceMeshGroup;
  if (!meshGroup) return;
  meshGroup.traverse((obj) => {
    if (!obj.isMesh) return;
    if (!obj.userData.solidMaterial) {
      obj.userData.solidMaterial = obj.material;
    }
    if (mode === 'normals') {
      if (!obj.userData.normalMaterial) {
        obj.userData.normalMaterial = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
      }
      obj.material = obj.userData.normalMaterial;
    } else {
      obj.material = obj.userData.solidMaterial;
      obj.material.wireframe = mode === 'wireframe';
      obj.material.needsUpdate = true;
    }
  });
}

/**
 * Exports a reconstructed surface mesh object to ASCII PLY for external inspection.
 */
export function exportSurfaceMeshToPly(sm) {
  const verts = sm?.vertices || sm?.positions || [];
  const indices = sm?.indices || [];
  const colors = sm?.colors || [];
  const vCount = Math.floor(verts.length / 3);
  const fCount = Math.floor(indices.length / 3);
  const hasCol = colors.length === verts.length;

  const lines = [
    'ply',
    'format ascii 1.0',
    `element vertex ${vCount}`,
    'property float x',
    'property float y',
    'property float z',
    ...(hasCol ? ['property uchar red', 'property uchar green', 'property uchar blue'] : []),
    `element face ${fCount}`,
    'property list uchar int vertex_indices',
    'end_header'
  ];

  for (let i = 0; i < vCount; i++) {
    const x = Number(verts[i * 3]).toFixed(4);
    const y = Number(verts[i * 3 + 1]).toFixed(4);
    const z = Number(verts[i * 3 + 2]).toFixed(4);
    if (hasCol) {
      const r = Math.max(0, Math.min(255, Math.round(colors[i * 3] * 255)));
      const g = Math.max(0, Math.min(255, Math.round(colors[i * 3 + 1] * 255)));
      const b = Math.max(0, Math.min(255, Math.round(colors[i * 3 + 2] * 255)));
      lines.push(`${x} ${y} ${z} ${r} ${g} ${b}`);
    } else {
      lines.push(`${x} ${y} ${z}`);
    }
  }
  for (let i = 0; i < fCount; i++) {
    lines.push(`3 ${indices[i * 3]} ${indices[i * 3 + 1]} ${indices[i * 3 + 2]}`);
  }
  return lines.join('\n');
}

/**
 * Development-only geometry diagnostics snapshot for a reconstructed sceneGraph.
 */
export function computeGeometryDiagnostics(sceneGraph = {}) {
  const meshes = Array.isArray(sceneGraph.surface_meshes) ? sceneGraph.surface_meshes : [];
  const sm = meshes[0] || {};
  const q = sceneGraph.quality || {};
  const sq = q.surface_quality || sm.quality || {};
  const fs = q.fusion_stats || {};
  const dims = sceneGraph.room_dimensions || {};
  return {
    rawPointCount: fs.raw_point_count ?? null,
    fusedPointCount: fs.fused_voxel_count ?? sceneGraph.gaussian_splat_count ?? null,
    independentFrames: fs.independent_frame_count ?? null,
    multiviewRatio: fs.multiview_ratio ?? null,
    vertexCount: sm.vertex_count ?? (sm.vertices ? Math.floor(sm.vertices.length / 3) : 0),
    triangleCount: sm.triangle_count ?? (sm.indices ? Math.floor(sm.indices.length / 3) : 0),
    connectedComponents: sq.connected_components ?? null,
    surfaceAreaM2: sq.surface_area_m2 ?? null,
    meshDensityTriPerM2: sq.mesh_density_tri_per_m2 ?? null,
    fusedPointCoveragePct: sq.fused_point_coverage_pct ?? null,
    avgEdgeLengthM: sq.avg_edge_length_m ?? null,
    maxEdgeLengthM: sq.max_edge_length_m ?? null,
    normalConsistencyRatio: sq.normal_consistency_ratio ?? null,
    degenerateTriangleCount: sq.degenerate_triangle_count ?? 0,
    rejectedInconsistentTriangles: sq.rejected_inconsistent_triangles ?? 0,
    boundingBox: {
      minX: dims.min_x ?? null,
      maxX: dims.max_x ?? null,
      minZ: dims.min_z ?? null,
      maxZ: dims.max_z ?? null,
      heightM: dims.height_m ?? null
    }
  };
}

/**
 * Builds the finalized 3D Solid Surface + Overlapping Surfel SLAM Scene.
 * Validates room_dimensions before rendering. Never uses fabricated fallback dims.
 */
export async function buildFinalized3DScene(sceneGraph, scene, pathfinder) {
  const rootGroup = new THREE.Group();
  rootGroup.name = 'NammaSpace_3DSlamScene';
  const interactableMeshes = [];

  pathfinder.clearObstacles();

  // C-11 fix: reject fabricated fallback dims — require real room_dimensions
  const dims = sceneGraph.room_dimensions;
  if (!dims || typeof dims.width_m !== 'number' || typeof dims.depth_m !== 'number') {
    console.error('[3DBuilder] Missing or invalid room_dimensions — cannot build scene');
    scene.add(rootGroup);
    return { rootGroup, interactableMeshes, roomDimensions: dims || {} };
  }

  const cx = (dims.min_x + dims.max_x) / 2;
  const cz = (dims.min_z + dims.max_z) / 2;
  const span = Math.max(5.5, Math.max(dims.width_m, dims.depth_m) * 1.45);

  // 1. Viewer Reference Grid (strictly separate from reconstructed floor geometry)
  const referenceGridGroup = new THREE.Group();
  referenceGridGroup.name = 'SLAM_ReferenceGrid';

  const floorPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(span, span),
    new THREE.MeshStandardMaterial({
      color: 0x121318,
      roughness: 0.95,
      metalness: 0.04
    })
  );
  floorPlane.rotation.x = -Math.PI / 2;
  floorPlane.position.set(cx, -0.01, cz);
  floorPlane.receiveShadow = true;
  floorPlane.name = 'SlamFloorGrid';
  referenceGridGroup.add(floorPlane);
  interactableMeshes.push(floorPlane);

  const gridHelper = new THREE.GridHelper(
    span,
    Math.round(span * 3),
    0x2dd4bf,
    0x232530
  );
  gridHelper.position.set(cx, 0.0, cz);
  gridHelper.material.opacity = 0.22;
  gridHelper.material.transparent = true;
  gridHelper.name = 'SlamReferenceGridHelper';
  referenceGridGroup.add(gridHelper);
  rootGroup.add(referenceGridGroup);

  // 2. Reconstructed 3D Surface Meshes (`surface_meshes`)
  const surfaceMeshGroup = new THREE.Group();
  surfaceMeshGroup.name = 'SLAM_SurfaceMeshes';
  const rawMeshes = sceneGraph.surface_meshes || [];
  for (let i = 0; i < rawMeshes.length; i++) {
    const mesh = await createReconstructedSurfaceMesh(rawMeshes[i], i);
    if (mesh) {
      surfaceMeshGroup.add(mesh);
      interactableMeshes.push(mesh);
    }
  }
  rootGroup.add(surfaceMeshGroup);

  // 3. Dense Overlapping 3D Surfel Cloud (`gaussian_splats`)
  let splatCloud = null;
  if (sceneGraph.gaussian_splats && sceneGraph.gaussian_splats.count > 0) {
    splatCloud = create3DGaussianSplatCloud(sceneGraph.gaussian_splats);
    if (splatCloud) {
      splatCloud.renderOrder = 2;
      rootGroup.add(splatCloud);
    }
  }

  // 4. Cyan 3D Camera Trajectory Line + White Wireframe Camera Frustum (`slam_telemetry`)
  let slamVis = null;
  if (sceneGraph.slam_telemetry) {
    slamVis = createSlamTrajectoryAndFrustumGroup(sceneGraph.slam_telemetry);
    slamVis.renderOrder = 3;
    rootGroup.add(slamVis);
  }

  rootGroup.userData.layers = {
    surfaceMeshGroup,
    pointCloud: splatCloud,
    trajectoryLine: slamVis?.userData?.trajectoryLine || null,
    frustumGroup: slamVis?.userData?.frustumGroup || null,
    referenceGridGroup
  };

  // 5. Build 2D Occupancy Grid from Observed Floor & Furniture Obstacles
  // Initialize grid as UNKNOWN (2) so unobserved space is NOT silently treated as walkable
  if (typeof pathfinder.markAllUnknown === 'function') {
    pathfinder.markAllUnknown();
  }
  let floorCellsMarked = 0;
  if (typeof pathfinder.markObservedFloorFromPoints === 'function') {
    if (sceneGraph.gaussian_splats?.positions?.length >= 3) {
      floorCellsMarked += pathfinder.markObservedFloorFromPoints(
        sceneGraph.gaussian_splats.positions,
        0.0,
        0.24,
        2
      );
    }
    // Also check reconstructed surface mesh vertices with upward normals if available
    const firstMesh = (sceneGraph.surface_meshes || [])[0];
    if (firstMesh?.vertices?.length >= 3) {
      floorCellsMarked += pathfinder.markObservedFloorFromPoints(
        firstMesh.vertices,
        0.0,
        0.24,
        1,
        firstMesh.normals || null
      );
    }
  }

  // Only physical floor-standing furniture classes become navigation obstacles
  const FURNITURE_HALF_SIZE = {
    couch: 0.48,
    bed: 0.65,
    'dining table': 0.55,
    refrigerator: 0.40,
    chair: 0.28,
    'potted plant': 0.22
  };

  for (const obs of sceneGraph.obstacles || []) {
    const cls = obs.class_name || '';
    const half = FURNITURE_HALF_SIZE[cls];
    if (half || !obs.class_name) {
      const r = half || 0.32;
      pathfinder.addObstacleBox(
        obs.x - r,
        obs.z - r,
        obs.x + r,
        obs.z + r,
        0.16,
        obs.label || cls || 'Obstacle'
      );
    }
  }

  scene.add(rootGroup);
  return { rootGroup, interactableMeshes, roomDimensions: dims, floorCellsMarked };
}
