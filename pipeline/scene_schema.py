"""
Namma Space - Scene Schema Validator (Python mirror of src/types/sceneSchema.js)
Version 1 — Right-handed coordinate system, Y-up, units in meters.
"""

import math
from typing import Any, Dict, List, Tuple

SCHEMA_VERSION = 1


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_surface_mesh(sm: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validates a single surface mesh object against the v1 mesh contract.
    Empty meshes (vertex_count == 0, triangle_count == 0) are valid.
    """
    errors: List[str] = []
    if not isinstance(sm, dict):
        return False, ["Surface mesh entry is not a dict"]

    v_count = sm.get("vertex_count")
    t_count = sm.get("triangle_count")
    if not isinstance(v_count, int) or isinstance(v_count, bool) or v_count < 0:
        errors.append("surface_mesh.vertex_count must be a non-negative integer")
        return False, errors
    if not isinstance(t_count, int) or isinstance(t_count, bool) or t_count < 0:
        errors.append("surface_mesh.triangle_count must be a non-negative integer")
        return False, errors

    vertices = sm.get("vertices")
    indices = sm.get("indices")
    normals = sm.get("normals")
    colors = sm.get("colors")

    if not isinstance(vertices, list) or len(vertices) != v_count * 3:
        errors.append(f"surface_mesh.vertices length mismatch: expected {v_count * 3}")
    elif not all(_is_finite_number(v) for v in vertices):
        errors.append("surface_mesh.vertices contains non-finite values")

    if not isinstance(indices, list) or len(indices) != t_count * 3:
        errors.append(f"surface_mesh.indices length mismatch: expected {t_count * 3}")
    else:
        for i in range(0, len(indices), 3):
            if i + 2 >= len(indices):
                break
            a, b, c = indices[i], indices[i + 1], indices[i + 2]
            if not (
                isinstance(a, int) and not isinstance(a, bool) and 0 <= a < v_count
                and isinstance(b, int) and not isinstance(b, bool) and 0 <= b < v_count
                and isinstance(c, int) and not isinstance(c, bool) and 0 <= c < v_count
            ):
                errors.append(f"surface_mesh.indices out of bounds at triangle {i // 3}")
                break
            if a == b or b == c or a == c:
                errors.append(f"surface_mesh.indices contains degenerate triangle at {i // 3}")
                break

    if normals is not None:
        if not isinstance(normals, list) or len(normals) != v_count * 3:
            errors.append(f"surface_mesh.normals length mismatch: expected {v_count * 3}")
        elif not all(_is_finite_number(n) for n in normals):
            errors.append("surface_mesh.normals contains non-finite values")

    if colors is not None:
        if not isinstance(colors, list) or len(colors) != v_count * 3:
            errors.append(f"surface_mesh.colors length mismatch: expected {v_count * 3}")
        elif not all(_is_finite_number(c) for c in colors):
            errors.append("surface_mesh.colors contains non-finite values")

    if sm.get("coordinate_system") not in (None, "right-handed"):
        errors.append(f"surface_mesh.coordinate_system must be 'right-handed', got {sm.get('coordinate_system')}")
    if sm.get("units") not in (None, "meters"):
        errors.append(f"surface_mesh.units must be 'meters', got {sm.get('units')}")

    return len(errors) == 0, errors


def validate_scene_graph(sg: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validates a scene graph dictionary produced by the SLAM pipeline.
    Returns (valid: bool, errors: list[str]).
    """
    errors: List[str] = []

    if not isinstance(sg, dict):
        return False, ["Scene graph is not a dict"]

    if sg.get("status") != "ok":
        errors.append(f"Scene status is not 'ok': {sg.get('status')}")

    d = sg.get("room_dimensions")
    if not isinstance(d, dict):
        errors.append("Missing room_dimensions")
    else:
        for field in ("width_m", "depth_m", "min_x", "max_x", "min_z", "max_z"):
            if not _is_finite_number(d.get(field)):
                errors.append(f"room_dimensions.{field} is missing or non-finite")
        if d.get("height_m") is not None and not _is_finite_number(d.get("height_m")):
            errors.append("room_dimensions.height_m must be a finite number or None")
        if _is_finite_number(d.get("width_m")) and d["width_m"] < 0.5:
            errors.append(f"room_dimensions.width_m is unrealistically small: {d['width_m']}m")
        if _is_finite_number(d.get("depth_m")) and d["depth_m"] < 0.5:
            errors.append(f"room_dimensions.depth_m is unrealistically small: {d['depth_m']}m")

    splats = sg.get("gaussian_splats")
    if splats is not None:
        if not isinstance(splats, dict) or not _is_finite_number(splats.get("count")):
            errors.append("gaussian_splats.count is missing")
        elif splats["count"] > 0:
            count = int(splats["count"])
            positions = splats.get("positions")
            colors = splats.get("colors")
            if not isinstance(positions, list) or len(positions) != count * 3:
                got = len(positions) if isinstance(positions, list) else type(positions).__name__
                errors.append(f"gaussian_splats.positions length mismatch: expected {count * 3}, got {got}")
            if not isinstance(colors, list) or len(colors) != count * 3:
                got = len(colors) if isinstance(colors, list) else type(colors).__name__
                errors.append(f"gaussian_splats.colors length mismatch: expected {count * 3}, got {got}")

    traj = (sg.get("slam_telemetry") or {}).get("trajectory", sg.get("trajectory"))
    if traj is not None and not isinstance(traj, list):
        errors.append("trajectory must be a list if present")

    if "pois" in sg and not isinstance(sg["pois"], list):
        errors.append("pois must be a list if present")

    if "obstacles" in sg and not isinstance(sg["obstacles"], list):
        errors.append("obstacles must be a list if present")

    if "surface_meshes" in sg:
        if not isinstance(sg["surface_meshes"], list):
            errors.append("surface_meshes must be a list if present")
        else:
            for idx, sm in enumerate(sg["surface_meshes"]):
                sm_ok, sm_errs = validate_surface_mesh(sm)
                if not sm_ok:
                    errors.extend([f"surface_meshes[{idx}]: {e}" for e in sm_errs])

    return len(errors) == 0, errors
