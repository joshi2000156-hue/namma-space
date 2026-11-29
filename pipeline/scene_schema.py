"""
Namma Space - Scene Schema Validator (Python mirror of src/types/sceneSchema.js)
Version 1 — Right-handed coordinate system, Y-up, units in meters.
"""

import math
from typing import Any, Dict, List, Tuple

SCHEMA_VERSION = 1


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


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
        for field in ("width_m", "depth_m", "height_m", "min_x", "max_x", "min_z", "max_z"):
            if not _is_finite_number(d.get(field)):
                errors.append(f"room_dimensions.{field} is missing or non-finite")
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

    return len(errors) == 0, errors
