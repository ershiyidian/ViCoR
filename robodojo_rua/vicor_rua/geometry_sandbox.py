"""Calibrated 3D camera math & safe Python geometry inspection tool (`inspect_geometry`).

Implements the Clean-RUA / JustRUA geometry substrate on top of `uni-robot-agent`
snapshot calibration (`intrinsic_K` with integer pixel centers `(col_u, row_v)`
and rigid `T_world_from_optical`).
"""

from __future__ import annotations

import contextlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from uni_robot_agent.services.environment.snapshots import CameraFrame
from uni_robot_agent.tools.gripper.pose import quaternion_to_rpy
from uni_robot_agent.tools.scene.geometry import fit_plane
from uni_robot_agent.tools.scene.triangulation import triangulate


def ray_plane_xyz(
    intrinsic_K: Any,
    T_world_from_optical: Any,
    col_u: float,
    row_v: float,
    z_world: float,
) -> list[float]:
    """Intersect calibrated camera pixel ray `(col_u, row_v)` with world horizontal plane `z = z_world`."""
    K = np.asarray(intrinsic_K, dtype=np.float64)
    T = np.asarray(T_world_from_optical, dtype=np.float64)
    if K.shape != (3, 3) or T.shape != (4, 4):
        raise ValueError(f"Expected K(3,3) and T(4,4), got {K.shape} and {T.shape}")
    uv1 = np.array([float(col_u), float(row_v), 1.0], dtype=np.float64)
    ray_opt = np.linalg.solve(K, uv1)
    ray_world = T[:3, :3] @ ray_opt
    origin_world = T[:3, 3]
    if abs(float(ray_world[2])) < 1e-8:
        raise ValueError("Camera ray is nearly parallel to horizontal world plane")
    depth_scale = (float(z_world) - float(origin_world[2])) / float(ray_world[2])
    if depth_scale <= 0.0:
        raise ValueError(
            f"Plane z={z_world:.4f} lies behind camera origin z={origin_world[2]:.4f} along pixel ({col_u:.1f}, {row_v:.1f})"
        )
    pt = origin_world + depth_scale * ray_world
    return [round(float(v), 5) for v in pt]


def project_world_to_uv(
    intrinsic_K: Any,
    T_world_from_optical: Any,
    xyz_world: Any,
) -> dict[str, Any]:
    """Project a 3D world point `[x, y, z]` into pixel coordinates `(col_u, row_v)` and optical depth."""
    K = np.asarray(intrinsic_K, dtype=np.float64)
    T = np.asarray(T_world_from_optical, dtype=np.float64)
    xyz = np.asarray(xyz_world, dtype=np.float64).reshape(3)
    optical = T[:3, :3].T @ (xyz - T[:3, 3])
    if float(optical[2]) <= 1e-6:
        return {"in_front": False, "depth_m": float(optical[2]), "col_u": None, "row_v": None}
    uvw = K @ optical
    u = float(uvw[0] / uvw[2])
    v = float(uvw[1] / uvw[2])
    return {
        "in_front": True,
        "depth_m": round(float(optical[2]), 5),
        "col_u": round(u, 2),
        "row_v": round(v, 2),
        "pixel_row_col": [int(round(v)), int(round(u))],
    }


def triangulate_uv(
    cameras_meta: dict[str, dict[str, Any]],
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Metric 2- or 3-view triangulation wrapping `uni_robot_agent.tools.scene.triangulation.triangulate`.

    Each item in `observations` accepts either:
      - `{"camera": "head", "col_u": 320, "row_v": 240}`
      - `{"camera": "head", "pixel": [row, col]}`
    """
    frames: list[CameraFrame] = []
    pixels_rc: list[list[int]] = []
    for obs in observations:
        cam_name = str(obs["camera"])
        if cam_name not in cameras_meta:
            raise ValueError(f"Unknown camera {cam_name!r}; available: {sorted(cameras_meta)}")
        cmeta = cameras_meta[cam_name]
        img_size = cmeta.get("image_size") or [480, 640]
        h, w = int(img_size[0]), int(img_size[1])
        if "pixel" in obs and obs["pixel"] is not None:
            row_i, col_i = int(round(obs["pixel"][0])), int(round(obs["pixel"][1]))
        else:
            col_i = int(round(float(obs["col_u"])))
            row_i = int(round(float(obs["row_v"])))
        row_i = max(0, min(h - 1, row_i))
        col_i = max(0, min(w - 1, col_i))
        dummy_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        frames.append(
            CameraFrame(
                rgb=dummy_rgb,
                intrinsic_K=np.asarray(cmeta["intrinsic_K"], dtype=np.float64),
                T_world_from_optical=np.asarray(cmeta["T_world_from_optical"], dtype=np.float64),
                calibration=cmeta.get("calibration") or {"status": "valid"},
            )
        )
        pixels_rc.append([row_i, col_i])
    return triangulate(frames, pixels_rc)


def pose_dict_to_pose6(control_pose: dict[str, Any]) -> list[float]:
    """Convert `{position: [x,y,z], quaternion: [w,x,y,z]}` to `[x,y,z,roll,pitch,yaw]`."""
    pos = [float(v) for v in control_pose["position"]]
    rpy = quaternion_to_rpy(control_pose["quaternion"]).tolist()
    return [round(float(v), 5) for v in (*pos, *rpy)]


@dataclass
class SnapshotStateCache:
    """Latest calibrated camera metadata, image paths, and measured arm poses."""

    snapshot_id: str | None = None
    cameras: dict[str, dict[str, Any]] | None = None
    arms: dict[str, dict[str, Any]] | None = None
    initial_poses: dict[str, list[float]] | None = None
    remaining_steps: int | None = None


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    allowed_roots = {
        "numpy", "math", "json", "cv2", "PIL", "scipy", "collections",
        "itertools", "functools", "operator", "inspect", "warnings",
        "typing", "numbers", "pathlib", "glob", "re", "statistics",
    }
    root = str(name).split(".")[0]
    if root not in allowed_roots:
        raise ImportError(f"Module {name!r} is not permitted in inspect_geometry sandbox")
    return __import__(name, globals, locals, fromlist, level)


class GeometrySandbox:
    """Stateful geometry helper and safe `inspect_geometry` Python execution tool."""

    SAFE_BUILTINS = {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": pow,
        "print": print,
        "range": range,
        " reversed": reversed,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }

    def __init__(self) -> None:
        self.cache = SnapshotStateCache(cameras={}, arms={}, initial_poses={})

    def update_from_tool_payload(self, payload: dict[str, Any], *, is_initial: bool = False) -> None:
        """Ingest latest `view_env_state`, `capture_scene`, or `move` output dictionary."""
        if not isinstance(payload, dict):
            return
        snap_id = payload.get("snapshot_id")
        if snap_id:
            self.cache.snapshot_id = str(snap_id)
        if payload.get("remaining_steps") is not None:
            self.cache.remaining_steps = int(payload["remaining_steps"])

        obs_block = payload.get("observation") or {}
        cam_block = obs_block.get("cameras") or payload.get("camera_calibration") or {}
        if isinstance(cam_block, dict) and cam_block:
            merged = dict(self.cache.cameras or {})
            for cname, cdata in cam_block.items():
                if isinstance(cdata, dict):
                    prev = dict(merged.get(cname) or {})
                    prev.update(cdata)
                    merged[cname] = prev
            self.cache.cameras = merged

        state = payload.get("state") or {}
        if state.get("metadata", {}).get("remaining_steps") is not None:
            self.cache.remaining_steps = int(state["metadata"]["remaining_steps"])
        arms = state.get("arms") or {}
        if isinstance(arms, dict) and arms:
            parsed_arms: dict[str, dict[str, Any]] = {}
            for aname, adata in arms.items():
                if not isinstance(adata, dict):
                    continue
                entry = dict(adata)
                if "pose" not in entry and "control_pose" in entry:
                    entry["pose"] = pose_dict_to_pose6(entry["control_pose"])
                parsed_arms[aname] = entry
                if (is_initial or aname not in (self.cache.initial_poses or {})) and "pose" in entry:
                    self.cache.initial_poses[aname] = list(entry["pose"])
            self.cache.arms = parsed_arms

    def load_camera_rgb(self, camera: str) -> np.ndarray:
        """Load the latest saved RGB frame for `camera` as `uint8` `[H, W, 3]`."""
        cmeta = (self.cache.cameras or {}).get(camera)
        if not cmeta:
            raise ValueError(f"Camera {camera!r} not in cache; call capture_scene first.")
        if isinstance(cmeta.get("_rgb_array"), np.ndarray):
            return cmeta["_rgb_array"]
        img_path = cmeta.get("image_path")
        if not img_path or not Path(img_path).is_file():
            raise ValueError(f"Camera {camera!r} has no readable image_path ({img_path!r}).")
        return np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)

    def ray_plane(self, camera: str, col_u: float, row_v: float, z_world: float) -> list[float]:
        cmeta = (self.cache.cameras or {}).get(camera)
        if not cmeta or "intrinsic_K" not in cmeta or "T_world_from_optical" not in cmeta:
            raise ValueError(f"Calibrated K / T_world_from_optical unavailable for camera {camera!r}; call capture_scene first.")
        return ray_plane_xyz(cmeta["intrinsic_K"], cmeta["T_world_from_optical"], col_u, row_v, z_world)

    def world_to_uv(self, camera: str, xyz_world: Any) -> dict[str, Any]:
        cmeta = (self.cache.cameras or {}).get(camera)
        if not cmeta or "intrinsic_K" not in cmeta or "T_world_from_optical" not in cmeta:
            raise ValueError(f"Calibrated K / T_world_from_optical unavailable for camera {camera!r}.")
        return project_world_to_uv(cmeta["intrinsic_K"], cmeta["T_world_from_optical"], xyz_world)

    def triangulate(self, observations: list[dict[str, Any]]) -> dict[str, Any]:
        return triangulate_uv(self.cache.cameras or {}, observations)

    def execute_python(self, code: str) -> dict[str, Any]:
        """Run bounded geometry/image analysis code over the current snapshot without mutating simulator state."""
        stdout_buf = io.StringIO()
        env_globals: dict[str, Any] = {
            "__builtins__": dict(self.SAFE_BUILTINS),
            "np": np,
            "math": math,
            "cv2": cv2,
            "Image": Image,
            "json": json,
            "snapshot_id": self.cache.snapshot_id,
            "cameras": self.cache.cameras or {},
            "arms": self.cache.arms or {},
            "initial_poses": self.cache.initial_poses or {},
            "remaining_steps": self.cache.remaining_steps,
            "load_rgb": self.load_camera_rgb,
            "ray_plane_xyz": self.ray_plane,
            "world_to_uv": self.world_to_uv,
            "triangulate_uv": self.triangulate,
            "fit_plane": fit_plane,
        }
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(compile(code, "<inspect_geometry>", "exec"), env_globals)
            result_val = env_globals.get("result")
            return {
                "call_ok": True,
                "snapshot_id": self.cache.snapshot_id,
                "stdout": stdout_buf.getvalue()[:4000],
                "result": json.loads(json.dumps(result_val, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
                if result_val is not None
                else None,
            }
        except Exception as exc:
            return {
                "call_ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "snapshot_id": self.cache.snapshot_id,
                "stdout": stdout_buf.getvalue()[:4000],
            }
