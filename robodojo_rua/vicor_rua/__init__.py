"""ViCoR x uni-robot-agent (Clean-RUA) isolated RoboDojo bridge.

Strictly isolated under `robodojo_rua/` so `src/vicor/` (GameWorld 2D/3D game
agent) remains 100% untouched while reusing `vicor.core.trigger_template`,
`vicor.core.visual_reflex`, and `uni_robot_agent`'s calibrated RoboDojo harness.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROBODOJO_RUA_ROOT = Path(__file__).resolve().parents[1]
VICOR_SRC_ROOT = ROBODOJO_RUA_ROOT.parent / "src"
RUA_REPO_ROOT = ROBODOJO_RUA_ROOT / "uni-robot-agent"


def ensure_import_paths() -> None:
    """Ensure local `src/` (vicor) and cloned `uni-robot-agent/` are importable."""
    for candidate in (ROBODOJO_RUA_ROOT, VICOR_SRC_ROOT, RUA_REPO_ROOT):
        path_str = str(candidate)
        if candidate.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)


ensure_import_paths()

from .geometry_sandbox import (  # noqa: E402
    GeometrySandbox,
    project_world_to_uv,
    ray_plane_xyz,
    triangulate_uv,
)
from .reflex_bridge import (  # noqa: E402
    FrameStreamTracker,
    ReflexBridge3D,
    ReflexSpec3D,
)
from .agent_runner import (  # noqa: E402
    ViCoRRuaConfig,
    ViCoRRuaRunner,
)

__all__ = [
    "ROBODOJO_RUA_ROOT",
    "VICOR_SRC_ROOT",
    "RUA_REPO_ROOT",
    "ensure_import_paths",
    "GeometrySandbox",
    "ray_plane_xyz",
    "project_world_to_uv",
    "triangulate_uv",
    "FrameStreamTracker",
    "ReflexSpec3D",
    "ReflexBridge3D",
    "ViCoRRuaConfig",
    "ViCoRRuaRunner",
]
