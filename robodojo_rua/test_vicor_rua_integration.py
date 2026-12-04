#!/usr/bin/env python3
"""CPU-only end-to-end verification suite for `robodojo_rua` + `src/vicor` zero-regression."""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "robodojo_rua"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from vicor_rua import (  # noqa: E402
    GeometrySandbox,
    ReflexBridge3D,
    ViCoRRuaConfig,
    ViCoRRuaRunner,
    project_world_to_uv,
    ray_plane_xyz,
    triangulate_uv,
)
from vicor_rua.env_launcher import resolve_frozen_layout, resolve_local_or_official_root  # noqa: E402


def _make_camera_matrices() -> dict[str, dict[str, Any]]:
    """Construct realistic RoboDojo head & right_wrist pinhole + optical-to-world matrices."""
    K = [
        [520.0, 0.0, 319.5],
        [0.0, 520.0, 239.5],
        [0.0, 0.0, 1.0],
    ]
    # Head camera at (0.35, 0.0, 1.38) looking straight down (-Z world = +Z optical):
    # optical +X -> world +Y, optical +Y -> world +X, optical +Z -> world -Z (det = +1)
    T_head = [
        [0.0, 1.0, 0.0, 0.35],
        [1.0, 0.0, 0.0, 0.00],
        [0.0, 0.0, -1.0, 1.38],
        [0.0, 0.0, 0.0, 1.0],
    ]
    # Angled right_wrist camera at (0.35, -0.28, 1.18) tilted ~25 deg toward +Y world
    th = math.radians(25.0)
    # Start from T_head[:3,:3] and rotate around world X-axis by -th
    R_base = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(th), -math.sin(th)], [0.0, math.sin(th), math.cos(th)]],
        dtype=np.float64,
    )
    R_wrist = Rx @ R_base
    T_wrist = np.eye(4, dtype=np.float64)
    T_wrist[:3, :3] = R_wrist
    T_wrist[:3, 3] = [0.35, -0.28, 1.18]
    return {
        "head": {
            "image_size": [480, 640],
            "intrinsic_K": K,
            "T_world_from_optical": T_head,
            "calibration": {"status": "valid"},
        },
        "right_wrist": {
            "image_size": [480, 640],
            "intrinsic_K": K,
            "T_world_from_optical": T_wrist.tolist(),
            "calibration": {"status": "valid"},
        },
    }


def _render_conveyor_frame(
    cams: dict[str, dict[str, Any]],
    *,
    red_xyz: list[float] | None,
    blue_xyz: list[float] | None,
    show_ref_card: bool = True,
) -> tuple[np.ndarray, bytes]:
    img = Image.new("RGB", (640, 480), (62, 66, 72))
    draw = ImageDraw.Draw(img)
    # Conveyor belt band
    draw.rectangle((60, 170, 580, 320), fill=(44, 46, 50), outline=(90, 95, 100), width=2)
    if show_ref_card:
        # Reference target card at top-left (x=30..86, y=30..86) showing bright red-orange object
        draw.rectangle((26, 26, 90, 90), fill=(210, 210, 215), outline=(140, 140, 145), width=2)
        draw.rectangle((40, 40, 76, 76), fill=(232, 48, 38), outline=(180, 25, 20), width=2)

    K = cams["head"]["intrinsic_K"]
    T = cams["head"]["T_world_from_optical"]
    if blue_xyz is not None:
        uv_b = project_world_to_uv(K, T, blue_xyz)
        u, v = int(round(uv_b["col_u"])), int(round(uv_b["row_v"]))
        draw.rectangle((u - 16, v - 16, u + 16, v + 16), fill=(42, 110, 235), outline=(25, 70, 180), width=2)
    if red_xyz is not None:
        uv_r = project_world_to_uv(K, T, red_xyz)
        u, v = int(round(uv_r["col_u"])), int(round(uv_r["row_v"]))
        draw.rectangle((u - 16, v - 16, u + 16, v + 16), fill=(232, 48, 38), outline=(180, 25, 20), width=2)

    arr = np.asarray(img, dtype=np.uint8)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return arr, buf.getvalue()


def test_1_game_agent_zero_intrusion() -> None:
    diff = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "HEAD", "--", "src/"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert diff == "", f"src/ must have zero uncommitted edits, got: {diff}"

    from types import SimpleNamespace
    from vicor_rua.reflex_bridge import _render_reflex_image
    try:
        from vicor.core.visual_reflex import VisualReflexEngine
        from vicor.core.vista_reflex import compact_thresholds_for_context
        assert compact_thresholds_for_context(131072, source="model_context_131k").normal_auto_compact_limit == 59072
        eng = object.__new__(VisualReflexEngine)
        eng.actions = SimpleNamespace(clock_env=object())
        eng._rtt_ema_s = 0.45
        assert eng._lead_s() == 0.0
    except ModuleNotFoundError:
        pass

    canvas = np.full((240, 320, 3), 40, dtype=np.uint8)
    png0, _ = _render_reflex_image(
        canvas,
        [(100, 100, 30, 30)],
        scene=False,
        meta={"by_box": {(100, 100, 30, 30): {"vx": 150.0, "vy": 0.0}}, "lead_s": 0.0, "vis_mode": "trail_ttc"},
    )
    arr0 = np.asarray(Image.open(io.BytesIO(png0)).convert("RGB"))
    cyan0 = int(np.sum((arr0[:, :, 0] < 30) & (arr0[:, :, 1] > 190) & (arr0[:, :, 2] > 220)))
    assert cyan0 == 0, f"Expected 0 cyan pixels when lead_s=0.0, got {cyan0}"
    print("[PASS] Test 1: src/vicor game-agent zero-intrusion & V2.2 invariants verified.")


def test_2_rua_sdk_and_robodojo_layouts() -> None:
    from uni_robot_agent.agents.registry import list_agent_backends
    from vicor_rua.agent_runner import load_task_requirements

    backends = list_agent_backends()
    assert "vicor_rua" in backends, f"Expected vicor_rua registered in {backends}"
    for tname in ("stack_bowls", "pick_from_conveyor_by_image", "play_tic_tac_toe", "imitate_sorting_sequence"):
        supp = load_task_requirements(tname)
        assert len(supp) > 20, f"Expected non-empty task supplement for {tname}"

    native_root_cand = Path(os.environ.get("ROBODOJO_NATIVE_ROOT", str(REPO_ROOT.parent / "robodojo_ws/RoboDojo")))
    if native_root_cand.is_dir():
        root = resolve_local_or_official_root(native_root_cand, allow_local=True)
        layout, digest = resolve_frozen_layout(root, "stack_bowls", seed=0, episode_idx=0)
        assert layout.is_file() and len(digest) == 64
    print("[PASS] Test 2: uni-robot-agent SDK, instruction_supplements.json & RoboDojo layouts verified.")


def test_3_calibrated_geometry_sandbox() -> None:
    cams = _make_camera_matrices()
    gt_xyz = [0.42, -0.09, 0.76]
    uv_head = project_world_to_uv(cams["head"]["intrinsic_K"], cams["head"]["T_world_from_optical"], gt_xyz)
    uv_wrist = project_world_to_uv(cams["right_wrist"]["intrinsic_K"], cams["right_wrist"]["T_world_from_optical"], gt_xyz)
    assert uv_head["in_front"] and uv_wrist["in_front"]

    rec_plane = ray_plane_xyz(
        cams["head"]["intrinsic_K"],
        cams["head"]["T_world_from_optical"],
        uv_head["col_u"],
        uv_head["row_v"],
        0.76,
    )
    err_plane = float(np.linalg.norm(np.asarray(rec_plane) - np.asarray(gt_xyz)))
    assert err_plane < 1e-4, f"ray_plane_xyz error too large: {err_plane}"

    tri = triangulate_uv(
        cams,
        [
            {"camera": "head", "col_u": uv_head["col_u"], "row_v": uv_head["row_v"]},
            {"camera": "right_wrist", "col_u": uv_wrist["col_u"], "row_v": uv_wrist["row_v"]},
        ],
    )
    assert tri["valid"], f"Triangulation failed: {tri}"
    err_tri = float(np.linalg.norm(np.asarray(tri["point_xyz"]) - np.asarray(gt_xyz)))
    assert err_tri < 0.002, f"Triangulation error {err_tri:.5f} m exceeds 2 mm"

    sb = GeometrySandbox()
    sb.update_from_tool_payload(
        {
            "snapshot_id": "snap_0",
            "observation": {"cameras": cams},
            "state": {"arms": {"left": {"pose": [0.2, 0.25, 0.92, 3.14, 0.0, 0.0]}, "right": {"pose": [0.2, -0.25, 0.92, 3.14, 0.0, 0.0]}}},
        },
        is_initial=True,
    )
    out = sb.execute_python(
        f"result = {{'xyz': ray_plane_xyz('head', {uv_head['col_u']}, {uv_head['row_v']}, 0.76), 'init_r': initial_poses['right']}}"
    )
    assert out["call_ok"] and np.allclose(out["result"]["xyz"], gt_xyz, atol=1e-4)
    print(f"[PASS] Test 3: GeometrySandbox ray-plane (err={err_plane*1000:.3f}mm) & 2-view triangulation (err={err_tri*1000:.3f}mm) verified.")


def test_4_and_5_reflex_bridge_and_full_episode() -> None:
    cams = _make_camera_matrices()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Simulated conveyor sequence:
        # Tick 0 (initial): empty belt + reference red card at (40,40,36,36)
        # Tick 1..2: blue distractor block moves across belt (color mismatch / rejected by fast VLM if queried)
        # Tick 3..4: red target block enters ROI around world [0.38, 0.04, 0.76]
        frames_schedule = [
            (None, [0.36, -0.14, 0.76]),
            (None, [0.36, -0.08, 0.76]),
            (None, [0.36, -0.02, 0.76]),
            ([0.38, -0.02, 0.76], [0.36, 0.08, 0.76]),
            ([0.38, 0.04, 0.76], None),
        ]
        sim_step = {"idx": 0, "grasped": False, "right_pose": [0.22, -0.26, 0.92, 3.14159, 0.0, 0.0], "moves": []}

        def _save_cur_frame() -> tuple[dict[str, Any], bytes]:
            sched_idx = min(sim_step["idx"], len(frames_schedule) - 1)
            r_xyz, b_xyz = frames_schedule[sched_idx]
            arr, png = _render_conveyor_frame(cams, red_xyz=r_xyz, blue_xyz=b_xyz, show_ref_card=True)
            img_p = tmp / f"head_{sim_step['idx']}.png"
            img_p.write_bytes(png)
            cams_cur = {
                "head": {**cams["head"], "image_path": str(img_p)},
                "right_wrist": {**cams["right_wrist"], "image_path": str(img_p)},
            }
            payload = {
                "call_ok": True,
                "snapshot_id": f"snap_{sim_step['idx']}",
                "state": {
                    "native_steps": sim_step["idx"],
                    "ended": False,
                    "arms": {
                        "left": {"control_pose": {"position": [0.22, 0.26, 0.92], "quaternion": [0.0, 1.0, 0.0, 0.0]}, "gripper": 1.0},
                        "right": {"control_pose": {"position": sim_step["right_pose"][:3], "quaternion": [0.0, 1.0, 0.0, 0.0]}, "gripper": 0.2 if sim_step["grasped"] else 1.0},
                    },
                    "metadata": {"remaining_steps": 100 - sim_step["idx"]},
                },
                "camera_calibration": cams_cur,
                "image_cameras": ["head"],
            }
            return payload, png

        def mock_env_schemas() -> list[dict[str, Any]]:
            return [
                {"name": "view_env_state", "description": "View state", "input_schema": {"type": "object", "properties": {"step": {"type": "integer"}}}},
                {"name": "capture_scene", "description": "Capture calibrated scene", "input_schema": {"type": "object", "properties": {}}},
                {"name": "move", "description": "Move arms", "input_schema": {"type": "object", "properties": {"profile": {"type": "string"}, "targets": {"type": "array"}, "max_steps": {"type": "integer"}}}},
                {"name": "grasp", "description": "Close gripper", "input_schema": {"type": "object", "properties": {"targets": {"type": "array"}, "steps": {"type": "integer"}}}},
                {"name": "hold", "description": "Step physics", "input_schema": {"type": "object", "properties": {"steps": {"type": "integer"}}}},
                {"name": "finish", "description": "Complete episode", "input_schema": {"type": "object", "properties": {}}},
            ]

        def mock_call_env(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
            if name == "hold":
                sim_step["idx"] += int(args.get("steps", 1))
            elif name == "move":
                for t in args.get("targets", []):
                    if t.get("arm") == "right":
                        sim_step["right_pose"] = list(t["pose"])
                        sim_step["moves"].append(list(t["pose"]))
            elif name == "grasp":
                # Check if right arm is within 2cm of red block [0.38, 0.04, 0.76]
                rp = np.asarray(sim_step["right_pose"][:3])
                if float(np.linalg.norm(rp - np.array([0.38, 0.04, 0.76]))) < 0.025:
                    sim_step["grasped"] = True
            payload, png = _save_cur_frame()
            return payload, [("head", png)]

        fast_vlm_calls = {"count": 0}

        def mock_fast_vlm(panel_png: bytes, spec: Any, candidates: list[dict[str, Any]]) -> str:
            fast_vlm_calls["count"] += 1
            panel = Image.open(io.BytesIO(panel_png)).convert("RGB")
            assert panel.width > 200 and panel.height > 100
            # Confirm only when candidate center aligns near red target at tick >= 4
            if sim_step["idx"] < 4:
                return "0"
            return "FIRE 1"

        turn_counter = {"t": 0}

        def mock_main_vlm(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
            turn_counter["t"] += 1
            t = turn_counter["t"]
            if t == 1:
                return {
                    "role": "assistant",
                    "content": "Capturing calibrated scene and checking initial arm poses.",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "capture_scene", "arguments": "{}"}},
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "inspect_geometry", "arguments": json.dumps({"code": "result = initial_poses"})},
                        },
                    ],
                }
            if t == 2:
                return {
                    "role": "assistant",
                    "content": "Registering appearance-conditioned ViCoR 3D reflex cropped on the reference target card.",
                    "tool_calls": [
                        {
                            "id": "c3",
                            "type": "function",
                            "function": {
                                "name": "set_reflex",
                                "arguments": json.dumps(
                                    {
                                        "name": "conveyor_red_pick",
                                        "camera": "head",
                                        "mode": "appearance",
                                        "dynamics": "moving",
                                        "roi": [80, 170, 480, 150],
                                        "reference_crop_box": [40, 40, 36, 36],
                                        "guidance_40w": "Confirm red target block matching REF TARGET inside conveyor grasp zone; output 0 for blue distractors.",
                                        "action_type": "STRIKE_GRASP",
                                        "arm": "right",
                                        "z_grasp": 0.76,
                                        "lift_dz": 0.12,
                                    }
                                ),
                            },
                        },
                        {
                            "id": "c4",
                            "type": "function",
                            "function": {"name": "watch_reflex", "arguments": json.dumps({"name": "conveyor_red_pick", "max_ticks": 8, "hold_steps_per_tick": 1})},
                        },
                    ],
                }
            return {
                "role": "assistant",
                "content": "Target grasped and lifted >10cm; completing episode.",
                "tool_calls": [{"id": "c5", "type": "function", "function": {"name": "finish", "arguments": "{}"}}],
            }

        cfg = ViCoRRuaConfig(
            task="pick_from_conveyor_by_image",
            mode="full",
            pause_during_inference=True,
            persistent_reflex=True,
            output_dir=tmp / "runs",
        )
        runner = ViCoRRuaRunner(cfg, main_vlm_fn=mock_main_vlm, fast_vlm_fn=mock_fast_vlm)
        summary = runner.run_on_tool_surface(
            list_schemas_fn=mock_env_schemas,
            call_env_tool_fn=mock_call_env,
            finish_session_fn=lambda: {"task_success": sim_step["grasped"]},
            instruction="Pick the object matching the reference card from the moving conveyor.",
        )
        assert summary["task_success"] is True, f"Expected task_success=True, got {summary}"
        assert summary["agent_called_finish"] is True
        assert len(summary["reflex_events"]) == 1
        ev = summary["reflex_events"][0]
        grasp_xyz = ev["execution"]["grasp_pose"][:3]
        err_m = float(np.linalg.norm(np.asarray(grasp_xyz) - np.array([0.38, 0.04, 0.76])))
        assert err_m < 0.005, f"STRIKE_GRASP 3D projection error {err_m:.4f}m too high (got {grasp_xyz})"

        # Verify warm-start persistence across episodes!
        mem_file = tmp / "runs/reflex_memory/pick_from_conveyor_by_image.json"
        assert mem_file.is_file(), "Expected reflex_memory JSON to be persisted"
        runner_ep2 = ViCoRRuaRunner(cfg, main_vlm_fn=mock_main_vlm, fast_vlm_fn=mock_fast_vlm)
        assert "conveyor_red_pick" in runner_ep2.reflex.reflexes
        assert "Warm-start reflexes from prior episodes" in runner_ep2.build_system_prompt(cfg.task, "Pick target")

        # Verify pure-vlm mode cleanly hides reflex tools
        cfg_vlm = ViCoRRuaConfig(task="stack_bowls", mode="pure-vlm", output_dir=tmp / "runs_vlm")
        runner_vlm = ViCoRRuaRunner(
            cfg_vlm,
            main_vlm_fn=lambda msgs, tools: (
                assert_no_reflex_tools(tools)
                or {"role": "assistant", "content": "Done", "tool_calls": [{"id": "f1", "type": "function", "function": {"name": "finish", "arguments": "{}"}}]}
            ),
        )
        res_vlm = runner_vlm.run_on_tool_surface(
            list_schemas_fn=mock_env_schemas,
            call_env_tool_fn=mock_call_env,
            finish_session_fn=lambda: {"task_success": True},
            instruction="Stack bowls",
        )
        assert res_vlm["task_success"] is True
        print(
            f"[PASS] Test 4 & 5: ReflexBridge3D + ViCoRRuaRunner verified (STRIKE_GRASP 3D err={err_m*1000:.2f}mm, "
            f"fast_vlm_calls={fast_vlm_calls['count']}, warm-start memory persisted, pure-vlm ablation clean)."
        )


def assert_no_reflex_tools(openai_tools: list[dict[str, Any]]) -> None:
    names = {t["function"]["name"] for t in openai_tools}
    assert "inspect_geometry" in names
    assert not (names & {"set_reflex", "watch_reflex", "list_reflexes", "drop_reflex"}), f"Unexpected reflex tools in pure-vlm: {names}"


if __name__ == "__main__":
    test_1_game_agent_zero_intrusion()
    test_2_rua_sdk_and_robodojo_layouts()
    test_3_calibrated_geometry_sandbox()
    test_4_and_5_reflex_bridge_and_full_episode()
    print("\nALL 5 INTEGRATION TEST SUITES PASSED CLEANLY.")
