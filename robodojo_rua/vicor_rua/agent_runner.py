"""Deliberative Main VLM + Event-Triggered Reflex Runner on `uni-robot-agent` (`vicor_rua.agent_runner`).

Drives `uni_robot_agent.Session` directly over OpenAI ChatCompletions (compatible with
local Strata / vLLM / SGLang `Qwen3.8-Flash-Next` servers on ports 8188/8189) without
requiring external `codex` or `claude` CLI binaries.
"""

from __future__ import annotations

import base64
import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from uni_robot_agent.agents.registry import register_agent
def load_task_requirements(task: str) -> str:
    """Load reviewed RoboDojo instruction_supplements.json from cloned uni-robot-agent without pulling FastAPI."""
    supp_path = (
        Path(__file__).resolve().parents[1]
        / "uni-robot-agent/uni_robot_agent/resources/prompts/robodojo/instruction_supplements.json"
    )
    data = json.loads(supp_path.read_text())
    if task not in data["tasks"]:
        raise ValueError(f"No reviewed instruction supplements for RoboDojo task: {task}")
    rules = data["tasks"][task]
    if not rules:
        return ""
    body = "\n".join(f"- {rule}" for rule in rules)
    return (
        f"## Additional task requirements: {task}\n\n"
        "These clarify the task instruction, including the required sequence.\n\n"
        f"{body}"
    )
from uni_robot_agent.tools.clean import RESULT_NOTES, result_view

from .geometry_sandbox import GeometrySandbox
from .reflex_bridge import ReflexBridge3D


INSPECT_GEOMETRY_SCHEMA: dict[str, Any] = {
    "name": "inspect_geometry",
    "description": (
        "Run short, read-only Python geometry/pixel calculations on the latest snapshot without advancing physics. "
        "Preloaded globals: `np`, `math`, `cv2`, `Image`, `cameras` (with `intrinsic_K`, `T_world_from_optical`, `image_path`), "
        "`arms` (measured `[x,y,z,roll,pitch,yaw]` & `gripper_opening_m`), `initial_poses` (`step=0` poses for return-to-start), "
        "`load_rgb(camera)`, `ray_plane_xyz(camera, col_u, row_v, z_world)`, `world_to_uv(camera, xyz)`, `triangulate_uv(obs_list)`. "
        "Assign output data to `result` or `print(...)`."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Read-only Python snippet setting `result = ...`."},
        },
        "required": ["code"],
        "additionalProperties": False,
    },
}

REFLEX_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "set_reflex",
        "description": (
            "Register or refine an event-triggered ViCoR 3D visual reflex. A lightweight Python detector monitors `camera` "
            "(`mode='appearance'|'motion'|'color'|'template'`) inside `roi` and wakes a fast minimal-thinking VLM gate with "
            "`guidance_40w` (and optional `reference_crop_box=[x,y,w,h]` cropped from current snapshot) to trigger calibrated "
            "3D primitive `action_type` (`STRIKE_GRASP`, `CLOSE_LIFT`, or `ALERT_ESCALATE`)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "camera": {"type": "string", "enum": ["head", "left_wrist", "right_wrist"], "default": "head"},
                "mode": {"type": "string", "enum": ["appearance", "motion", "color", "template"], "default": "appearance"},
                "dynamics": {"type": "string", "enum": ["moving", "any"], "default": "moving"},
                "roi": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "guidance_40w": {"type": "string"},
                "action_type": {"type": "string", "enum": ["STRIKE_GRASP", "CLOSE_LIFT", "ALERT_ESCALATE"], "default": "STRIKE_GRASP"},
                "arm": {"type": "string", "enum": ["left", "right"], "default": "right"},
                "z_grasp": {"type": "number", "default": 0.76},
                "approach_dz": {"type": "number", "default": 0.08},
                "lift_dz": {"type": "number", "default": 0.12},
                "rpy": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "Grasp-site [roll,pitch,yaw] rad; top-down for ARX X5 is [0.0, 1.5708, yaw]."},
                "open_m": {"type": "number", "default": 0.075},
                "grasp_steps": {"type": "integer", "minimum": 1, "maximum": 12, "default": 6},
                "threshold": {"type": "number", "default": 0.35},
                "motion_thr": {"type": "number", "default": 4.0},
                "color_rgb": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
                "reference_crop_box": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                "reference_camera": {"type": "string", "enum": ["head", "left_wrist", "right_wrist"]},
            },
            "required": ["name", "guidance_40w"],
            "additionalProperties": False,
        },
    },
    {
        "name": "watch_reflex",
        "description": (
            "Arm and monitor a registered reflex across `max_ticks` live physics steps (`hold_steps_per_tick` native steps per tick). "
            "Fires immediately when the Python detector + fast VLM gate confirm a target, or returns cleanly if `max_ticks` elapses."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "max_ticks": {"type": "integer", "minimum": 1, "maximum": 60, "default": 20},
                "hold_steps_per_tick": {"type": "integer", "minimum": 1, "maximum": 10, "default": 1},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_reflexes",
        "description": "List active ViCoR 3D reflexes, their fire/reject counts, and last execution outcomes.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "drop_reflex",
        "description": "Remove a registered ViCoR 3D reflex by name.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    },
]


@dataclass
class ViCoRRuaConfig:
    task: str = "stack_bowls"
    mode: str = "full"  # "full" | "pure-vlm" | "pure-python"
    tool_profile: str = "direct"  # "direct" | "clean"
    main_model: str = "Qwen3.8-Flash-Next"
    main_base_url: str = "http://127.0.0.1:8188/v1"
    main_api_key: str = "EMPTY"
    reflex_model: str = "Qwen3.8-Flash-Next"
    reflex_base_url: str = "http://127.0.0.1:8189/v1"
    reflex_api_key: str = "EMPTY"
    pause_during_inference: bool = True
    lead_s_unpaused: float = 0.24
    persistent_reflex: bool = True
    max_turns: int = 40
    keep_recent_image_turns: int = 3
    include_extra_task_requirements: bool = True
    output_dir: Path = field(default_factory=lambda: Path("runs/vicor_rua"))


def _to_openai_tools(raw_schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for item in raw_schemas:
        params = copy.deepcopy(item.get("input_schema") or item.get("parameters") or {"type": "object", "properties": {}})
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": item["name"],
                    "description": item.get("description", ""),
                    "parameters": params,
                },
            }
        )
    return converted


def _compact_image_window(messages: list[dict[str, Any]], keep_recent: int = 3) -> list[dict[str, Any]]:
    """Strip historical reasoning_content and retain images only in initial + latest `keep_recent` turns."""
    last_idx = len(messages) - 1
    messages = [
        ({k: v for k, v in m.items() if k != "reasoning_content"} if m.get("role") == "assistant" and i < last_idx - 1 else m)
        for i, m in enumerate(messages)
    ]
    img_indices = [
        idx
        for idx, msg in enumerate(messages)
        if isinstance(msg.get("content"), list)
        and any(isinstance(part, dict) and part.get("type") == "image_url" for part in msg["content"])
    ]
    if len(img_indices) <= keep_recent + 1:
        return messages
    protected = {img_indices[0], *img_indices[-keep_recent:]}
    compacted: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if idx in protected or not isinstance(msg.get("content"), list):
            compacted.append(msg)
            continue
        new_parts = [
            part
            for part in msg["content"]
            if not (isinstance(part, dict) and part.get("type") == "image_url")
        ]
        new_parts.append({"type": "text", "text": "[Earlier inline image omitted by sliding window; image_path remains in JSON.]"})
        compacted.append({**msg, "content": new_parts})
    return compacted


class ViCoRRuaRunner:
    """Executes one RoboDojo episode coupling Clean-RUA 3D tools with ViCoR visual reflexes."""

    def __init__(
        self,
        config: ViCoRRuaConfig,
        *,
        main_vlm_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]] | None = None,
        fast_vlm_fn: Callable[..., str] | None = None,
    ) -> None:
        self.config = config
        self.main_vlm_fn = main_vlm_fn
        self.geometry = GeometrySandbox()
        mem_path = (
            (Path(config.output_dir) / "reflex_memory" / f"{config.task}.json")
            if config.persistent_reflex and config.mode != "pure-vlm"
            else None
        )
        self.reflex = ReflexBridge3D(
            self.geometry,
            mode=config.mode,
            pause_during_inference=config.pause_during_inference,
            lead_s_unpaused=config.lead_s_unpaused,
            reflex_model=config.reflex_model,
            reflex_base_url=config.reflex_base_url,
            reflex_api_key=config.reflex_api_key,
            memory_path=mem_path,
            fast_vlm_fn=fast_vlm_fn,
        )

    def build_system_prompt(self, task: str, instruction: str) -> str:
        clean_notes = "\n".join(c.system for c in RESULT_NOTES if c.system)
        supplement = ""
        if self.config.include_extra_task_requirements:
            try:
                supplement = load_task_requirements(task)
            except ValueError:
                supplement = ""
        reflex_section = ""
        if self.config.mode in {"full", "pure-python"}:
            mem_summary = ""
            if self.reflex.reflexes:
                mem_summary = "\nWarm-start reflexes from prior episodes: " + json.dumps(
                    self.reflex.list_reflexes()["reflexes"], ensure_ascii=False
                )
            reflex_section = (
                "\n## ViCoR Event-Triggered 3D Visual Reflexes\n"
                "- For dynamic or timing-sensitive phases (moving conveyor objects, opponent/demonstrator turns, "
                "or guarded wrist alignment), use `set_reflex` + `watch_reflex` instead of blind open-loop loops.\n"
                "- Crop `reference_crop_box=[x,y,w,h]` on the target reference when matching visual appearance (`mode='appearance'`), "
                "set a concise `<40`-word `guidance_40w`, and calibrate `z_grasp` via `capture_scene` + `inspect_geometry` first.\n"
                + mem_summary
            )
        return (
            "You control a dual-arm ARX X5 robot in RoboDojo using calibrated 3D tools.\n"
            f"Task: {task}\nInstruction: {instruction}\n\n"
            f"{clean_notes}\n\n"
            "## Core Operating Discipline\n"
            "1. Record `initial_poses` at `step=0` (`inspect_geometry` stores `initial_poses['left']` and `initial_poses['right']`).\n"
            "2. Call `capture_scene` before computing 3D coordinates; use `locate` (`pixels` / `triangulate`) or `inspect_geometry` "
            "(`ray_plane_xyz`, `triangulate_uv`) — never guess 3D world metres from uncalibrated intuition.\n"
            "3. `move` targets `x5_grasp_site` `[x,y,z,roll,pitch,yaw]` in world metres and XYZ radians; omit `gripper_opening_m` "
            "during loaded transport so closing preload is preserved.\n"
            "4. Verify grasp/placement in wrist + head RGB observations; before calling `finish`, satisfy all task supplements "
            "(including returning used empty arms to `initial_poses` when required).\n"
            + (f"\n{supplement}\n" if supplement else "")
            + reflex_section
        )

    def _query_main_vlm(self, messages: list[dict[str, Any]], openai_tools: list[dict[str, Any]]) -> dict[str, Any]:
        compacted = _compact_image_window(messages, keep_recent=self.config.keep_recent_image_turns)
        if self.main_vlm_fn is not None:
            return self.main_vlm_fn(compacted, openai_tools)

        headers = {"Authorization": f"Bearer {self.config.main_api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.config.main_model,
            "messages": compacted,
            "tools": openai_tools,
            "tool_choice": "auto",
            "temperature": 0.2,
            "max_tokens": 4096,
        }
        with httpx.Client(trust_env=False, timeout=120.0) as client:
            resp = client.post(f"{self.config.main_base_url.rstrip('/')}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]

    def run_on_tool_surface(
        self,
        *,
        list_schemas_fn: Callable[[], list[dict[str, Any]]],
        call_env_tool_fn: Callable[[str, dict[str, Any]], tuple[dict[str, Any], list[tuple[str, bytes]]]],
        finish_session_fn: Callable[[], dict[str, Any]],
        instruction: str,
    ) -> dict[str, Any]:
        """Run one full episode against any `uni_robot_agent.Session` or compatible mock surface."""
        base_schemas = copy.deepcopy(list(list_schemas_fn()))
        extra_schemas = [INSPECT_GEOMETRY_SCHEMA]
        if self.config.mode in {"full", "pure-python"}:
            for s in base_schemas:
                if s.get("name") == "hold":
                    s["description"] = (
                        "Short settling pause ONLY (1..6 control steps). Do NOT use `hold` to wait for moving conveyor "
                        "objects, demonstrators, or opponent turns — register a detector with `set_reflex` and monitor "
                        "live frames with `watch_reflex` instead."
                    )
                    props = (s.get("input_schema") or {}).get("properties") or {}
                    if "steps" in props:
                        props["steps"]["maximum"] = 6
            extra_schemas.extend(REFLEX_TOOL_SCHEMAS)
        openai_tools = _to_openai_tools(base_schemas + extra_schemas)
        env_tool_names = {s["name"] for s in base_schemas}

        def dispatch_env_dict(name: str, args: dict[str, Any], *, is_initial: bool = False) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
            raw_dict, img_list = call_env_tool_fn(name, args)
            compact = result_view(raw_dict, initial=is_initial)
            self.geometry.update_from_tool_payload(compact, is_initial=is_initial)
            # Also keep raw image_path or decoded arrays cached if returned
            return compact, img_list

        # Seed step=0 state & initial poses
        init_payload, init_imgs = dispatch_env_dict("view_env_state", {"step": 0}, is_initial=True)
        sys_prompt = self.build_system_prompt(self.config.task, instruction)

        init_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": "Initial episode observation (`step=0`):\n" + json.dumps(init_payload, ensure_ascii=False),
            }
        ]
        for cam_name, png_bytes in init_imgs:
            b64 = base64.b64encode(png_bytes).decode("ascii")
            init_content.append({"type": "text", "text": f"[Camera: {cam_name}]"})
            init_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": init_content},
        ]

        finished_called = False
        turns_used = 0
        tool_calls_count = 0

        for turn in range(1, self.config.max_turns + 1):
            turns_used = turn
            assistant_msg = self._query_main_vlm(messages, openai_tools)
            messages.append(assistant_msg)

            tcalls = assistant_msg.get("tool_calls") or []
            if not tcalls:
                break

            pending_images: list[tuple[str, bytes]] = []
            for tc in tcalls:
                tool_calls_count += 1
                tc_id = tc.get("id") or f"call_{turn}_{tool_calls_count}"
                fn_info = tc.get("function") or {}
                tname = str(fn_info.get("name") or "")
                raw_args = fn_info.get("arguments") or "{}"
                try:
                    targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception as exc:
                    tool_res = {"call_ok": False, "error": f"Invalid JSON arguments: {exc}"}
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(tool_res)})
                    continue

                if tname == "inspect_geometry":
                    tool_res = self.geometry.execute_python(str(targs.get("code", "")))
                elif tname == "set_reflex" and self.config.mode in {"full", "pure-python"}:
                    try:
                        tool_res = self.reflex.set_reflex(**targs)
                    except Exception as exc:
                        tool_res = {"call_ok": False, "error": f"{type(exc).__name__}: {exc}"}
                elif tname == "list_reflexes" and self.config.mode in {"full", "pure-python"}:
                    tool_res = self.reflex.list_reflexes()
                elif tname == "drop_reflex" and self.config.mode in {"full", "pure-python"}:
                    tool_res = self.reflex.drop_reflex(str(targs.get("name", "")))
                elif tname == "watch_reflex" and self.config.mode in {"full", "pure-python"}:
                    latest_watch_imgs: list[tuple[str, bytes]] = []

                    def _env_call_only(ename: str, eargs: dict[str, Any]) -> dict[str, Any]:
                        nonlocal latest_watch_imgs
                        cdict, imgs = dispatch_env_dict(ename, eargs, is_initial=False)
                        if imgs:
                            latest_watch_imgs = imgs
                        return cdict

                    tool_res = self.reflex.watch_reflex(
                        str(targs["name"]),
                        call_tool_fn=_env_call_only,
                        max_ticks=int(targs.get("max_ticks", 20)),
                        hold_steps_per_tick=int(targs.get("hold_steps_per_tick", 1)),
                    )
                    panel_png = tool_res.pop("_panel_png", None)
                    if panel_png:
                        pending_images.append((f"reflex_panel:{targs['name']}", panel_png))
                    pending_images.extend(latest_watch_imgs)
                elif tname == "hold" and self.config.mode in {"full", "pure-python"} and int(targs.get("steps", 1)) > 6:
                    tool_res = {
                        "call_ok": False,
                        "error": (
                            "hold(steps>6) is disabled in ViCoR reflex mode because blind multi-step holds miss moving targets. "
                            "Call `set_reflex(...)` and `watch_reflex(name=..., max_ticks=40, hold_steps_per_tick=2)` to monitor live frames."
                        ),
                    }
                elif tname in env_tool_names:
                    tool_res, imgs = dispatch_env_dict(tname, targs, is_initial=False)
                    if (
                        tname == "read_skill"
                        and self.config.mode in {"full", "pure-python"}
                        and "moving-target" in str(targs.get("path", ""))
                        and isinstance(tool_res.get("content"), str)
                    ):
                        tool_res["content"] += (
                            "\n\n## ViCoR Event-Triggered Reflex Override\n"
                            "Instead of manual `hold` polling across VLM turns, register a visual reflex with "
                            "`set_reflex(name=..., camera='head', mode='appearance'|'motion', roi=[x,y,w,h], "
                            "reference_crop_box=[rx,ry,rw,rh], guidance_40w=..., action_type='STRIKE_GRASP', "
                            "arm=..., z_grasp=..., rpy=[0.0, 1.5708, 0.0])` and call "
                            "`watch_reflex(name=..., max_ticks=45, hold_steps_per_tick=3)`."
                        )
                    pending_images.extend(imgs)
                    if tname in {"finish", "complete_task"} and tool_res.get("call_ok", True):
                        finished_called = True
                else:
                    tool_res = {"call_ok": False, "error": f"Unknown or disabled tool: {tname!r}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps(tool_res, ensure_ascii=False),
                    }
                )

            if pending_images and not finished_called:
                img_msg_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": "Attached camera / reflex visual observations from the completed tool call(s):"}
                ]
                for label, png_bytes in pending_images[-4:]:
                    b64 = base64.b64encode(png_bytes).decode("ascii")
                    img_msg_parts.append({"type": "text", "text": f"[{label}]"})
                    img_msg_parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                messages.append({"role": "user", "content": img_msg_parts})

            if finished_called:
                break

        outcome = finish_session_fn()
        return {
            "task": self.config.task,
            "mode": self.config.mode,
            "turns_used": turns_used,
            "tool_calls": tool_calls_count,
            "agent_called_finish": finished_called,
            "reflex_events": list(self.reflex.event_log),
            **outcome,
        }

    def run_session(self, env_url: str) -> dict[str, Any]:
        """Connect to a live `uni-robot-agent` RoboDojo HTTP server and execute the episode."""
        from uni_robot_agent import Session, SessionConfig

        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sess_cfg = SessionConfig(
            integration="robodojo",
            env_url=env_url,
            no_sam3=True,
            tool_profile=self.config.tool_profile,
            output_dir=str(out_dir),
            integration_options={
                "task": self.config.task,
                "include_extra_task_requirements": self.config.include_extra_task_requirements,
            },
        )
        with Session(sess_cfg) as session:
            instruction = getattr(session._assembly.integration_session.episode, "instruction", self.config.task)

            def _list_schemas() -> list[dict[str, Any]]:
                return session.tools.list()

            def _call_env(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
                out = session.tools.call(name, args)
                d = out.to_dict(for_model=True)
                imgs = [(img.name or f"cam_{i}", img.data) for i, img in enumerate(out.images or ())]
                return d, imgs

            def _finish() -> dict[str, Any]:
                res = session.finish()
                return {
                    "task_success": res.task_success,
                    "session_dir": str(res.session_dir) if res.session_dir else None,
                    "failure_category": res.failure_category,
                }

            return self.run_on_tool_surface(
                list_schemas_fn=_list_schemas,
                call_env_tool_fn=_call_env,
                finish_session_fn=_finish,
                instruction=instruction,
            )


@register_agent("vicor_rua")
class RegisteredViCoRRuaAgent:
    """Optional `uni_robot_agent.agents.registry` adapter."""

    def __init__(self, *, model: str = "Qwen3.8-Flash-Next", **kwargs: Any) -> None:
        self.model = model
        self.kwargs = kwargs
