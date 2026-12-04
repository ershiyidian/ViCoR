"""ViCoR Event-Triggered 3D Visual Reflex Layer for RoboDojo (`vicor_rua.reflex_bridge`).

Directly reuses ViCoR's core detector (`vicor.core.trigger_template._detect`) and
motion-annotated local crop renderer (`vicor.core.visual_reflex._render_reflex_image`)
while projecting verified 2D reflex triggers into calibrated 3D ARX-X5 actions
through `uni-robot-agent`'s `Session` tools.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw

from vicor.core.trigger_template import _detect
try:
    from vicor.core.visual_reflex import _render_reflex_image
except ModuleNotFoundError:
    # Fallback when running inside standalone RoboDojo/Isaac Python where GameWorld `catalog` is not installed.
    import os as _os

    def _render_reflex_image(current, boxes, *, scene=False, meta=None):
        if scene:
            boxes = []
        current = np.asarray(current, dtype=np.uint8)
        sh, sw = current.shape[:2]
        left, top, right, bottom = 0, 0, sw, sh
        by_box = (meta or {}).get("by_box") or {}
        _raw_lead = (meta or {}).get("lead_s")
        lead_s = 0.20 if _raw_lead is None else float(_raw_lead)
        if boxes and not scene:
            x0, y0 = min(x for x, y, w, h in boxes), min(y for x, y, w, h in boxes)
            x1, y1 = max(x + w for x, y, w, h in boxes), max(y + h for x, y, w, h in boxes)
            margin = max(160, x1 - x0, y1 - y0)
            left, top = max(0, x0 - margin), max(0, y0 - margin)
            right, bottom = min(sw, x1 + margin), min(sh, y1 + margin)
        crop = current[top:bottom, left:right].copy()
        h, w = crop.shape[:2]
        crop_sz = int(_os.environ.get("VICOR_REFLEX_CROP_SIZE", "168") or "168")
        scale = min(1.0, crop_sz / max(1, w), crop_sz / max(1, h))
        pil = Image.fromarray(crop)
        if scale < 1.0:
            pil = pil.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(pil)

        def _pt(sx, sy):
            return (round((sx - left) * pil.width / max(1, w)), round((sy - top) * pil.height / max(1, h)))

        for idx, (bx, by, bw, bh) in enumerate(boxes, 1):
            p0, p1 = _pt(bx, by), _pt(bx + bw, by + bh)
            g = by_box.get((int(bx), int(by), int(bw), int(bh)))
            if g and lead_s > 1e-3:
                vx, vy = float(g.get("vx", 0.0) or 0.0), float(g.get("vy", 0.0) or 0.0)
                if math.hypot(vx, vy) >= 20.0:
                    cx, cy = bx + 0.5 * bw, by + 0.5 * bh
                    px, py = cx + vx * lead_s, cy + vy * lead_s
                    q0, q1 = _pt(px - 0.5 * bw, py - 0.5 * bh), _pt(px + 0.5 * bw, py + 0.5 * bh)
                    draw.rectangle((q0[0], q0[1], max(q0[0], q1[0]), max(q0[1], q1[1])), outline=(0, 220, 255), width=1)
                    sc, sp = _pt(cx, cy), _pt(px, py)
                    draw.line((sc[0], sc[1], sp[0], sp[1]), fill=(255, 230, 0), width=2)
            draw.rectangle((p0[0] - 2, p0[1] - 2, max(p0[0], p1[0]) + 2, max(p0[1], p1[1]) + 2), outline=(220, 32, 32), width=2)
            draw.text((max(0, p0[0] - 2), max(0, p0[1] - 14)), str(idx), fill=(255, 255, 255))
        buf = io.BytesIO()
        pil.save(buf, format="PNG", optimize=False)
        return buf.getvalue(), {"region": {"x": left, "y": top, "width": right - left, "height": bottom - top}}

from .geometry_sandbox import GeometrySandbox


class FrameStreamTracker:
    """Maintains per-camera grayscale, background EMA, frame diff, and track state for `_detect`."""

    def __init__(self, dt_s: float = 0.04) -> None:
        self.dt_s = float(dt_s)
        self._streams: dict[str, dict[str, Any]] = {}

    def push_frame(self, camera: str, rgb: np.ndarray, *, timestamp_s: float | None = None) -> dict[str, Any]:
        rgb_u8 = np.asarray(rgb, dtype=np.uint8)
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        now = float(timestamp_s) if timestamp_s is not None else time.monotonic()
        st = self._streams.get(camera)
        if st is None or st["gray"].shape != gray.shape:
            st = {
                "frame": rgb_u8,
                "gray": gray,
                "bg_f": gray.astype(np.float32),
                "dprev": np.zeros_like(gray),
                "dbg": np.zeros_like(gray),
                "idx": 1,
                "ts": now,
                "dt": self.dt_s,
                "tracks": {},
                "ntid": 1,
            }
            self._streams[camera] = st
            return st

        prev_gray = st["gray"]
        dt = max(1e-3, now - st["ts"]) if now > st["ts"] else self.dt_s
        dprev = cv2.absdiff(gray, prev_gray)
        bg_u8 = np.clip(st["bg_f"], 0, 255).astype(np.uint8)
        dbg = cv2.absdiff(gray, bg_u8)
        cv2.accumulateWeighted(gray.astype(np.float32), st["bg_f"], 0.08)
        st.update(
            frame=rgb_u8,
            gray=gray,
            dprev=dprev,
            dbg=dbg,
            idx=int(st["idx"]) + 1,
            ts=now,
            dt=dt,
        )
        return st


@dataclass
class ReflexSpec3D:
    """Declarative event-triggered 3D reflex specification synthesized by Main VLM."""

    name: str
    camera: str = "head"
    mode: str = "appearance"  # "motion" | "appearance" | "template" | "color"
    dynamics: str = "moving"  # "moving" | "any"
    roi: list[int] | None = None  # [x, y, w, h] in camera pixels
    guidance_40w: str = "Confirm if candidate matches the target object in the grasp zone; output 0 for distractors."
    action_type: str = "STRIKE_GRASP"  # "STRIKE_GRASP" | "CLOSE_LIFT" | "ALERT_ESCALATE"
    arm: str = "right"
    z_grasp: float = 0.76
    approach_dz: float = 0.08
    lift_dz: float = 0.12
    rpy: list[float] = field(default_factory=lambda: [0.0, 1.5708, 0.0])
    open_m: float = 0.075
    grasp_steps: int = 6
    threshold: float = 0.35
    motion_thr: float = 4.0
    color_rgb: list[int] | None = None
    reference_crop_box: list[int] | None = None  # [x, y, w, h] cropped from current snapshot
    reference_camera: str | None = None
    fires: int = 0
    rejects: int = 0
    last_outcome: str | None = None


def compose_reference_and_candidate_png(
    reference_rgb: np.ndarray | None,
    candidate_png_bytes: bytes,
) -> bytes:
    """Compose `[Ref Target T | Motion-Annotated Candidate Crop]` into one compact PNG for fast VLM."""
    cand_img = Image.open(io.BytesIO(candidate_png_bytes)).convert("RGB")
    if reference_rgb is None or reference_rgb.size == 0:
        return candidate_png_bytes

    ref_pil = Image.fromarray(np.asarray(reference_rgb, dtype=np.uint8)).convert("RGB")
    target_h = cand_img.height
    scale = min(1.5, max(0.35, (target_h - 22) / max(1, ref_pil.height)))
    rw = max(48, min(168, int(round(ref_pil.width * scale))))
    rh = max(48, min(target_h - 20, int(round(ref_pil.height * scale))))
    ref_resized = ref_pil.resize((rw, rh), Image.Resampling.BILINEAR)

    pad = 8
    panel_w = rw + pad * 3 + cand_img.width
    panel_h = max(target_h + 18, rh + 24)
    canvas = Image.new("RGB", (panel_w, panel_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 3), "REF TARGET", fill=(120, 235, 160))
    draw.text((rw + pad * 2, 3), "LIVE CANDIDATES", fill=(255, 220, 110))
    canvas.paste(ref_resized, (pad, 18))
    draw.rectangle((pad - 1, 17, pad + rw, 18 + rh), outline=(80, 210, 120), width=1)
    canvas.paste(cand_img, (rw + pad * 2, 18))

    out = io.BytesIO()
    canvas.save(out, format="PNG", optimize=False)
    return out.getvalue()


def parse_fast_reflex_choice(raw_text: str, num_candidates: int) -> int:
    """Parse fast VLM output (`0`/`NONE`/`REJECT` -> 0, `FIRE k` or integer `1..K` -> k)."""
    if not raw_text or num_candidates <= 0:
        return 0
    cleaned = re.sub(r"<think>.*?</think>", " ", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    upper = cleaned.upper()
    if re.search(r"\b(NONE|REJECT|FALSE_ALARM|WAIT|SKIP)\b", upper):
        return 0
    m_fire = re.search(r"\b(?:FIRE|CANDIDATE|BOX|SELECT|PICK)\s*#?(\d+)\b", upper)
    if m_fire:
        idx = int(m_fire.group(1))
        return idx if 1 <= idx <= num_candidates else 0
    m_json = re.search(r"\{[^{}]+\}", cleaned)
    if m_json:
        try:
            obj = json.loads(m_json.group(0))
            cand = int(obj.get("candidate", obj.get("box", obj.get("choice", 0))))
            return cand if 1 <= cand <= num_candidates else 0
        except Exception:
            pass
    m_num = re.search(r"(?<![\d.])(\d+)(?![\d.])", cleaned)
    if m_num:
        idx = int(m_num.group(1))
        return idx if 1 <= idx <= num_candidates else 0
    return 0


class ReflexBridge3D:
    """Couples ViCoR's visual detector + fast `thinking=none` VLM branch with calibrated 3D RUA actions."""

    def __init__(
        self,
        geometry: GeometrySandbox,
        *,
        mode: str = "full",  # "full" | "pure-python" | "pure-vlm"
        pause_during_inference: bool = True,
        lead_s_unpaused: float = 0.24,
        reflex_model: str = "Qwen3.8-Flash-Next",
        reflex_base_url: str = "http://127.0.0.1:8189/v1",
        reflex_api_key: str = "EMPTY",
        memory_path: Path | None = None,
        fast_vlm_fn: Callable[[bytes, ReflexSpec3D, list[dict[str, Any]]], str] | None = None,
    ) -> None:
        if mode not in {"full", "pure-python", "pure-vlm"}:
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.geometry = geometry
        self.mode = mode
        self.pause_during_inference = bool(pause_during_inference)
        self.lead_s_unpaused = float(lead_s_unpaused)
        self.reflex_model = reflex_model
        self.reflex_base_url = reflex_base_url.rstrip("/")
        self.reflex_api_key = reflex_api_key
        self.memory_path = memory_path
        self.fast_vlm_fn = fast_vlm_fn

        self.tracker = FrameStreamTracker(dt_s=0.04)
        self.reflexes: dict[str, ReflexSpec3D] = {}
        self.reference_patches: dict[str, np.ndarray] = {}
        self.event_log: list[dict[str, Any]] = []

        if self.memory_path and self.memory_path.is_file():
            self.load_memory(self.memory_path)

    def effective_lead_s(self) -> float:
        """Zero predictive lead when simulator clock is paused/stepped during inference."""
        return 0.0 if self.pause_during_inference else self.lead_s_unpaused

    def set_reflex(self, **kwargs: Any) -> dict[str, Any]:
        spec = ReflexSpec3D(
            name=str(kwargs["name"]),
            camera=str(kwargs.get("camera", "head")),
            mode=str(kwargs.get("mode", "appearance")),
            dynamics=str(kwargs.get("dynamics", "moving")),
            roi=list(kwargs["roi"]) if kwargs.get("roi") is not None else None,
            guidance_40w=" ".join(str(kwargs.get("guidance_40w", "")).split()[:45])
            or "Confirm target match in grasp zone; output 0 for distractors.",
            action_type=str(kwargs.get("action_type", "STRIKE_GRASP")),
            arm=str(kwargs.get("arm", "right")),
            z_grasp=float(kwargs.get("z_grasp", 0.76)),
            approach_dz=float(kwargs.get("approach_dz", 0.08)),
            lift_dz=float(kwargs.get("lift_dz", 0.12)),
            rpy=[float(v) for v in kwargs.get("rpy", [0.0, 1.5708, 0.0])],
            open_m=float(kwargs.get("open_m", 0.075)),
            grasp_steps=int(kwargs.get("grasp_steps", 6)),
            threshold=float(kwargs.get("threshold", 0.35)),
            motion_thr=float(kwargs.get("motion_thr", 4.0)),
            color_rgb=[int(v) for v in kwargs["color_rgb"]] if kwargs.get("color_rgb") is not None else None,
            reference_crop_box=[int(v) for v in kwargs["reference_crop_box"]]
            if kwargs.get("reference_crop_box") is not None
            else None,
            reference_camera=str(kwargs.get("reference_camera") or kwargs.get("camera", "head")),
        )
        ref_status = "none"
        if spec.reference_crop_box is not None:
            rcam = spec.reference_camera or spec.camera
            rgb = self.geometry.load_camera_rgb(rcam)
            rx, ry, rw, rh = spec.reference_crop_box
            H, W = rgb.shape[:2]
            x0, y0 = max(0, rx), max(0, ry)
            x1, y1 = min(W, rx + rw), min(H, ry + rh)
            if x1 - x0 < 6 or y1 - y0 < 6:
                raise ValueError(f"reference_crop_box {spec.reference_crop_box} is too small on {W}x{H} frame")
            self.reference_patches[spec.name] = rgb[y0:y1, x0:x1].copy()
            ref_status = f"captured_{x1 - x0}x{y1 - y0}_from_{rcam}"
        elif isinstance(kwargs.get("reference_rgb"), np.ndarray):
            self.reference_patches[spec.name] = np.asarray(kwargs["reference_rgb"], dtype=np.uint8).copy()
            h, w = self.reference_patches[spec.name].shape[:2]
            ref_status = f"supplied_{w}x{h}"

        self.reflexes[spec.name] = spec
        self._persist_if_configured()
        return {
            "call_ok": True,
            "reflex": asdict(spec),
            "reference_patch": ref_status,
            "effective_lead_s": self.effective_lead_s(),
        }

    def drop_reflex(self, name: str) -> dict[str, Any]:
        removed = self.reflexes.pop(name, None)
        self.reference_patches.pop(name, None)
        self._persist_if_configured()
        return {"call_ok": True, "dropped": removed is not None, "name": name}

    def list_reflexes(self) -> dict[str, Any]:
        return {
            "call_ok": True,
            "mode": self.mode,
            "effective_lead_s": self.effective_lead_s(),
            "reflexes": {k: asdict(v) for k, v in self.reflexes.items()},
        }

    def _build_detector_rule(self, spec: ReflexSpec3D) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        lead_s = self.effective_lead_s()
        images: dict[str, np.ndarray] = {}
        ref = self.reference_patches.get(spec.name)
        if ref is not None:
            images["target"] = ref
        actual_mode = spec.mode
        if actual_mode in {"appearance", "template"} and "target" not in images:
            actual_mode = "motion"
        rule: dict[str, Any] = {
            "name": spec.name,
            "mode": actual_mode,
            "space": "3d",
            "dynamics": spec.dynamics,
            "roi": tuple(spec.roi) if spec.roi is not None else None,
            "threshold": spec.threshold,
            "motion_thr": spec.motion_thr,
            "lead_s": lead_s,
            "max_k": 4,
        }
        if "target" in images:
            rule["image"] = "target"
        if spec.color_rgb is not None:
            rule["color"] = tuple(spec.color_rgb)
        return rule, images

    def _query_fast_vlm(
        self,
        panel_png: bytes,
        spec: ReflexSpec3D,
        candidates: list[dict[str, Any]],
    ) -> tuple[int, str, float]:
        t0 = time.perf_counter()
        if self.fast_vlm_fn is not None:
            raw = self.fast_vlm_fn(panel_png, spec, candidates)
            choice = parse_fast_reflex_choice(raw, len(candidates))
            return choice, raw, round(time.perf_counter() - t0, 4)

        b64 = base64.b64encode(panel_png).decode("ascii")
        cand_desc = "; ".join(
            f"#{i}: box={list(c['box'])}, score={c.get('score', 0.0):.2f}, v=({c.get('vx', 0.0):.1f},{c.get('vy', 0.0):.1f})px/s"
            for i, c in enumerate(candidates, 1)
        )
        sys_prompt = (
            "You are ViCoR's fast minimal-thinking visual reflex gate for a 3D robot arm. "
            "Inspect the red numbered candidate box(es) (and REF TARGET on the left if shown). "
            "Reply with ONLY `FIRE <k>` (1-based candidate index) if candidate <k> satisfies the guidance, "
            "or `0` to reject false alarms."
        )
        user_text = f"Guidance: {spec.guidance_40w}\nCandidates: {cand_desc}\nDecision (`FIRE <k>` or `0`):"
        headers = {"Authorization": f"Bearer {self.reflex_api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.reflex_model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        with httpx.Client(trust_env=False, timeout=8.0) as client:
            resp = client.post(f"{self.reflex_base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        raw = str(data["choices"][0]["message"].get("content") or "").strip()
        choice = parse_fast_reflex_choice(raw, len(candidates))
        return choice, raw, round(time.perf_counter() - t0, 4)

    def evaluate_frame(
        self,
        name: str,
        rgb: np.ndarray,
        *,
        timestamp_s: float | None = None,
    ) -> dict[str, Any]:
        """Run ViCoR's Python detector + fast VLM gate on one live frame without executing motion yet."""
        if name not in self.reflexes:
            raise ValueError(f"Unknown reflex {name!r}; registered: {sorted(self.reflexes)}")
        spec = self.reflexes[name]
        trk = self.tracker.push_frame(spec.camera, rgb, timestamp_s=timestamp_s)
        rule, images = self._build_detector_rule(spec)
        hits = _detect(rule, trk, images)
        if not hits:
            return {"triggered": False, "reason": "no_detector_hit", "frame_idx": trk["idx"]}

        candidates = hits[:4]
        boxes = [tuple(int(v) for v in c["box"]) for c in candidates]
        lead_s = self.effective_lead_s()
        by_box = {
            tuple(int(v) for v in c["box"]): {"vx": float(c.get("vx", 0.0)), "vy": float(c.get("vy", 0.0))}
            for c in candidates
        }
        crop_png, render_meta = _render_reflex_image(
            rgb,
            boxes,
            scene=False,
            meta={"by_box": by_box, "lead_s": lead_s, "vis_mode": "trail_ttc"},
        )
        panel_png = compose_reference_and_candidate_png(self.reference_patches.get(spec.name), crop_png)

        if self.mode == "pure-python":
            chosen_idx, raw_reply, latency_s = 1, "PURE_PYTHON_AUTO_1", 0.0
        else:
            chosen_idx, raw_reply, latency_s = self._query_fast_vlm(panel_png, spec, candidates)

        if chosen_idx <= 0:
            spec.rejects += 1
            spec.last_outcome = f"rejected({raw_reply})"
            return {
                "triggered": False,
                "reason": "fast_vlm_rejected",
                "raw_vlm": raw_reply,
                "vlm_latency_s": latency_s,
                "candidate_count": len(candidates),
                "panel_png": panel_png,
            }

        chosen = candidates[chosen_idx - 1]
        u_pred = float(chosen["cx"]) + float(chosen.get("vx", 0.0)) * lead_s
        v_pred = float(chosen["cy"]) + float(chosen.get("vy", 0.0)) * lead_s
        H, W = rgb.shape[:2]
        u_pred = max(0.0, min(float(W - 1), u_pred))
        v_pred = max(0.0, min(float(H - 1), v_pred))
        world_xyz = None
        proj_error = None
        try:
            world_xyz = self.geometry.ray_plane(spec.camera, u_pred, v_pred, spec.z_grasp)
        except Exception as exc:
            proj_error = str(exc)

        spec.fires += 1
        return {
            "triggered": True,
            "chosen_index": chosen_idx,
            "chosen_candidate": {
                "box": list(chosen["box"]),
                "cx": round(float(chosen["cx"]), 2),
                "cy": round(float(chosen["cy"]), 2),
                "vx": round(float(chosen.get("vx", 0.0)), 2),
                "vy": round(float(chosen.get("vy", 0.0)), 2),
                "u_pred": round(u_pred, 2),
                "v_pred": round(v_pred, 2),
                "score": round(float(chosen.get("score", 0.0)), 3),
            },
            "world_xyz": world_xyz,
            "projection_error": proj_error,
            "raw_vlm": raw_reply,
            "vlm_latency_s": latency_s,
            "lead_s_used": lead_s,
            "render_meta": render_meta,
            "panel_png": panel_png,
        }

    def execute_triggered_action(
        self,
        spec: ReflexSpec3D,
        eval_res: dict[str, Any],
        call_tool_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Dispatch the calibrated 3D primitive (`STRIKE_GRASP`, `CLOSE_LIFT`, or `ALERT_ESCALATE`)."""
        receipts: list[dict[str, Any]] = []
        if spec.action_type == "ALERT_ESCALATE":
            spec.last_outcome = "escalated_to_main_vlm"
            self._persist_if_configured()
            return {"action_executed": "ALERT_ESCALATE", "receipts": receipts}

        if spec.action_type == "CLOSE_LIFT":
            r_grasp = call_tool_fn("grasp", {"targets": [{"arm": spec.arm}], "steps": spec.grasp_steps})
            receipts.append({"step": "grasp", "output": r_grasp})
            cur_pose = list((self.geometry.cache.arms or {}).get(spec.arm, {}).get("pose") or [0.25, 0.0, spec.z_grasp, *spec.rpy])
            lift_pose = [cur_pose[0], cur_pose[1], round(cur_pose[2] + spec.lift_dz, 5), cur_pose[3], cur_pose[4], cur_pose[5]]
            r_lift = call_tool_fn("move", {"profile": "standard", "targets": [{"arm": spec.arm, "pose": lift_pose}]})
            receipts.append({"step": "lift", "pose": lift_pose, "output": r_lift})
            spec.last_outcome = "close_lift_done"
            self._persist_if_configured()
            return {"action_executed": "CLOSE_LIFT", "lift_pose": lift_pose, "receipts": receipts}

        # Default: STRIKE_GRASP
        xyz = eval_res.get("world_xyz")
        if xyz is None:
            raise RuntimeError(f"STRIKE_GRASP cannot project pixel to z={spec.z_grasp}: {eval_res.get('projection_error')}")
        gx, gy, gz = float(xyz[0]), float(xyz[1]), float(xyz[2])
        rr, rp, ry = (float(v) for v in spec.rpy)
        pre_pose = [round(gx, 5), round(gy, 5), round(gz + spec.approach_dz, 5), rr, rp, ry]
        grasp_pose = [round(gx, 5), round(gy, 5), round(gz, 5), rr, rp, ry]
        lift_pose = [round(gx, 5), round(gy, 5), round(gz + spec.lift_dz, 5), rr, rp, ry]

        r_pre = call_tool_fn(
            "move",
            {
                "profile": "fast",
                "targets": [{"arm": spec.arm, "pose": pre_pose, "gripper_opening_m": spec.open_m}],
                "max_steps": 18,
            },
        )
        receipts.append({"step": "approach", "pose": pre_pose, "output": r_pre})
        r_plunge = call_tool_fn(
            "move",
            {
                "profile": "precise",
                "targets": [{"arm": spec.arm, "pose": grasp_pose, "gripper_opening_m": spec.open_m}],
                "max_steps": 14,
            },
        )
        receipts.append({"step": "plunge", "pose": grasp_pose, "output": r_plunge})
        r_close = call_tool_fn("grasp", {"targets": [{"arm": spec.arm}], "steps": spec.grasp_steps})
        receipts.append({"step": "grasp", "output": r_close})
        r_lift = call_tool_fn(
            "move",
            {
                "profile": "standard",
                "targets": [{"arm": spec.arm, "pose": lift_pose}],
                "max_steps": 18,
            },
        )
        receipts.append({"step": "lift", "pose": lift_pose, "output": r_lift})
        spec.last_outcome = f"strike_grasp_at_{grasp_pose[:3]}"
        self._persist_if_configured()
        return {
            "action_executed": "STRIKE_GRASP",
            "grasp_pose": grasp_pose,
            "lift_pose": lift_pose,
            "receipts": receipts,
        }

    def watch_reflex(
        self,
        name: str,
        *,
        call_tool_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
        max_ticks: int = 20,
        hold_steps_per_tick: int = 1,
    ) -> dict[str, Any]:
        """Monitor live RoboDojo frames across `max_ticks`, waking fast VLM only when Python `_detect` hits."""
        if name not in self.reflexes:
            return {"call_ok": False, "error": f"Unknown reflex {name!r}"}
        spec = self.reflexes[name]
        sim_time_s = 0.0
        rejections = 0

        # Seed background / initial frame from current snapshot if available
        try:
            init_rgb = self.geometry.load_camera_rgb(spec.camera)
            self.tracker.push_frame(spec.camera, init_rgb, timestamp_s=sim_time_s)
        except Exception:
            pass

        for tick in range(1, int(max_ticks) + 1):
            hold_out = call_tool_fn("hold", {"steps": int(hold_steps_per_tick)})
            sim_time_s += 0.04 * int(hold_steps_per_tick)
            if spec.camera != "head":
                call_tool_fn("view_env_state", {"step": -1, "cameras": [spec.camera]})
            rgb = self.geometry.load_camera_rgb(spec.camera)
            eval_res = self.evaluate_frame(name, rgb, timestamp_s=sim_time_s)
            if eval_res.get("triggered"):
                panel_png = eval_res.pop("panel_png", None)
                act_res = self.execute_triggered_action(spec, eval_res, call_tool_fn)
                record = {
                    "call_ok": True,
                    "triggered": True,
                    "tick": tick,
                    "reflex_name": name,
                    "detection": eval_res,
                    "execution": {
                        "action_executed": act_res["action_executed"],
                        "grasp_pose": act_res.get("grasp_pose"),
                        "lift_pose": act_res.get("lift_pose"),
                    },
                    "_panel_png": panel_png,
                }
                self.event_log.append({k: v for k, v in record.items() if k != "_panel_png"})
                return record
            if eval_res.get("reason") == "fast_vlm_rejected":
                rejections += 1
            if (hold_out.get("state") or {}).get("ended"):
                break

        return {
            "call_ok": True,
            "triggered": False,
            "ticks_watched": int(max_ticks),
            "fast_vlm_rejections": rejections,
            "reflex_name": name,
        }

    def save_memory(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": time.time(),
            "reflexes": {k: asdict(v) for k, v in self.reflexes.items()},
            "recent_events": self.event_log[-20:],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    def load_memory(self, path: Path) -> None:
        data = json.loads(path.read_text())
        for name, item in (data.get("reflexes") or {}).items():
            self.reflexes[name] = ReflexSpec3D(**item)

    def _persist_if_configured(self) -> None:
        if self.memory_path is not None:
            self.save_memory(self.memory_path)
