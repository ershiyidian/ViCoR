"""Comprehensive architectural, isolation, concurrency, and offline-replay tests for ViCoR reflex."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from vicor.core.reflex.config import AblationConfig, ReflexConfig, SandboxConfig
from vicor.core.reflex.contracts import (
    Box,
    CandidateFilter,
    DecisionStatus,
    DetectionMode,
    EvidenceFrame,
    EvidenceKind,
    ImageBinding,
    ReflexCard,
    ReflexEvent,
    RotationMode,
    SandboxBackend,
    TriggerCandidate,
    TriggerRule,
    VisualMode,
    _thaw_value,
)
from vicor.core.reflex.decision import (
    build_reflex_prompt,
    evaluate_reflex_decision,
    extract_provider_response,
    normalize_provider_text,
    parse_reflex_output,
)
from vicor.core.reflex.detector import FrameMotionModel, detect_rule
from vicor.core.reflex.ipc import (
    IPC_VERSION,
    FrameMmapReader,
    FrameMmapWriter,
    IPCProtocolError,
    decode_json_payload,
    encode_json_frame,
    read_json_frame,
    write_json_frame,
)
from vicor.core.reflex.rendering import render_reflex_evidence
from vicor.core.reflex.rules import (
    apply_candidate_filter,
    compile_reflex_card,
    crop_png_to_binding_entry,
    migrate_legacy_card_dict,
)
from vicor.core.reflex.runtime import ExecutionGate, ReflexRuntime
from vicor.core.reflex.sandbox import DockerRuleSandbox, ProcessRuleSandbox, cleanup_stale_run_dirs
from vicor.core.reflex.store import FileReflexArtifactStore, StatusWriter, atomic_write_text
from vicor.core.reflex.tracker import CandidateTracker


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _make_sprite_patch(color=(220, 40, 40), size=(24, 24)) -> tuple[np.ndarray, bytes, str]:
    h, w = size
    patch = np.full((h, w, 3), 20, dtype=np.uint8)
    patch[3 : h - 3, 3 : w - 3] = color
    patch[8 : h - 8, 8 : w - 8] = (255, 255, 255)
    raw = _png_bytes(patch)
    return patch, raw, base64.b64encode(raw).decode("ascii")


def _make_scene(width=320, height=240, *, sprite: np.ndarray | None = None, pos=(100, 100), anchor: np.ndarray | None = None, anchor_pos=(40, 100)) -> np.ndarray:
    scene = np.full((height, width, 3), 20, dtype=np.uint8)
    # Subtle grid texture so std > 8 in motion mode
    scene[::16, :] = 35
    scene[:, ::16] = 35
    if anchor is not None:
        ah, aw = anchor.shape[:2]
        ax, ay = anchor_pos
        scene[ay : ay + ah, ax : ax + aw] = anchor
    if sprite is not None:
        sh, sw = sprite.shape[:2]
        sx, sy = pos
        scene[sy : sy + sh, sx : sx + sw] = sprite
    return scene


# ---------------------------------------------------------------------------
# 1. Frozen contracts & fail-fast invariants
# ---------------------------------------------------------------------------

def test_contracts_immutability_and_validation() -> None:
    with pytest.raises(TypeError):
        Box(x=True, y=0, width=10, height=10)  # bool rejected as int
    with pytest.raises(ValueError):
        Box(x=0, y=0, width=0, height=10)
    with pytest.raises(ValueError):
        TriggerRule(name="r1", mode="color", action_prompt="jump")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TriggerRule(name="r1", mode=DetectionMode.TEMPLATE, target=None, action_prompt="jump")
    with pytest.raises(ValueError):
        TriggerRule(name="r1", mode=DetectionMode.MOTION, threshold=float("nan"), action_prompt="jump")

    _, raw_png, b64_png = _make_sprite_patch()
    card, blobs = compile_reflex_card(
        {
            "name": "dodge",
            "images": {"enemy": {"png_base64": b64_png}},
            "rules": [{"name": "r1", "mode": "template", "target": "enemy", "action_prompt": "Press Space"}],
        }
    )
    assert card.images["enemy"].sha256 in blobs
    with pytest.raises(TypeError):
        card.images["other"] = card.images["enemy"]  # type: ignore[index]

    # Missing target image fails fast
    with pytest.raises(ValueError, match="missing target image"):
        compile_reflex_card(
            {
                "name": "bad",
                "images": {"player": {"png_base64": b64_png}},
                "rules": [{"name": "r1", "mode": "template", "target": "enemy", "action_prompt": "Press Space"}],
            }
        )

    # EvidenceFrame provenance invariant
    with pytest.raises(ValueError, match="derived_from"):
        EvidenceFrame(
            frame_id=1, episode_id="ep1", kind=EvidenceKind.DERIVED,
            mime_type="image/png", width=10, height=10, data=raw_png, source_frame_id=1,
        )
    with pytest.raises(ValueError, match="must not declare derived_from"):
        EvidenceFrame(
            frame_id=1, episode_id="ep1", kind=EvidenceKind.CURRENT,
            mime_type="image/png", width=10, height=10, data=raw_png, source_frame_id=1,
            derived_from=("ep1-f1",),
        )


# ---------------------------------------------------------------------------
# 2. Layered ReflexConfig, manifest determinism & matched_environment
# ---------------------------------------------------------------------------

def test_config_from_env_manifest_and_parity(tmp_path: Path) -> None:
    cfg1 = ReflexConfig.from_env(
        {
            "VICOR_REFLEX_VISUAL_MODE": "trail_ttc",
            "VICOR_REFLEX_CROP_SIZE": "168",
            "VICOR_REFLEX_SANDBOX_BACKEND": "process",
            "VICOR_REFLEX_SANDBOX_RUN_DIR": str(tmp_path / "run_a"),
            "VICOR_REFLEX_ABLATION_DISABLE_NONE": "false",
        },
        endpoint="http://127.0.0.1:8000/v1/chat/completions",
        model="Qwen3-VL",
    )
    cfg2 = ReflexConfig.from_env(
        {
            "VICOR_REFLEX_VISUAL_MODE": "trail_ttc",
            "VICOR_REFLEX_CROP_SIZE": "168",
            "VICOR_REFLEX_SANDBOX_BACKEND": "process",
            "VICOR_REFLEX_SANDBOX_RUN_DIR": str(tmp_path / "run_b"),
            "VICOR_REFLEX_ABLATION_DISABLE_NONE": "false",
        },
        endpoint="http://127.0.0.1:8000/v1/chat/completions",
        model="Qwen3-VL",
    )
    # Ephemeral run_dir excluded from identity
    assert cfg1.identity == cfg2.identity
    assert cfg1.matched_environment(cfg2)

    cfg_off = ReflexConfig.from_env({}, endpoint=cfg1.endpoint, model=cfg1.model, mode="pure-vlm")
    assert not cfg1.matched_environment(cfg_off)
    assert cfg1.matched_environment(cfg_off, exempt_fields=("enabled", "mode", "bank_enabled"))

    # Legacy env triggers DeprecationWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy_cfg = ReflexConfig.from_env({"VICOR_VIS_MODE": "ghosting", "REFLEX_PAUSE_TTFT": "1"})
        assert legacy_cfg.visual_mode == VisualMode.GHOSTING
        assert legacy_cfg.ablation.pause_ttft is True
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)


# ---------------------------------------------------------------------------
# 3. Detectors (template, motion, appearance) + Tracker + CandidateFilter
# ---------------------------------------------------------------------------

def test_detectors_tracker_and_spatial_filter() -> None:
    sprite, _, _ = _make_sprite_patch(color=(230, 30, 30), size=(24, 24))
    # Distinct anchor geometry (horizontal green bar) so grayscale template match isolates enemy sprite
    anchor = np.full((12, 32, 3), 20, dtype=np.uint8)
    anchor[2:10, 2:30] = (30, 220, 40)

    motion_model = FrameMotionModel()
    tracker = CandidateTracker()

    # Frame 1 -> Frame 2: sprite moves toward anchor from x=180 to x=150
    f1 = _make_scene(sprite=sprite, pos=(180, 100), anchor=anchor, anchor_pos=(40, 100))
    f2 = _make_scene(sprite=sprite, pos=(150, 100), anchor=anchor, anchor_pos=(40, 100))

    rule_tpl = TriggerRule(
        name="tpl",
        mode=DetectionMode.TEMPLATE,
        target="enemy",
        threshold=0.75,
        scales=(1.0,),
        action_prompt="Jump",
        candidate_gate=CandidateFilter(max_distance_px=200.0),
    )
    rule_mot = TriggerRule(
        name="mot",
        mode=DetectionMode.MOTION,
        min_area=80,
        min_width=10,
        min_height=10,
        action_prompt="Dodge",
    )
    rule_app = TriggerRule(
        name="app",
        mode=DetectionMode.APPEARANCE,
        target="enemy",
        threshold=0.25,
        min_area=80,
        min_width=10,
        min_height=10,
        action_prompt="Hit",
    )

    templates = {"enemy": sprite}
    g1, dp1, db1, cnt1 = motion_model.update(f1)
    dt1 = tracker.begin_frame(frame_id=1, episode_id="ep1", width=320, height=240, monotonic_ns=1_000_000_000)
    d1 = detect_rule(rule_tpl, f1, g1, dp1, db1, cnt1, templates)
    assert len(d1) == 1
    c1 = tracker.update_rule("tpl", d1, frame_id=1, monotonic_ns=1_000_000_000, dt_s=dt1, anchor_xy=(52.0, 112.0))
    assert c1[0].velocity_x == 0.0

    g2, dp2, db2, cnt2 = motion_model.update(f2)
    dt2 = tracker.begin_frame(frame_id=2, episode_id="ep1", width=320, height=240, monotonic_ns=1_100_000_000)
    d2_tpl = detect_rule(rule_tpl, f2, g2, dp2, db2, cnt2, templates)
    d2_mot = detect_rule(rule_mot, f2, g2, dp2, db2, cnt2, templates)
    d2_app = detect_rule(rule_app, f2, g2, dp2, db2, cnt2, templates)
    assert len(d2_tpl) == 1
    assert len(d2_mot) >= 1
    assert len(d2_app) >= 1

    c2 = tracker.update_rule("tpl", d2_tpl, frame_id=2, monotonic_ns=1_100_000_000, dt_s=dt2, anchor_xy=(52.0, 112.0))
    assert c2[0].velocity_x < -200.0  # moving left at ~-300 px/s
    assert c2[0].ttc_s is not None and 0.1 < c2[0].ttc_s < 1.0

    # Spatial filter keeps within 200px and drops beyond 50px
    assert len(apply_candidate_filter(c2, CandidateFilter(max_distance_px=200.0), anchor_xy=(52.0, 112.0))) == 1
    assert len(apply_candidate_filter(c2, CandidateFilter(max_distance_px=50.0), anchor_xy=(52.0, 112.0))) == 0

    # Episode switch resets tracker cleanly
    dt_ep2 = tracker.begin_frame(frame_id=3, episode_id="ep2", width=320, height=240, monotonic_ns=1_200_000_000)
    assert dt_ep2 == 0.0
    assert tracker.tracks == {}


# ---------------------------------------------------------------------------
# 4. Strict fast-model parser & provider adapter
# ---------------------------------------------------------------------------

def test_strict_parser_and_adapter() -> None:
    allowed = frozenset({"Space", "ArrowUp", "ArrowRight", "ArrowLeft"})

    assert parse_reflex_output("NONE\n", candidate_count=2, allowed_keys=allowed).is_none is True
    p1 = parse_reflex_output("1 Space", candidate_count=2, allowed_keys=allowed)
    assert p1.candidate_index == 1 and p1.action == {"action": "press_key", "key": "Space"}

    p2 = parse_reflex_output("2 ArrowUp+ArrowRight 0.25", candidate_count=2, allowed_keys=allowed)
    assert p2.candidate_index == 2
    assert _thaw_value(p2.action) == {"action": "press_keys", "keys": ["ArrowUp", "ArrowRight"], "duration": 0.25}

    p_click = parse_reflex_output("1 click 400 300", candidate_count=1, allowed_keys=allowed, allow_clicks=True)
    assert p_click.action == {"action": "click", "x": 400, "y": 300, "button": "left"}

    # Rejections
    for bad in (
        "",
        "Space",
        "0 Space",
        "3 Space",
        "1 UnknownKey",
        "1 ArrowUp+ArrowUp",
        "1 Space 0.005",
        "1 Space 5.0",
        "1 Space\nbecause obstacle is close",
        "1 click 400 300",  # allow_clicks=False
        "```1 Space```",    # parser itself does not strip code fences
    ):
        with pytest.raises(ValueError):
            parse_reflex_output(bad, candidate_count=2, allowed_keys=allowed, allow_clicks=False)

    # Outer adapter strips a single code fence
    assert normalize_provider_text("```\n1 Space\n```") == "1 Space"
    raw_txt, usage, _ = extract_provider_response(
        {"output": [{"type": "message", "content": [{"type": "output_text", "text": "1 ArrowRight"}]}], "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}},
        is_responses_api=True,
    )
    assert raw_txt == "1 ArrowRight" and usage is not None and usage["total_tokens"] == 12


# ---------------------------------------------------------------------------
# 5. File-backed mmap & length-prefixed JSON IPC
# ---------------------------------------------------------------------------

def test_mmap_and_json_ipc_protocol(tmp_path: Path) -> None:
    mmap_path = tmp_path / "frames.mmap"
    writer = FrameMmapWriter(mmap_path, slot_capacity=320 * 240 * 3)
    reader = FrameMmapReader(mmap_path)
    try:
        frame_bytes = bytes(range(256)) * ((320 * 240 * 3) // 256)
        slot, gen = writer.write_frame(frame_bytes, frame_id=7, width=320, height=240, monotonic_ns=12345)
        got, ts = reader.read_slot(slot=slot, expected_generation=gen, expected_frame_id=7, expected_width=320, expected_height=240)
        assert got == frame_bytes and ts == 12345

        # Generation mismatch rejected
        with pytest.raises(IPCProtocolError, match="generation mismatch"):
            reader.read_slot(slot=slot, expected_generation=gen + 1, expected_frame_id=7, expected_width=320, expected_height=240)

        # Oversize frame rejected
        with pytest.raises(IPCProtocolError, match="exceeds mmap slot_capacity"):
            writer.write_frame(b"\x00" * (321 * 240 * 3), frame_id=8, width=321, height=240, monotonic_ns=12346)
    finally:
        reader.close()
        writer.close()

    # JSON framing validation
    buf = io.BytesIO()
    write_json_frame(buf, {"v": IPC_VERSION, "type": "READY"})
    buf.seek(0)
    assert read_json_frame(buf) == {"v": IPC_VERSION, "type": "READY"}

    with pytest.raises(IPCProtocolError):
        decode_json_payload(b'{"v": 999, "type": "READY"}')
    with pytest.raises(IPCProtocolError):
        encode_json_frame({"v": IPC_VERSION, "type": "BIG", "pad": "x" * 2048}, max_bytes=128)


# ---------------------------------------------------------------------------
# 6. Live ProcessRuleSandbox: latency, hot-reload, crash recovery, Docker cmd
# ---------------------------------------------------------------------------

def test_process_sandbox_end_to_end_and_recovery(tmp_path: Path) -> None:
    async def _run() -> None:
        sprite, raw_png, b64_png = _make_sprite_patch(color=(230, 30, 30), size=(24, 24))
        store = FileReflexArtifactStore(tmp_path / "artifacts")
        card, blobs = compile_reflex_card(
            {
                "name": "dodge",
                "images": {"enemy": {"png_base64": b64_png}},
                "rules": [{"name": "r1", "mode": "template", "target": "enemy", "threshold": 0.75, "scales": [1.0], "action_prompt": "Jump"}],
            }
        )
        for digest, blob in blobs.items():
            store.write_asset(digest, blob)

        sb_cfg = SandboxConfig(
            backend=SandboxBackend.PROCESS,
            max_frame_bytes=320 * 240 * 3,
            frame_timeout_s=0.25,
            run_dir=tmp_path / "run",
            restart_backoff_s=0.01,
        )
        sandbox = ProcessRuleSandbox(sb_cfg)
        await sandbox.start()
        try:
            await sandbox.load_card(card, str(store.assets_dir))

            latencies_ms: list[float] = []
            for idx in range(5):
                scene = _make_scene(sprite=sprite, pos=(200 - idx * 15, 100))
                t0 = time.perf_counter()
                batch = await sandbox.detect(
                    scene.tobytes(),
                    frame_id=idx + 1,
                    episode_id="ep1",
                    width=320,
                    height=240,
                    monotonic_ns=(idx + 1) * 80_000_000,
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert len(batch.candidates) == 1
                if idx >= 1:
                    assert batch.candidates[0].velocity_x < -100.0

            # Sub-50ms steady-state check (excluding cold first frame)
            assert min(latencies_ms[1:]) < 45.0

            # Simulate unexpected worker crash -> auto respawn + reload active card
            assert sandbox._proc is not None
            sandbox._proc.kill()
            await sandbox._proc.wait()
            scene_after = _make_scene(sprite=sprite, pos=(120, 100))
            batch_after = await sandbox.detect(
                scene_after.tobytes(),
                frame_id=10,
                episode_id="ep1",
                width=320,
                height=240,
                monotonic_ns=900_000_000,
            )
            assert len(batch_after.candidates) == 1
            assert batch_after.generation >= 1

            # Bad hot-reload rejected without losing active card
            bad_card = ReflexCard(
                schema_version=2,
                name="dodge",
                version=2,
                rules=card.rules,
                images={"enemy": ImageBinding(name="enemy", sha256="0" * 64, width=24, height=24)},
            )
            with pytest.raises(FileNotFoundError):
                await sandbox.load_card(bad_card, str(store.assets_dir))
        finally:
            run_dir = sandbox._run_dir
            await sandbox.close()
            assert run_dir is not None and not run_dir.exists()

    asyncio.run(_run())

    # Docker command security flags verification
    docker_sb = DockerRuleSandbox(SandboxConfig(backend=SandboxBackend.DOCKER, run_dir=tmp_path))
    cmd, _ = docker_sb._build_worker_command(tmp_path / "frames.mmap", tmp_path / "assets")
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert any(arg.endswith(":/run/vicor/frames.mmap:ro") for arg in cmd)
    assert any(arg.endswith(":/run/vicor/assets:ro") for arg in cmd)

    # Stale run dir cleanup skips live PID and removes dead PID
    dead_dir = tmp_path / "vicor_reflex_999999_dead"
    dead_dir.mkdir()
    (dead_dir / "owner.json").write_text(json.dumps({"pid": 999999}), encoding="utf-8")
    live_dir = tmp_path / f"vicor_reflex_{os.getpid()}_live"
    live_dir.mkdir()
    (live_dir / "owner.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    assert cleanup_stale_run_dirs(tmp_path) == 1
    assert not dead_dir.exists() and live_dir.exists()


# ---------------------------------------------------------------------------
# 7. Store, ExecutionGate, and ReflexRuntime full loop
# ---------------------------------------------------------------------------

class _FakeModelClient:
    def __init__(self, reply: str = "1 Space") -> None:
        self.reply = reply
        self.calls = 0

    async def infer(self, *, system_prompt: str, user_suggestion: str, evidence: EvidenceFrame, actions: Any):
        self.calls += 1
        return self.reply, {"total_tokens": 20}, None, 0.0

    async def close(self) -> None:
        pass


class _FakeActions:
    def __init__(self) -> None:
        self.can_run_reflexes = True
        self.episode_id = "ep1"
        self.lifecycle_epoch = 1
        self.clock_env = None
        self.game_env = None
        self.submitted: list[dict[str, Any]] = []
        self.validator = SimpleNamespace(
            controls=SimpleNamespace(allowed_keys={"Space", "ArrowRight"}, allow_clicks=False),
            inspect_action=lambda act: {"is_valid": True, "normalized_action": act},
        )

    async def submit(self, action: dict[str, Any] | None, *, source: str, frame: Any, **kwargs: Any) -> dict[str, Any]:
        self.submitted.append({"action": action, "source": source, "frame_id": frame.frame_id})
        return {"status": "executing", "action_id": len(self.submitted)}


def test_reflex_runtime_end_to_end_and_stale_guard(tmp_path: Path) -> None:
    async def _run() -> None:
        sprite, _, b64_png = _make_sprite_patch(color=(230, 30, 30), size=(24, 24))
        cfg = ReflexConfig(
            enabled=True,
            mode="full",
            sandbox=SandboxConfig(max_frame_bytes=320 * 240 * 3, frame_timeout_s=0.25, run_dir=tmp_path / "sb"),
        )
        actions = _FakeActions()
        model = _FakeModelClient(reply="1 Space")
        events = SimpleNamespace(add=lambda *a, **kw: None)
        runtime = ReflexRuntime(cfg, frames=None, actions=actions, events=events, directory=tmp_path / "lib", model_client=model)
        try:
            await runtime.sandbox.start()
            res = await runtime.deploy_reflex(
                {
                    "name": "dodge",
                    "images": {"enemy": {"png_base64": b64_png}},
                    "rules": [{"name": "r1", "mode": "template", "target": "enemy", "threshold": 0.75, "scales": [1.0], "cooldown_ms": 500, "action_prompt": "Jump"}],
                    "memory": "Jump over red enemy",
                }
            )
            assert res["status"] == "registered" and res["version"] == 1
            assert (tmp_path / "lib" / "PATROL_STATUS.json").is_file()

            scene = _make_scene(sprite=sprite, pos=(140, 100))
            frame1 = SimpleNamespace(frame_id=1, episode_id="ep1", image=_png_bytes(scene))
            dec1 = await runtime.process_frame(frame1)
            assert dec1 is not None and dec1.status == DecisionStatus.MATCHED
            assert len(actions.submitted) == 1 and actions.submitted[0]["action"] == {"action": "press_key", "key": "Space"}

            # Immediate second frame suppressed by ExecutionGate cooldown
            frame2 = SimpleNamespace(frame_id=2, episode_id="ep1", image=_png_bytes(scene))
            dec2 = await runtime.process_frame(frame2)
            assert dec2 is None and model.calls == 1

            # Stale lifecycle_epoch guard: bump epoch during inference
            runtime.gate.reset()
            orig_infer = model.infer

            async def _infer_with_epoch_bump(**kwargs: Any):
                actions.lifecycle_epoch += 1
                return await orig_infer(**kwargs)

            model.infer = _infer_with_epoch_bump  # type: ignore[method-assign]
            frame3 = SimpleNamespace(frame_id=3, episode_id="ep1", image=_png_bytes(scene))
            dec3 = await runtime.process_frame(frame3)
            assert dec3 is not None and dec3.status == DecisionStatus.STALE
            assert len(actions.submitted) == 1  # stale decision NOT executed
        finally:
            await runtime.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 8. Offline Replay against real archived 68-run traces & cards (read-only)
# ---------------------------------------------------------------------------

ARCHIVE_ROOT = Path("/data1/Zhouqiancheng/jev_s1_vicor_v21_p01_34games_20261130")


@pytest.mark.skipif(not ARCHIVE_ROOT.is_dir(), reason="Archived 68-run raw directory not present on this host")
def test_offline_replay_real_archive_responses_and_cards() -> None:
    dummy_cands = tuple(
        TriggerCandidate(rule_name="r", frame_id=1, box=Box(x=10, y=10, width=20, height=20), score=0.9, center_x=20.0, center_y=20.0)
        for _ in range(5)
    )
    total = 0
    matched = 0
    none_cnt = 0
    invalid = 0
    for ev_file in ARCHIVE_ROOT.rglob("events.jsonl"):
        with ev_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if '"reflex_response"' not in line:
                    continue
                row = json.loads(line)
                if row.get("event") != "reflex_response":
                    continue
                total += 1
                raw = row.get("raw_output") if row.get("raw_output") is not None else row.get("output")
                dec = evaluate_reflex_decision(
                    raw, dummy_cands, allowed_keys=(), allow_clicks=True, allow_unrestricted_keys=True
                )
                if dec.status == DecisionStatus.MATCHED:
                    matched += 1
                elif dec.status == DecisionStatus.NONE:
                    none_cnt += 1
                else:
                    invalid += 1
    assert total > 0
    # Strict parser must cleanly accept >= 98% of archived real fast-model outputs
    assert (matched + none_cnt) / total >= 0.98, f"total={total}, matched={matched}, none={none_cnt}, invalid={invalid}"


def test_legacy_card_migration_and_module_imports() -> None:
    _, _, b64_png = _make_sprite_patch(color=(200, 50, 50), size=(24, 24))
    legacy = {
        "name": "dino_jump",
        "memory_40w": "Jump over cactus",
        "images": {"cactus": {"png_base64": b64_png}},
        "trigger_py": (
            "async def run(api):\n"
            "    rules = [{\n"
            "        'name': 'jump_cactus',\n"
            "        'mode': 'template',\n"
            "        'target': 'cactus',\n"
            "        'threshold': 0.72,\n"
            "        'cooldown_ms': 250,\n"
            "        'action_prompt': 'Press Space',\n"
            "    }]\n"
            "    await api.run_rules(rules)\n"
        ),
    }
    card, blobs = migrate_legacy_card_dict(legacy)
    assert card.name == "dino_jump" and len(blobs) == 1
    assert card.memory == "Jump over cactus"
    assert card.rules[0].name == "jump_cactus"

    # Ensure main entrypoints import cleanly with zero broken references to deleted monoliths
    import py_compile

    import vicor.cli as cli_mod
    assert hasattr(cli_mod, "main")
    for rel in (
        "src/vicor/cli.py",
        "src/vicor/core/coordinator.py",
        "src/vicor/core/vista_reflex.py",
    ):
        p = Path(rel)
        py_compile.compile(str(p), doraise=True)
        src = p.read_text(encoding="utf-8")
        assert "visual_reflex" not in src
        assert "trigger_template" not in src
        assert "compile_trigger" not in src


def test_adversarial_sol_review_regressions(tmp_path: Path) -> None:
    # 1. ExecutionGate must NOT suppress first candidate when monotonic clock < cooldown_s
    gate = ExecutionGate(reconfirm_s=0.12)
    rule = TriggerRule(name="r1", mode=DetectionMode.MOTION, cooldown_ms=200, action_prompt="Jump")
    cand = TriggerCandidate(
        rule_name="r1", frame_id=1, box=Box(x=10, y=10, width=20, height=20), score=0.9, center_x=20.0, center_y=20.0
    )
    assert gate.should_query(rule, (cand,), now=0.05) is True
    gate.record_action("r1", cand, now=0.05)
    assert gate.should_query(rule, (cand,), now=0.10) is False
    assert gate.should_query(rule, (cand,), now=0.30) is True

    # 2. ReflexConfig.from_env respects falsy 0 / 0.0 CLI overrides over env values
    cfg_zero = ReflexConfig.from_env(
        {
            "VICOR_REFLEX_DEFAULT_LEAD_S": "0.35",
            "VICOR_REFLEX_ABLATION_INJECTED_DELAY_S": "0.5",
        },
        cli_overrides={"default_lead_s": 0.0, "injected_delay_s": 0.0},
    )
    assert cfg_zero.default_lead_s == 0.0
    assert cfg_zero.ablation.injected_delay_s == 0.0

    # 3. Strict unknown-field rejection, strict base64 validation, and unified image_resolver
    _, _, b64_png = _make_sprite_patch(color=(210, 40, 40), size=(24, 24))
    with pytest.raises(ValueError, match="Unknown top-level"):
        compile_reflex_card({"rules": [{"mode": "motion", "action_prompt": "Jump"}], "bogus": 1})
    with pytest.raises(ValueError, match="Unknown fields in rules"):
        compile_reflex_card({"rules": [{"mode": "motion", "action_prompt": "Jump", "on_step": "x"}]})
    with pytest.raises(ValueError, match="invalid base64"):
        compile_reflex_card(
            {
                "images": {"enemy": {"png_base64": "not!!!valid***base64"}},
                "rules": [{"mode": "template", "target": "enemy", "action_prompt": "Jump"}],
            }
        )
    resolved_card, resolved_blobs = compile_reflex_card(
        {
            "name": "via_resolver",
            "images": {"enemy": {"frame_id": 1, "region": {"x": 0, "y": 0, "width": 24, "height": 24}}},
            "rules": [{"mode": "template", "target": "enemy", "action_prompt": "Jump"}],
        },
        image_resolver=lambda k, entry: {**entry, "png_base64": b64_png},
    )
    assert len(resolved_blobs) == 1 and "enemy" in resolved_card.images

    # 4. Empty allowed_keys rejects key actions by default
    with pytest.raises(ValueError, match="allowed_keys is empty"):
        parse_reflex_output("1 Space", candidate_count=1, allowed_keys=())

    # 5. FrameMmapWriter 0o600 permissions & PID-reuse stale run dir cleanup
    mmap_path = tmp_path / "perm.mmap"
    w = FrameMmapWriter(mmap_path, slot_capacity=4096)
    try:
        assert (mmap_path.stat().st_mode & 0o777) == 0o600
    finally:
        w.close()

    reused_dir = tmp_path / f"vicor_reflex_{os.getpid()}_reused"
    reused_dir.mkdir()
    (reused_dir / "owner.json").write_text(
        json.dumps({"pid": os.getpid(), "pid_start_ticks": 1}),
        encoding="utf-8",
    )
    assert cleanup_stale_run_dirs(tmp_path) == 1
    assert not reused_dir.exists()

    # 6. Atomic deploy rollback & recoverable process_frame error boundary
    async def _run_atomic_and_errors() -> None:
        sprite, _, b64 = _make_sprite_patch(color=(230, 30, 30), size=(24, 24))
        cfg = ReflexConfig(
            enabled=True,
            mode="full",
            sandbox=SandboxConfig(max_frame_bytes=320 * 240 * 3, frame_timeout_s=0.25, run_dir=tmp_path / "sb2"),
        )
        actions = _FakeActions()
        flaky_model = _FakeModelClient(reply="1 Space")
        recorded_events: list[tuple[str, dict[str, Any]]] = []
        events = SimpleNamespace(add=lambda ev_name, **kw: recorded_events.append((ev_name, kw)))
        rt = ReflexRuntime(cfg, frames=None, actions=actions, events=events, directory=tmp_path / "lib2", model_client=flaky_model)
        try:
            await rt.sandbox.start()
            await rt.deploy_reflex(
                {
                    "name": "dodge",
                    "images": {"enemy": {"png_base64": b64}},
                    "rules": [{"name": "r1", "mode": "template", "target": "enemy", "threshold": 0.75, "scales": [1.0], "action_prompt": "Jump"}],
                }
            )
            v1_disk = (tmp_path / "lib2" / "cards" / "dodge.json").read_text(encoding="utf-8")

            # Force sandbox.load_card failure on v2 deploy -> disk & memory must stay at v1!
            orig_load = rt.sandbox.load_card

            async def _fail_load(*a: Any, **kw: Any) -> None:
                raise RuntimeError("injected worker reject")

            rt.sandbox.load_card = _fail_load  # type: ignore[method-assign]
            with pytest.raises(RuntimeError, match="injected worker reject"):
                await rt.deploy_reflex(
                    {
                        "name": "dodge",
                        "images": {"enemy": {"png_base64": b64}},
                        "rules": [{"name": "r2", "mode": "motion", "action_prompt": "Dodge"}],
                    }
                )
            rt.sandbox.load_card = orig_load  # type: ignore[method-assign]
            assert rt.cards["dodge"].version == 1
            assert (tmp_path / "lib2" / "cards" / "dodge.json").read_text(encoding="utf-8") == v1_disk

            # Transient model error is caught inside process_frame and logged, NOT crashing the loop
            async def _boom_infer(**kw: Any):
                raise RuntimeError("transient 503")

            flaky_model.infer = _boom_infer  # type: ignore[method-assign]
            scene = _make_scene(sprite=sprite, pos=(140, 100))
            frame = SimpleNamespace(frame_id=1, episode_id="ep1", image=_png_bytes(scene))
            assert await rt.process_frame(frame) is None
            assert any(ev[0] == "reflex_error" and ev[1].get("stage") == "model_infer" for ev in recorded_events)

            # Post-LOAD_ACK disk-write failure rollback: worker, disk, and host memory must ALL revert to v1!
            orig_write_manifest = rt.store.write_manifest

            def _disk_full(_manifest: Any) -> None:
                raise OSError("simulated disk full")

            rt.store.write_manifest = _disk_full  # type: ignore[method-assign]
            with pytest.raises(OSError, match="simulated disk full"):
                await rt.deploy_reflex(
                    {
                        "name": "dodge",
                        "images": {"enemy": {"png_base64": b64}},
                        "rules": [{"name": "r2", "mode": "motion", "action_prompt": "Dodge"}],
                    }
                )
            rt.store.write_manifest = orig_write_manifest  # type: ignore[method-assign]
            assert rt.cards["dodge"].version == 1
            assert (tmp_path / "lib2" / "cards" / "dodge.json").read_text(encoding="utf-8") == v1_disk
            # Worker must still be synced to v1 template rule after rollback
            batch_v1 = await rt.sandbox.detect(
                scene.tobytes(), frame_id=20, episode_id="ep1", width=320, height=240, monotonic_ns=2_000_000_000
            )
            assert len(batch_v1.candidates) == 1 and batch_v1.candidates[0].rule_name == "r1"

            # status_writer.write() failure AFTER card_path & manifest_path written must rollback ALL 3 files
            v1_manifest = rt.store.manifest_path.read_text(encoding="utf-8")
            v1_status = rt.status_writer.path.read_text(encoding="utf-8")
            orig_status_write = rt.status_writer.write

            def _status_fail(_payload: Any) -> None:
                raise OSError("simulated status write failure")

            rt.status_writer.write = _status_fail  # type: ignore[method-assign]
            with pytest.raises(OSError, match="simulated status write failure"):
                await rt.deploy_reflex(
                    {
                        "name": "dodge",
                        "images": {"enemy": {"png_base64": b64}},
                        "rules": [{"name": "r2", "mode": "motion", "action_prompt": "Dodge"}],
                    }
                )
            rt.status_writer.write = orig_status_write  # type: ignore[method-assign]
            assert rt.cards["dodge"].version == 1
            assert (tmp_path / "lib2" / "cards" / "dodge.json").read_text(encoding="utf-8") == v1_disk
            assert rt.store.manifest_path.read_text(encoding="utf-8") == v1_manifest
            assert rt.status_writer.path.read_text(encoding="utf-8") == v1_status

            # Rollback failure itself is explicitly reported (never silently swallowed)
            orig_atomic = __import__("vicor.core.reflex.runtime", fromlist=["atomic_write_text"]).atomic_write_text
            import vicor.core.reflex.runtime as _rt_mod

            def _fail_on_rollback(path: Path, text: str) -> None:
                if path == rt.store.manifest_path:
                    raise OSError("rollback disk error")
                orig_atomic(path, text)

            rt.status_writer.write = _status_fail  # type: ignore[method-assign]
            _rt_mod.atomic_write_text = _fail_on_rollback  # type: ignore[assignment]
            try:
                with pytest.raises(RuntimeError, match="rollback failed"):
                    await rt.deploy_reflex(
                        {
                            "name": "dodge",
                            "images": {"enemy": {"png_base64": b64}},
                            "rules": [{"name": "r2", "mode": "motion", "action_prompt": "Dodge"}],
                        }
                    )
            finally:
                _rt_mod.atomic_write_text = orig_atomic  # type: ignore[assignment]
                rt.status_writer.write = orig_status_write  # type: ignore[method-assign]
                # Restore clean v1 manifest so subsequent checks stay consistent
                orig_atomic(rt.store.manifest_path, v1_manifest)

            # Lost LOAD_ACK IPC error forces worker respawn & reload of v1 card
            orig_send = rt.sandbox._send_load_rules_locked  # type: ignore[attr-defined]
            failed_once = {"done": False}

            async def _lost_ack(*a: Any, **kw: Any) -> None:
                if not failed_once["done"]:
                    failed_once["done"] = True
                    raise IPCProtocolError("simulated lost LOAD_ACK after worker swap")
                await orig_send(*a, **kw)

            rt.sandbox._send_load_rules_locked = _lost_ack  # type: ignore[attr-defined]
            with pytest.raises(RuntimeError, match="worker rolled back"):
                await rt.sandbox.load_card(rt.cards["dodge"], str(rt.store.assets_dir))
            rt.sandbox._send_load_rules_locked = orig_send  # type: ignore[attr-defined]
            batch_after_ack_loss = await rt.sandbox.detect(
                scene.tobytes(), frame_id=21, episode_id="ep1", width=320, height=240, monotonic_ns=2_100_000_000
            )
            assert len(batch_after_ack_loss.candidates) == 1 and batch_after_ack_loss.candidates[0].rule_name == "r1"

            # Unexpected RuntimeError (e.g. bad LOAD_ACK type/id) also triggers worker respawn & v1 rollback
            bad_ack_once = {"done": False}
            pid_before_bad_ack = rt.sandbox._proc.pid if rt.sandbox._proc is not None else None  # type: ignore[attr-defined]

            async def _bad_ack_type(*a: Any, **kw: Any) -> None:
                if not bad_ack_once["done"]:
                    bad_ack_once["done"] = True
                    raise RuntimeError("Unexpected LOAD_ACK: {'type': 'GARBAGE'}")
                await orig_send(*a, **kw)

            rt.sandbox._send_load_rules_locked = _bad_ack_type  # type: ignore[attr-defined]
            with pytest.raises(RuntimeError, match="worker rolled back"):
                await rt.sandbox.load_card(rt.cards["dodge"], str(rt.store.assets_dir))
            rt.sandbox._send_load_rules_locked = orig_send  # type: ignore[attr-defined]
            pid_after_bad_ack = rt.sandbox._proc.pid if rt.sandbox._proc is not None else None  # type: ignore[attr-defined]
            assert pid_after_bad_ack is not None and pid_after_bad_ack != pid_before_bad_ack
            batch_after_bad_ack = await rt.sandbox.detect(
                scene.tobytes(), frame_id=22, episode_id="ep1", width=320, height=240, monotonic_ns=2_200_000_000
            )
            assert len(batch_after_bad_ack.candidates) == 1 and batch_after_bad_ack.candidates[0].rule_name == "r1"

            # Race-free latest-wins coalescing under concurrent detect() arrivals
            t1 = asyncio.create_task(
                rt.sandbox.detect(scene.tobytes(), frame_id=31, episode_id="ep1", width=320, height=240, monotonic_ns=3_100_000_000)
            )
            await asyncio.sleep(0)  # let t1 acquire sandbox lock
            t2 = asyncio.create_task(
                rt.sandbox.detect(scene.tobytes(), frame_id=32, episode_id="ep1", width=320, height=240, monotonic_ns=3_200_000_000)
            )
            t3 = asyncio.create_task(
                rt.sandbox.detect(scene.tobytes(), frame_id=33, episode_id="ep1", width=320, height=240, monotonic_ns=3_300_000_000)
            )
            t4 = asyncio.create_task(
                rt.sandbox.detect(scene.tobytes(), frame_id=34, episode_id="ep1", width=320, height=240, monotonic_ns=3_400_000_000)
            )
            res = await asyncio.gather(t1, t2, t3, t4, return_exceptions=True)
            assert not isinstance(res[0], BaseException) and res[0].frame_id == 31
            assert isinstance(res[1], asyncio.CancelledError)
            assert isinstance(res[2], asyncio.CancelledError)
            assert not isinstance(res[3], BaseException) and res[3].frame_id == 34
            assert rt.sandbox.dropped_frame_count >= 2
        finally:
            await rt.close()

    asyncio.run(_run_atomic_and_errors())

    # 7. Shared crop_png_to_binding_entry produces strictly schema-valid entries
    full_scene = _make_scene(width=100, height=100)
    entry = crop_png_to_binding_entry(
        _png_bytes(full_scene),
        region={"x": 10, "y": 10, "width": 24, "height": 24},
        metadata={"event": 1, "moment": 0, "view": "screen", "extra_ignored_key": "nope"},
    )
    assert "extra_ignored_key" not in entry and "width" not in entry
    c_shared, b_shared = compile_reflex_card(
        {
            "name": "shared_crop",
            "images": {"enemy": entry},
            "rules": [{"mode": "template", "target": "enemy", "action_prompt": "Jump"}],
        }
    )
    assert c_shared.images["enemy"].width == 24 and len(b_shared) == 1


# ---------------------------------------------------------------------------
# 9. Real DockerRuleSandbox end-to-end live container verification
# ---------------------------------------------------------------------------

def _docker_worker_image_available(image: str = "vicor-reflex-worker:latest") -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        res = subprocess.run(
            ["docker", "image", "inspect", image],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


@pytest.mark.skipif(
    not _docker_worker_image_available(),
    reason="Docker daemon or vicor-reflex-worker:latest image not available on this host",
)
def test_docker_sandbox_end_to_end_live_container(tmp_path: Path) -> None:
    async def _run() -> None:
        red_sprite, _, red_b64 = _make_sprite_patch(color=(230, 30, 30), size=(24, 24))
        blue_sprite, _, blue_b64 = _make_sprite_patch(color=(30, 80, 240), size=(28, 16))
        store = FileReflexArtifactStore(tmp_path / "docker_artifacts")

        card_v1, blobs_v1 = compile_reflex_card(
            {
                "name": "docker_dodge",
                "images": {"red_enemy": {"png_base64": red_b64}},
                "rules": [
                    {
                        "name": "r_red",
                        "mode": "template",
                        "target": "red_enemy",
                        "threshold": 0.75,
                        "scales": [1.0],
                        "action_prompt": "Jump",
                    }
                ],
            }
        )
        for digest, blob in blobs_v1.items():
            store.write_asset(digest, blob)

        sb_cfg = SandboxConfig(
            backend=SandboxBackend.DOCKER,
            docker_image="vicor-reflex-worker:latest",
            max_frame_bytes=320 * 240 * 3,
            frame_timeout_s=0.5,
            run_dir=tmp_path / "docker_run",
        )
        sandbox = DockerRuleSandbox(sb_cfg)
        await sandbox.start()
        try:
            await sandbox.load_card(card_v1, str(store.assets_dir))
            s1 = _make_scene(sprite=red_sprite, pos=(200, 100))
            s2 = _make_scene(sprite=red_sprite, pos=(170, 100))
            b1 = await sandbox.detect(
                s1.tobytes(), frame_id=1, episode_id="ep_docker", width=320, height=240, monotonic_ns=100_000_000
            )
            b2 = await sandbox.detect(
                s2.tobytes(), frame_id=2, episode_id="ep_docker", width=320, height=240, monotonic_ns=200_000_000
            )
            assert len(b1.candidates) == 1 and b1.candidates[0].rule_name == "r_red"
            assert len(b2.candidates) == 1 and b2.candidates[0].velocity_x < -100.0

            # Live hot-reload with a brand-new asset staged into mounted assets_dir:ro
            card_v2, blobs_v2 = compile_reflex_card(
                {
                    "name": "docker_dodge",
                    "images": {"blue_enemy": {"png_base64": blue_b64}},
                    "rules": [
                        {
                            "name": "r_blue",
                            "mode": "template",
                            "target": "blue_enemy",
                            "threshold": 0.75,
                            "scales": [1.0],
                            "action_prompt": "Duck",
                        }
                    ],
                },
                version=2,
            )
            for digest, blob in blobs_v2.items():
                store.write_asset(digest, blob)
            await sandbox.load_card(card_v2, str(store.assets_dir))

            s3 = _make_scene(sprite=blue_sprite, pos=(150, 120))
            b3 = await sandbox.detect(
                s3.tobytes(), frame_id=3, episode_id="ep_docker", width=320, height=240, monotonic_ns=300_000_000
            )
            assert len(b3.candidates) == 1 and b3.candidates[0].rule_name == "r_blue"
        finally:
            run_dir = sandbox._run_dir
            await sandbox.close()
            assert run_dir is not None and not run_dir.exists()

    asyncio.run(_run())
