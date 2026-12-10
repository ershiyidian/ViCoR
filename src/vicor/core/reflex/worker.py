"""Resident isolated detection worker process.

Runs ONLY fixed ViCoR OpenCV detection + tracking over a read-only file-backed mmap
frame buffer and read-only content-addressed assets. Never executes arbitrary Python.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .contracts import Box, CandidateFilter, DetectionMode, RotationMode, TriggerRule
from .detector import FrameMotionModel, detect_rule, detect_template, nms_detections
from .ipc import IPC_VERSION, FrameMmapReader, IPCProtocolError, read_json_frame, write_json_frame
from .rules import apply_candidate_filter
from .tracker import CandidateTracker

MAX_TOTAL_CANDIDATES = 64


def _apply_rlimits(*, memory_bytes: int, cpu_seconds: int, nofile: int) -> None:
    for limit_kind, value in (
        (resource.RLIMIT_CPU, cpu_seconds),
        (resource.RLIMIT_NOFILE, nofile),
        (resource.RLIMIT_AS, memory_bytes),
    ):
        try:
            soft, hard = resource.getrlimit(limit_kind)
            target = value if hard == resource.RLIM_INFINITY else min(value, hard)
            if soft == resource.RLIM_INFINITY or target < soft:
                resource.setrlimit(limit_kind, (target, hard))
        except (OSError, ValueError):
            pass


def _parse_rule_dict(raw: dict[str, Any]) -> TriggerRule:
    roi_raw = raw.get("roi")
    roi = Box(**roi_raw) if isinstance(roi_raw, dict) else None
    gate_raw = raw.get("candidate_gate") or {}
    gate = CandidateFilter(**gate_raw)
    return TriggerRule(
        name=str(raw["name"]),
        mode=DetectionMode(str(raw["mode"])),
        target=raw.get("target"),
        anchor=raw.get("anchor"),
        roi=roi,
        threshold=float(raw["threshold"]),
        scales=tuple(float(s) for s in raw["scales"]),
        flip_h=bool(raw["flip_h"]),
        rotation=RotationMode(str(raw["rotation"])),
        min_motion_score=float(raw["min_motion_score"]),
        diff_threshold=int(raw["diff_threshold"]),
        bp_threshold=int(raw["bp_threshold"]),
        min_area=int(raw["min_area"]),
        max_area=int(raw["max_area"]),
        min_width=int(raw["min_width"]),
        min_height=int(raw["min_height"]),
        max_candidates=int(raw["max_candidates"]),
        cooldown_ms=int(raw["cooldown_ms"]),
        candidate_gate=gate,
        action_prompt=str(raw["action_prompt"]),
    )


def _load_verified_assets(asset_dir: Path, images: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    root = asset_dir.resolve()
    loaded: dict[str, np.ndarray] = {}
    for name, info in images.items():
        digest = str(info["sha256"])
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid asset sha256 for {name!r}")
        candidate_path = (root / f"{digest}.png").resolve()
        if candidate_path.parent != root or not candidate_path.is_file():
            raise FileNotFoundError(f"Verified asset not found for {name!r}: {digest}.png")
        raw_bytes = candidate_path.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != digest:
            raise ValueError(f"Asset digest mismatch for {name!r}")
        with Image.open(io.BytesIO(raw_bytes)) as img:
            loaded[str(name)] = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return loaded


def run_worker(
    *,
    mmap_path: Path,
    asset_dir: Path,
    max_message_bytes: int,
    memory_bytes: int,
    cpu_seconds: int,
    nofile: int,
) -> int:
    _apply_rlimits(memory_bytes=memory_bytes, cpu_seconds=cpu_seconds, nofile=nofile)
    reader = FrameMmapReader(mmap_path)
    motion_model = FrameMotionModel()
    tracker = CandidateTracker()

    active_digest: str | None = None
    active_rules: tuple[TriggerRule, ...] = ()
    active_templates: dict[str, np.ndarray] = {}

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    try:
        write_json_frame(stdout, {"v": IPC_VERSION, "type": "READY"}, max_bytes=max_message_bytes)
        while True:
            msg = read_json_frame(stdin, max_bytes=max_message_bytes)
            if msg is None:
                return 0
            mtype = msg["type"]
            req_id = msg.get("request_id")

            if mtype == "SHUTDOWN":
                write_json_frame(stdout, {"v": IPC_VERSION, "type": "SHUTDOWN_ACK", "request_id": req_id}, max_bytes=max_message_bytes)
                return 0

            if mtype == "LOAD_RULES":
                try:
                    new_digest = str(msg["card_digest"])
                    new_rules = tuple(_parse_rule_dict(r) for r in msg["rules"])
                    new_templates = _load_verified_assets(asset_dir, dict(msg.get("images") or {}))
                    active_digest = new_digest
                    active_rules = new_rules
                    active_templates = new_templates
                    tracker.reset()
                    write_json_frame(
                        stdout,
                        {"v": IPC_VERSION, "type": "LOAD_ACK", "request_id": req_id, "ok": True, "card_digest": active_digest},
                        max_bytes=max_message_bytes,
                    )
                except Exception as exc:
                    write_json_frame(
                        stdout,
                        {"v": IPC_VERSION, "type": "LOAD_ACK", "request_id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"},
                        max_bytes=max_message_bytes,
                    )
                continue

            if mtype == "FRAME":
                started = time.perf_counter()
                try:
                    slot = int(msg["slot"])
                    generation = int(msg["generation"])
                    frame_id = int(msg["frame_id"])
                    episode_id = str(msg["episode_id"])
                    width = int(msg["width"])
                    height = int(msg["height"])
                    rgb_bytes, monotonic_ns = reader.read_slot(
                        slot=slot,
                        expected_generation=generation,
                        expected_frame_id=frame_id,
                        expected_width=width,
                        expected_height=height,
                    )
                    rgb = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((height, width, 3))
                    gray, dprev, dbg, frame_count = motion_model.update(rgb)
                    dt_s = tracker.begin_frame(
                        frame_id=frame_id,
                        episode_id=episode_id,
                        width=width,
                        height=height,
                        monotonic_ns=monotonic_ns,
                    )

                    anchor_cache: dict[str, tuple[float, float]] = {}
                    for rule in active_rules:
                        if rule.anchor and rule.anchor not in anchor_cache and rule.anchor in active_templates:
                            anc_raw = detect_template(
                                rgb,
                                gray,
                                active_templates[rule.anchor],
                                roi=None,
                                threshold=0.60,
                                scales=(1.0, 0.8, 1.2),
                                flip_h=False,
                                rotation=RotationMode.NONE,
                                max_raw=4,
                            )
                            anc_kept = nms_detections(anc_raw, iou_threshold=0.35, max_k=1)
                            if anc_kept:
                                anchor_cache[rule.anchor] = (anc_kept[0].center_x, anc_kept[0].center_y)

                    all_candidates: list[dict[str, Any]] = []
                    for rule in active_rules:
                        raw_dets = detect_rule(rule, rgb, gray, dprev, dbg, frame_count, active_templates)
                        anc_xy = anchor_cache.get(rule.anchor) if rule.anchor else None
                        tracked = tracker.update_rule(
                            rule.name,
                            raw_dets,
                            frame_id=frame_id,
                            monotonic_ns=monotonic_ns,
                            dt_s=dt_s,
                            anchor_xy=anc_xy,
                        )
                        filtered = apply_candidate_filter(tracked, rule.candidate_gate, anchor_xy=anc_xy)
                        for cand in filtered[: rule.max_candidates]:
                            if len(all_candidates) >= MAX_TOTAL_CANDIDATES:
                                break
                            all_candidates.append(cand.to_dict())
                        if len(all_candidates) >= MAX_TOTAL_CANDIDATES:
                            break

                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    write_json_frame(
                        stdout,
                        {
                            "v": IPC_VERSION,
                            "type": "RESULT",
                            "request_id": req_id,
                            "generation": generation,
                            "frame_id": frame_id,
                            "card_digest": active_digest,
                            "anchors": {k: [round(v[0], 2), round(v[1], 2)] for k, v in anchor_cache.items()},
                            "candidates": all_candidates,
                            "elapsed_ms": round(elapsed_ms, 3),
                        },
                        max_bytes=max_message_bytes,
                    )
                except (IPCProtocolError, Exception) as exc:
                    write_json_frame(
                        stdout,
                        {
                            "v": IPC_VERSION,
                            "type": "ERROR",
                            "request_id": req_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                        max_bytes=max_message_bytes,
                    )
                continue

            write_json_frame(
                stdout,
                {"v": IPC_VERSION, "type": "ERROR", "request_id": req_id, "error": f"Unknown message type: {mtype!r}"},
                max_bytes=max_message_bytes,
            )
    finally:
        reader.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ViCoR isolated visual detection worker")
    parser.add_argument("--mmap-path", required=True, type=Path)
    parser.add_argument("--asset-dir", required=True, type=Path)
    parser.add_argument("--max-message-bytes", type=int, default=256 * 1024)
    parser.add_argument("--memory-bytes", type=int, default=1024 * 1024 * 1024)
    parser.add_argument("--cpu-seconds", type=int, default=3600)
    parser.add_argument("--nofile", type=int, default=64)
    args = parser.parse_args(argv)
    return run_worker(
        mmap_path=args.mmap_path,
        asset_dir=args.asset_dir,
        max_message_bytes=args.max_message_bytes,
        memory_bytes=args.memory_bytes,
        cpu_seconds=args.cpu_seconds,
        nofile=args.nofile,
    )


if __name__ == "__main__":
    raise SystemExit(main())
