"""Host-side ReflexRuntime: ExecutionGate, hot-reload card orchestration, and isolated detection loop."""

from __future__ import annotations

import asyncio
import collections
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from .config import ReflexConfig
from .contracts import (
    DecisionStatus,
    DetectionBatch,
    EvidenceFrame,
    ReflexCard,
    ReflexDecision,
    ReflexEvent,
    ReflexModelClient,
    RuleSandbox,
    TriggerCandidate,
    TriggerRule,
    _thaw_value,
)
from .decision import OpenAIReflexClient, build_reflex_prompt, evaluate_reflex_decision
from .rendering import render_reflex_evidence
from .rules import compile_reflex_card
from .sandbox import create_rule_sandbox
from .store import FileReflexArtifactStore, StatusWriter, atomic_write_text


@dataclass
class _RuleGateState:
    last_action_at: float | None = None
    last_query_at: float | None = None
    none_cells: dict[tuple[int, int], float] = None  # type: ignore[assignment]
    recent_action_cell: tuple[tuple[int, int], float] | None = None

    def __post_init__(self) -> None:
        if self.none_cells is None:
            self.none_cells = {}


class ExecutionGate:
    """Host-owned temporal gate unifying per-rule cooldown, NONE cache, and duplicate-action suppression."""

    def __init__(self, *, none_ttl_s: float = 0.45, cell_px: int = 24, reconfirm_s: float = 0.12) -> None:
        self._none_ttl_s = none_ttl_s
        self._cell_px = max(4, cell_px)
        self._reconfirm_s = reconfirm_s
        self._states: dict[str, _RuleGateState] = {}

    def reset(self) -> None:
        self._states.clear()

    def _cell(self, cand: TriggerCandidate) -> tuple[int, int]:
        return (int(cand.center_x // self._cell_px), int(cand.center_y // self._cell_px))

    def should_query(self, rule: TriggerRule, candidates: Sequence[TriggerCandidate], *, now: float) -> bool:
        if not candidates:
            return False
        st = self._states.setdefault(rule.name, _RuleGateState())
        if st.last_action_at is not None and (now - st.last_action_at) < rule.cooldown_s:
            return False
        if st.last_query_at is not None and (now - st.last_query_at) < self._reconfirm_s:
            return False
        # Prune expired NONE cells
        st.none_cells = {cell: ts for cell, ts in st.none_cells.items() if (now - ts) < self._none_ttl_s}
        # Suppress only if EVERY candidate sits in a recently-NONE'd cell
        if all(self._cell(c) in st.none_cells for c in candidates):
            return False
        return True

    def record_query(self, rule_name: str, *, now: float) -> None:
        st = self._states.setdefault(rule_name, _RuleGateState())
        st.last_query_at = now

    def record_none(self, rule_name: str, candidates: Sequence[TriggerCandidate], *, now: float) -> None:
        st = self._states.setdefault(rule_name, _RuleGateState())
        for c in candidates:
            st.none_cells[self._cell(c)] = now

    def record_action(self, rule_name: str, chosen: TriggerCandidate, *, now: float) -> None:
        st = self._states.setdefault(rule_name, _RuleGateState())
        st.last_action_at = now
        st.none_cells.clear()
        st.recent_action_cell = (self._cell(chosen), now)


def _decode_rgb(frame_image: bytes) -> tuple[np.ndarray, bytes, int, int]:
    with Image.open(io.BytesIO(frame_image)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    return rgb, rgb.tobytes(), w, h


def _format_rule_suggestion(rule: TriggerRule, candidates: Sequence[TriggerCandidate]) -> str:
    lines = [f"Rule `{rule.name}`: {rule.action_prompt}"]
    for idx, c in enumerate(candidates, 1):
        ttc_str = f" ttc={c.ttc_s:.2f}s" if c.ttc_s is not None else ""
        lines.append(
            f"  #{idx}: box=({c.box.x},{c.box.y},{c.box.width},{c.box.height}) "
            f"center=({c.center_x:.0f},{c.center_y:.0f}) v=({c.velocity_x:.0f},{c.velocity_y:.0f}){ttc_str}"
        )
    return "\n".join(lines)


class ReflexRuntime:
    """Orchestrates declarative reflex cards, isolated worker detection, fast VLM confirmation, and actions."""

    def __init__(
        self,
        config: ReflexConfig,
        frames: Any,
        actions: Any,
        events: Any,
        directory: Path,
        *,
        sandbox: RuleSandbox | None = None,
        model_client: ReflexModelClient | None = None,
        artifact_store: FileReflexArtifactStore | None = None,
    ) -> None:
        self.config = config
        self.mode = config.mode
        self.bank_enabled = config.bank_enabled
        self.frames = frames
        self.actions = actions
        self.events = events
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cards_dir = self.directory / "cards"
        self.cards_dir.mkdir(parents=True, exist_ok=True)

        self.store = artifact_store or FileReflexArtifactStore(self.directory / "reflex_artifacts")
        self.status_writer = StatusWriter(self.directory / "PATROL_STATUS.json")
        self.sandbox: RuleSandbox = sandbox or create_rule_sandbox(config.sandbox)
        self.model_client: ReflexModelClient = model_client or OpenAIReflexClient(config)
        self.gate = ExecutionGate()

        self.cards: dict[str, ReflexCard] = {}
        self.state: dict[str, dict[str, Any]] = {}
        self.stats: dict[str, dict[str, int]] = {}
        self.notifications: list[dict[str, Any]] = []
        self._notice_seq = 0
        self.revision = 0

        self._rgb_history: collections.deque[np.ndarray] = collections.deque(maxlen=4)
        self._recent_latencies: collections.deque[float] = collections.deque(maxlen=16)
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._effect_tasks: set[asyncio.Task[Any]] = set()
        self._recent_previews: list[dict[str, Any]] = []
        self._best_score: float | None = None
        self._best_cards: dict[str, ReflexCard] = {}
        self._worse_rounds = 0
        self._closed = False
        self._last_episode_id: str | None = None
        self._deploy_lock = asyncio.Lock()
        self._consecutive_errors = 0
        self._max_consecutive_errors = 20

        self.store.write_manifest(self.config.manifest())

    def _lead_s(self) -> float:
        if not self.config.ablation.adaptive_lead or not self._recent_latencies:
            return self.config.default_lead_s
        ordered = sorted(self._recent_latencies)
        return ordered[len(ordered) // 2]

    def _notify(self, kind: str, **values: Any) -> dict[str, Any]:
        self._notice_seq += 1
        row = {"id": self._notice_seq, "event": kind, "monotonic": time.monotonic(), **values}
        self.notifications.append(row)
        return row

    def drain_notifications(self) -> list[dict[str, Any]]:
        out = list(self.notifications)
        self.notifications.clear()
        return out

    async def deploy_reflex(
        self,
        payload: Mapping[str, Any],
        *,
        default_name: str = "visual_program",
        image_resolver: Callable[[str, Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Validate, persist, hot-load into worker with ack, and activate a declarative ReflexCard."""
        async with self._deploy_lock:
            card_name = str(payload.get("name") or default_name).strip()
            existing = self.cards.get(card_name)
            next_version = (existing.version + 1) if existing is not None else 1
            card, asset_blobs = compile_reflex_card(
                payload,
                default_name=card_name,
                version=next_version,
                existing_images=existing.images if existing is not None else None,
                image_resolver=image_resolver,
            )
            # Stage immutable content-addressed assets first, then wait for worker LOAD_ACK
            # BEFORE mutating persisted card JSON or host memory (atomic deploy transaction).
            for digest, blob in asset_blobs.items():
                self.store.write_asset(digest, blob)

            # Snapshot all host state & persisted files BEFORE mutating the worker so any
            # snapshot I/O error aborts cleanly without leaving worker ahead of host state.
            card_path = self.cards_dir / f"{card.name}.json"
            manifest_path = self.store.manifest_path
            status_path = self.status_writer.path
            prev_card_bytes = card_path.read_bytes() if card_path.is_file() else None
            prev_manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else None
            prev_status_bytes = status_path.read_bytes() if status_path.is_file() else None
            prev_cards = dict(self.cards)
            prev_revision = self.revision
            prev_state = dict(self.state)
            worker_loaded = False
            try:
                await self.sandbox.load_card(card, str(self.store.assets_dir))
                worker_loaded = True
                atomic_write_text(card_path, json.dumps(card.manifest(), ensure_ascii=False, indent=2) + "\n")
                self.store.write_manifest(self.config.manifest(card_digest=card.source_digest))
                self.status_writer.write(
                    {"status": "active", "active_card": card.name, "version": card.version, "digest": card.source_digest}
                )
                self.cards[card.name] = card
                self.revision += 1
                self.gate.reset()
                self.stats.setdefault(card.name, {"query_count": 0, "action_count": 0, "none_count": 0, "invalid_count": 0})
                self.state[card.name] = {"version": card.version, "memory": card.memory, "last_decision": None}
            except BaseException as exc:
                # Compensating rollback across host disk, host memory, and worker active card
                self.cards = prev_cards
                self.revision = prev_revision
                self.state = prev_state
                rollback_errors: list[str] = []
                for path_obj, prev_bytes in (
                    (card_path, prev_card_bytes),
                    (manifest_path, prev_manifest_bytes),
                    (status_path, prev_status_bytes),
                ):
                    try:
                        if prev_bytes is not None:
                            atomic_write_text(path_obj, prev_bytes.decode("utf-8"))
                        else:
                            path_obj.unlink(missing_ok=True)
                    except Exception as rb_exc:
                        rollback_errors.append(f"restore {path_obj.name}: {rb_exc}")
                if worker_loaded:
                    try:
                        if existing is not None:
                            await self.sandbox.load_card(existing, str(self.store.assets_dir))
                        elif hasattr(self.sandbox, "_restart_worker_locked"):
                            await self.sandbox.close()
                            await self.sandbox.start()
                    except Exception as rb_exc:
                        rollback_errors.append(f"restore worker: {rb_exc}")
                if rollback_errors:
                    raise RuntimeError(
                        f"deploy_reflex failed ({exc!r}) and rollback failed: {'; '.join(rollback_errors)}"
                    ) from exc
                raise

            self.store.record(
                ReflexEvent(
                    kind="reflex_registered",
                    monotonic_s=time.monotonic(),
                    payload={"name": card.name, "version": card.version, "digest": card.source_digest, "rule_count": len(card.rules)},
                )
            )
            if self.events is not None:
                self.events.add(
                    "reflex_registered",
                    name=card.name,
                    version=card.version,
                    digest=card.source_digest,
                    rule_count=len(card.rules),
                )
            return {
                "status": "registered",
                "name": card.name,
                "version": card.version,
                "source_digest": card.source_digest,
                "rule_names": [r.name for r in card.rules],
            }

    def drop_reflex(self, name: str = "visual_program") -> dict[str, Any]:
        removed = self.cards.pop(name, None)
        self.state.pop(name, None)
        self.gate.reset()
        if removed is not None:
            self.revision += 1
            self.store.record(ReflexEvent(kind="reflex_dropped", monotonic_s=time.monotonic(), payload={"name": name}))
            self.status_writer.write({"status": "idle", "active_card": None})
            return {"status": "dropped", "name": name, "version": removed.version}
        return {"status": "not_found", "name": name}

    def list(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, card in self.cards.items():
            out.append(
                {
                    "name": name,
                    "version": card.version,
                    "source_digest": card.source_digest,
                    "memory": card.memory,
                    "rules": [r.to_dict() for r in card.rules],
                    "stats": dict(self.stats.get(name, {})),
                    "reflex": dict(self.state.get(name, {}).get("last_decision") or {}),
                }
            )
        return out

    async def preview(self, name: str, frame: Any) -> tuple[bytes, dict[str, Any]]:
        card = self.cards[name]
        rgb, rgb_bytes, w, h = _decode_rgb(frame.image)
        try:
            batch = await self.sandbox.detect(
                rgb_bytes,
                frame_id=int(frame.frame_id),
                episode_id=str(frame.episode_id),
                width=w,
                height=h,
                monotonic_ns=time.monotonic_ns(),
                timeout_s=max(0.25, self.config.sandbox.frame_timeout_s),
            )
            evidence = render_reflex_evidence(
                rgb,
                batch.candidates,
                frame_id=int(frame.frame_id),
                episode_id=str(frame.episode_id),
                visual_mode=self.config.visual_mode,
                crop_size=self.config.crop_size,
                lead_s=self._lead_s(),
            )
            return evidence.data, {
                "match_boxes": [list(c.box.as_tuple()) for c in batch.candidates],
                "dry_run_error": None,
                "card_digest": card.source_digest,
            }
        except Exception as exc:
            return frame.image, {"match_boxes": [], "dry_run_error": f"{type(exc).__name__}: {exc}"}

    def _allowed_controls(self) -> tuple[frozenset[str], bool, Any]:
        validator = getattr(self.actions, "validator", None)
        controls = getattr(validator, "controls", None)
        allowed_keys = frozenset(getattr(controls, "allowed_keys", None) or ())
        allow_clicks = bool(getattr(controls, "allow_clicks", False))
        inspect_fn = getattr(validator, "inspect_action", None)
        return allowed_keys, allow_clicks, inspect_fn

    async def process_frame(self, frame: Any) -> ReflexDecision | None:
        """Process a single live frame through isolated detection -> gate -> fast VLM -> action."""
        if not self.config.enabled or not self.cards:
            return None
        if not getattr(self.actions, "can_run_reflexes", True):
            return None
        if self._last_episode_id != frame.episode_id:
            self._last_episode_id = frame.episode_id
            self.gate.reset()
            self._rgb_history.clear()

        card = next(iter(self.cards.values()))
        rgb, rgb_bytes, w, h = _decode_rgb(frame.image)
        self._rgb_history.append(rgb)
        episode_id = str(frame.episode_id)
        lifecycle_epoch = int(getattr(self.actions, "lifecycle_epoch", 0))

        try:
            batch: DetectionBatch = await self.sandbox.detect(
                rgb_bytes,
                frame_id=int(frame.frame_id),
                episode_id=episode_id,
                width=w,
                height=h,
                monotonic_ns=time.monotonic_ns(),
                timeout_s=self.config.sandbox.frame_timeout_s,
            )
        except asyncio.CancelledError:
            return None
        except Exception as exc:
            self.store.record(
                ReflexEvent(kind="sandbox_error", monotonic_s=time.monotonic(), payload={"error": str(exc), "frame_id": int(frame.frame_id)})
            )
            if self.events is not None:
                self.events.add("reflex_error", error=str(exc), frame_id=int(frame.frame_id))
            return None

        if not batch.candidates:
            return None

        now = time.monotonic()
        by_rule: dict[str, list[TriggerCandidate]] = {}
        for cand in batch.candidates:
            by_rule.setdefault(cand.rule_name, []).append(cand)

        selected_rule: TriggerRule | None = None
        selected_cands: tuple[TriggerCandidate, ...] = ()
        for rule in card.rules:
            cands = by_rule.get(rule.name)
            if cands and self.gate.should_query(rule, cands, now=now):
                selected_rule = rule
                selected_cands = tuple(cands[: rule.max_candidates])
                break
        if selected_rule is None:
            return None

        self.gate.record_query(selected_rule.name, now=now)
        anchor_xy = batch.anchors.get(selected_rule.anchor) if selected_rule.anchor else None
        evidence: EvidenceFrame = render_reflex_evidence(
            rgb,
            selected_cands,
            frame_id=int(frame.frame_id),
            episode_id=episode_id,
            visual_mode=self.config.visual_mode,
            crop_size=self.config.crop_size,
            lead_s=self._lead_s(),
            anchor_xy=anchor_xy,
            rgb_history=tuple(self._rgb_history)[:-1],
        )
        evidence_path = self.store.write_evidence(evidence)

        allowed_keys, allow_clicks, inspect_fn = self._allowed_controls()
        sys_prompt, prompt_digest = build_reflex_prompt(
            allowed_keys=allowed_keys,
            allow_clicks=allow_clicks,
            disable_none=self.config.ablation.disable_none,
            paused_clock=getattr(self.actions, "clock_env", None) is not None,
        )
        suggestion = _format_rule_suggestion(selected_rule, selected_cands)

        infer_started = time.monotonic()
        try:
            raw_text, usage, timings, paused_s = await self.model_client.infer(
                system_prompt=sys_prompt,
                user_suggestion=suggestion,
                evidence=evidence,
                actions=self.actions,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._record_recoverable_error("model_infer", exc, frame_id=int(frame.frame_id))
            return None
        if self.config.ablation.injected_delay_s > 0.0:
            await asyncio.sleep(self.config.ablation.injected_delay_s)
        latency_s = max(0.0, time.monotonic() - infer_started - paused_s)
        self._recent_latencies.append(latency_s)

        stats = self.stats.setdefault(card.name, {"query_count": 0, "action_count": 0, "none_count": 0, "invalid_count": 0})
        stats["query_count"] += 1

        # Stale lifecycle / episode guard before executing action
        if (
            getattr(self.actions, "episode_id", episode_id) != episode_id
            or int(getattr(self.actions, "lifecycle_epoch", lifecycle_epoch)) != lifecycle_epoch
        ):
            decision = ReflexDecision(
                candidate_id=None,
                candidate_index=None,
                action=None,
                raw_output=raw_text,
                status=DecisionStatus.STALE,
                reason="lifecycle_or_episode_changed",
            )
            self.store.record(
                ReflexEvent(kind="reflex_stale_result", monotonic_s=time.monotonic(), payload={"rule": selected_rule.name, "frame_id": int(frame.frame_id)})
            )
            return decision

        decision = evaluate_reflex_decision(
            raw_text,
            selected_cands,
            allowed_keys=allowed_keys,
            allow_clicks=allow_clicks,
            action_validator=inspect_fn,
        )

        if self.events is not None:
            self.events.add(
                "reflex_response",
                rule=selected_rule.name,
                frame_id=int(frame.frame_id),
                episode_id=episode_id,
                output=raw_text,
                status=decision.status.value,
                action=_thaw_value(decision.action) if decision.action else None,
                inference_s=latency_s,
                usage=usage,
                timings=timings,
                prompt_digest=prompt_digest,
                evidence_path=evidence_path,
            )

        if decision.status == DecisionStatus.NONE:
            stats["none_count"] += 1
            self.gate.record_none(selected_rule.name, selected_cands, now=time.monotonic())
            self.state[card.name]["last_decision"] = {
                "status": "none",
                "output": "NONE",
                "action": None,
                "executed": False,
                "preview_path": evidence_path,
                "preview_transform": _thaw_value(evidence.transform),
            }
            return decision

        if decision.status == DecisionStatus.INVALID:
            stats["invalid_count"] += 1
            self.store.record(
                ReflexEvent(
                    kind="reflex_invalid_output",
                    monotonic_s=time.monotonic(),
                    payload={"rule": selected_rule.name, "raw": raw_text, "reason": decision.reason},
                )
            )
            return decision

        assert decision.action is not None and decision.candidate_index is not None
        chosen_cand = selected_cands[decision.candidate_index - 1]
        action_payload = _thaw_value(decision.action)
        try:
            receipt = await self.actions.submit(
                action_payload,
                source=f"rule:{card.name}",
                frame=frame,
                priority=50,
                expected_lifecycle_epoch=lifecycle_epoch,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._record_recoverable_error("action_submit", exc, frame_id=int(frame.frame_id))
            return None
        self._consecutive_errors = 0
        executed = receipt.get("status") == "executing"
        if executed:
            stats["action_count"] += 1
            self.gate.record_action(selected_rule.name, chosen_cand, now=time.monotonic())

        summary_rec = {
            "rule": card.name,
            "version": card.version,
            "episode_id": episode_id,
            "frame_id": int(frame.frame_id),
            "request_frame_id": int(frame.frame_id),
            "output": raw_text,
            "action": action_payload,
            "action_id": receipt.get("action_id"),
            "executed": executed,
            "status": "confirmed" if executed else str(receipt.get("status", "rejected")),
            "reason": str(receipt.get("reason", "")),
            "inference_s": latency_s,
            "hit_boxes": [list(c.box.as_tuple()) for c in selected_cands],
            "preview_path": evidence_path,
            "preview_transform": _thaw_value(evidence.transform),
            "action_completed": None,
        }
        self.state[card.name]["last_decision"] = summary_rec
        self._recent_previews.append(summary_rec)
        if len(self._recent_previews) > 12:
            self._recent_previews.pop(0)
        self._notify("reflex_receipt", **summary_rec)
        return decision

    def _record_recoverable_error(self, stage: str, exc: Exception, *, frame_id: int) -> None:
        self._consecutive_errors += 1
        msg = f"{stage}: {type(exc).__name__}: {exc}"
        self.store.record(
            ReflexEvent(
                kind="reflex_error",
                monotonic_s=time.monotonic(),
                payload={"stage": stage, "error": msg, "frame_id": frame_id, "consecutive": self._consecutive_errors},
            )
        )
        if self.events is not None:
            self.events.add("reflex_error", stage=stage, error=msg, frame_id=frame_id)
        if self._consecutive_errors >= self._max_consecutive_errors:
            raise RuntimeError(
                f"ReflexRuntime circuit breaker tripped after {self._consecutive_errors} consecutive errors: {msg}"
            ) from exc

    async def run(self) -> None:
        if self.config.enabled:
            await self.sandbox.start()
        last_frame_id = 0
        while not self._closed:
            if not self.config.enabled or not self.cards:
                await asyncio.sleep(0.08)
                continue
            try:
                frame = await self.frames.next(after=last_frame_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(0.05)
                continue
            if frame is None:
                await asyncio.sleep(0.05)
                continue
            last_frame_id = int(frame.frame_id)
            await self.process_frame(frame)

    async def wait_pending(self) -> None:
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)

    async def wait_effects(self) -> None:
        if self._effect_tasks:
            await asyncio.gather(*list(self._effect_tasks), return_exceptions=True)

    def after_episode(self, record: Mapping[str, Any]) -> dict[str, Any]:
        score = (record.get("metrics") or {}).get("score")
        restored = False
        if self.bank_enabled and isinstance(score, (int, float)) and self.cards:
            if self._best_score is None or float(score) >= self._best_score:
                self._best_score = float(score)
                self._best_cards = dict(self.cards)
                self._worse_rounds = 0
            elif self._best_cards and self.cards != self._best_cards:
                self._worse_rounds += 1
                if self._worse_rounds >= 2:
                    self.cards = dict(self._best_cards)
                    self._worse_rounds = 0
                    restored = True
                    if self.events is not None:
                        self.events.add("reflex_champion_restored", best_score=self._best_score)
        previews = list(self._recent_previews[-5:])
        self._recent_previews.clear()
        return {
            "reflex_statistics": {k: dict(v) for k, v in self.stats.items()},
            "recent_reflex_previews": previews,
            "champion_restored": restored,
        }

    def restore_best(self) -> dict[str, Any]:
        if not self._best_cards:
            return {"status": "no_champion"}
        self.cards = dict(self._best_cards)
        self.revision += 1
        return {"status": "restored", "cards": list(self.cards.keys()), "best_score": self._best_score}

    async def close(self) -> None:
        self._closed = True
        await self.wait_pending()
        await self.wait_effects()
        await self.sandbox.close()
        await self.model_client.close()
        self.status_writer.write({"status": "closed"})
