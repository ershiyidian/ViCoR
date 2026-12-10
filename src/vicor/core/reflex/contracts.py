"""Frozen domain value objects, enums, canonical hashing, and minimal Protocols for ViCoR reflex."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable


def _require_int(value: object, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int (got {type(value).__name__})")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {value})")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum} (got {value})")
    return value


def _require_finite_float(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number (got {type(value).__name__})")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r})")
    if strictly_positive and fval <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {fval})")
    if minimum is not None and fval < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {fval})")
    if maximum is not None and fval > maximum:
        raise ValueError(f"{name} must be <= {maximum} (got {fval})")
    return fval


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_value(v) for v in value)
    return value


def _thaw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _thaw_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_thaw_value(v) for v in value]
    if isinstance(value, (frozenset, set)):
        return sorted(_thaw_value(v) for v in value)
    if isinstance(value, StrEnum):
        return str(value)
    return value


def canonical_json(value: Mapping[str, object]) -> str:
    """Serialize a mapping deterministically for hashing and manifests."""
    return json.dumps(_thaw_value(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def canonical_hash(value: Mapping[str, object]) -> str:
    """Return SHA-256 hex digest of a canonicalized JSON mapping."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class DetectionMode(StrEnum):
    TEMPLATE = "template"
    MOTION = "motion"
    APPEARANCE = "appearance"


class RotationMode(StrEnum):
    NONE = "none"
    ROT90 = "rot90"


class VisualMode(StrEnum):
    TRAIL_TTC = "trail_ttc"
    GHOSTING = "ghosting"
    RAW = "raw"


class SandboxBackend(StrEnum):
    PROCESS = "process"
    DOCKER = "docker"


class DecisionStatus(StrEnum):
    MATCHED = "matched"
    NONE = "none"
    INVALID = "invalid"
    STALE = "stale"


class EvidenceKind(StrEnum):
    CURRENT = "current"
    DERIVED = "derived"


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        _require_int(self.x, "Box.x", minimum=0)
        _require_int(self.y, "Box.y", minimum=0)
        _require_int(self.width, "Box.width", minimum=1)
        _require_int(self.height, "Box.height", minimum=1)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    def fits_within(self, frame_width: int, frame_height: int) -> bool:
        return (
            0 <= self.x
            and 0 <= self.y
            and self.x + self.width <= frame_width
            and self.y + self.height <= frame_height
        )


@dataclass(frozen=True)
class ImageBinding:
    name: str
    sha256: str
    width: int
    height: int
    region: Box | None = None
    event: int | None = None
    moment: int | None = None
    view: str | None = None
    asset_relpath: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str(self.name, "ImageBinding.name")
        digest = _require_nonempty_str(self.sha256, "ImageBinding.sha256")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("ImageBinding.sha256 must be a 64-char lowercase hex SHA-256 digest")
        _require_int(self.width, "ImageBinding.width", minimum=1)
        _require_int(self.height, "ImageBinding.height", minimum=1)
        if self.region is not None and not isinstance(self.region, Box):
            raise TypeError("ImageBinding.region must be a Box or None")
        if self.event is not None:
            _require_int(self.event, "ImageBinding.event", minimum=0)
        if self.moment is not None:
            _require_int(self.moment, "ImageBinding.moment", minimum=0)
        if self.view is not None:
            _require_nonempty_str(self.view, "ImageBinding.view")

    def to_manifest_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "name": self.name,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "asset_relpath": self.asset_relpath,
        }
        if self.region is not None:
            out["region"] = self.region.to_dict()
        if self.event is not None:
            out["event"] = self.event
        if self.moment is not None:
            out["moment"] = self.moment
        if self.view is not None:
            out["view"] = self.view
        return out


@dataclass(frozen=True)
class CandidateFilter:
    """Stateless per-frame spatial filter relative to anchor or frame coordinates."""

    max_distance_px: float | None = None
    min_distance_px: float | None = None
    min_dx_px: float | None = None
    max_dx_px: float | None = None
    min_dy_px: float | None = None
    max_dy_px: float | None = None
    min_y_px: float | None = None
    max_y_px: float | None = None

    def __post_init__(self) -> None:
        for fname in (
            "max_distance_px",
            "min_distance_px",
            "min_dx_px",
            "max_dx_px",
            "min_dy_px",
            "max_dy_px",
            "min_y_px",
            "max_y_px",
        ):
            val = getattr(self, fname)
            if val is not None:
                fval = _require_finite_float(val, f"CandidateFilter.{fname}")
                object.__setattr__(self, fname, fval)
        if self.min_distance_px is not None and self.min_distance_px < 0.0:
            raise ValueError("CandidateFilter.min_distance_px must be >= 0")
        if self.max_distance_px is not None and self.max_distance_px <= 0.0:
            raise ValueError("CandidateFilter.max_distance_px must be > 0")
        if (
            self.min_distance_px is not None
            and self.max_distance_px is not None
            and self.min_distance_px > self.max_distance_px
        ):
            raise ValueError("CandidateFilter.min_distance_px cannot exceed max_distance_px")
        if self.min_dx_px is not None and self.max_dx_px is not None and self.min_dx_px > self.max_dx_px:
            raise ValueError("CandidateFilter.min_dx_px cannot exceed max_dx_px")
        if self.min_dy_px is not None and self.max_dy_px is not None and self.min_dy_px > self.max_dy_px:
            raise ValueError("CandidateFilter.min_dy_px cannot exceed max_dy_px")
        if self.min_y_px is not None and self.max_y_px is not None and self.min_y_px > self.max_y_px:
            raise ValueError("CandidateFilter.min_y_px cannot exceed max_y_px")

    def to_dict(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for fname in (
            "max_distance_px",
            "min_distance_px",
            "min_dx_px",
            "max_dx_px",
            "min_dy_px",
            "max_dy_px",
            "min_y_px",
            "max_y_px",
        ):
            val = getattr(self, fname)
            if val is not None:
                out[fname] = val
        return out


@dataclass(frozen=True)
class TriggerRule:
    name: str
    mode: DetectionMode
    target: str | None = None
    anchor: str | None = None
    roi: Box | None = None
    threshold: float = 0.65
    scales: tuple[float, ...] = (1.0, 0.75, 1.3, 0.6, 1.6)
    flip_h: bool = False
    rotation: RotationMode = RotationMode.NONE
    min_motion_score: float = 0.0
    diff_threshold: int = 15
    bp_threshold: int = 42
    min_area: int = 140
    max_area: int = 60000
    min_width: int = 14
    min_height: int = 18
    max_candidates: int = 5
    cooldown_ms: int = 200
    candidate_gate: CandidateFilter = field(default_factory=CandidateFilter)
    action_prompt: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_nonempty_str(self.name, "TriggerRule.name"))
        if not isinstance(self.mode, DetectionMode):
            object.__setattr__(self, "mode", DetectionMode(str(self.mode)))
        if not isinstance(self.rotation, RotationMode):
            object.__setattr__(self, "rotation", RotationMode(str(self.rotation)))
        if self.target is not None:
            object.__setattr__(self, "target", _require_nonempty_str(self.target, "TriggerRule.target"))
        if self.anchor is not None:
            object.__setattr__(self, "anchor", _require_nonempty_str(self.anchor, "TriggerRule.anchor"))
        if self.mode in (DetectionMode.TEMPLATE, DetectionMode.APPEARANCE) and self.target is None:
            raise ValueError(f"TriggerRule(mode={self.mode.value!r}) requires a non-empty target image key")
        if self.roi is not None and not isinstance(self.roi, Box):
            raise TypeError("TriggerRule.roi must be a Box or None")
        object.__setattr__(self, "threshold", _require_finite_float(self.threshold, "TriggerRule.threshold", minimum=0.0, maximum=1.0))
        scales_tuple = tuple(_require_finite_float(s, "TriggerRule.scales[]", strictly_positive=True) for s in self.scales)
        if not scales_tuple:
            raise ValueError("TriggerRule.scales must be non-empty")
        object.__setattr__(self, "scales", scales_tuple)
        if type(self.flip_h) is not bool:
            raise TypeError("TriggerRule.flip_h must be a bool")
        object.__setattr__(self, "min_motion_score", _require_finite_float(self.min_motion_score, "TriggerRule.min_motion_score", minimum=0.0))
        _require_int(self.diff_threshold, "TriggerRule.diff_threshold", minimum=1, maximum=255)
        _require_int(self.bp_threshold, "TriggerRule.bp_threshold", minimum=1, maximum=255)
        _require_int(self.min_area, "TriggerRule.min_area", minimum=1)
        _require_int(self.max_area, "TriggerRule.max_area", minimum=self.min_area)
        _require_int(self.min_width, "TriggerRule.min_width", minimum=1)
        _require_int(self.min_height, "TriggerRule.min_height", minimum=1)
        _require_int(self.max_candidates, "TriggerRule.max_candidates", minimum=1, maximum=32)
        _require_int(self.cooldown_ms, "TriggerRule.cooldown_ms", minimum=0)
        if not isinstance(self.candidate_gate, CandidateFilter):
            raise TypeError("TriggerRule.candidate_gate must be a CandidateFilter")
        object.__setattr__(self, "action_prompt", _require_nonempty_str(self.action_prompt, "TriggerRule.action_prompt"))

    @property
    def cooldown_s(self) -> float:
        return self.cooldown_ms / 1000.0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "target": self.target,
            "anchor": self.anchor,
            "roi": self.roi.to_dict() if self.roi is not None else None,
            "threshold": self.threshold,
            "scales": list(self.scales),
            "flip_h": self.flip_h,
            "rotation": self.rotation.value,
            "min_motion_score": self.min_motion_score,
            "diff_threshold": self.diff_threshold,
            "bp_threshold": self.bp_threshold,
            "min_area": self.min_area,
            "max_area": self.max_area,
            "min_width": self.min_width,
            "min_height": self.min_height,
            "max_candidates": self.max_candidates,
            "cooldown_ms": self.cooldown_ms,
            "candidate_gate": self.candidate_gate.to_dict(),
            "action_prompt": self.action_prompt,
        }


@dataclass(frozen=True)
class ReflexCard:
    schema_version: int
    name: str
    version: int
    rules: tuple[TriggerRule, ...]
    images: Mapping[str, ImageBinding]
    memory: str = ""
    source_digest: str = ""

    def __post_init__(self) -> None:
        _require_int(self.schema_version, "ReflexCard.schema_version", minimum=1)
        object.__setattr__(self, "name", _require_nonempty_str(self.name, "ReflexCard.name"))
        _require_int(self.version, "ReflexCard.version", minimum=1)
        rules_tuple = tuple(self.rules)
        if not rules_tuple:
            raise ValueError("ReflexCard.rules must contain at least one TriggerRule")
        seen_names: set[str] = set()
        for rule in rules_tuple:
            if not isinstance(rule, TriggerRule):
                raise TypeError("ReflexCard.rules entries must be TriggerRule instances")
            if rule.name in seen_names:
                raise ValueError(f"Duplicate TriggerRule name in ReflexCard: {rule.name!r}")
            seen_names.add(rule.name)
        object.__setattr__(self, "rules", rules_tuple)

        frozen_images: dict[str, ImageBinding] = {}
        for key, binding in self.images.items():
            k = _require_nonempty_str(key, "ReflexCard.images key")
            if not isinstance(binding, ImageBinding):
                raise TypeError(f"ReflexCard.images[{k!r}] must be an ImageBinding")
            if binding.name != k:
                raise ValueError(f"ReflexCard.images key {k!r} does not match binding.name {binding.name!r}")
            frozen_images[k] = binding
        object.__setattr__(self, "images", MappingProxyType(frozen_images))

        for rule in rules_tuple:
            if rule.target is not None and rule.target not in frozen_images:
                raise ValueError(f"TriggerRule {rule.name!r} references missing target image {rule.target!r}")
            if rule.anchor is not None and rule.anchor not in frozen_images:
                raise ValueError(f"TriggerRule {rule.name!r} references missing anchor image {rule.anchor!r}")

        if not isinstance(self.memory, str):
            raise TypeError("ReflexCard.memory must be a str")
        object.__setattr__(self, "memory", self.memory.strip())

        computed = canonical_hash(self._digest_payload())
        if self.source_digest:
            if self.source_digest != computed:
                raise ValueError("ReflexCard.source_digest does not match canonical card content")
        else:
            object.__setattr__(self, "source_digest", computed)

    def _digest_payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "rules": [r.to_dict() for r in self.rules],
            "images": {k: v.to_manifest_dict() for k, v in sorted(self.images.items())},
            "memory": self.memory,
        }

    def manifest(self) -> dict[str, object]:
        return {
            **self._digest_payload(),
            "version": self.version,
            "source_digest": self.source_digest,
        }


@dataclass(frozen=True)
class TriggerCandidate:
    rule_name: str
    frame_id: int
    box: Box
    score: float
    center_x: float
    center_y: float
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    ttc_s: float | None = None
    motion_score: float = 0.0
    track_id: int = -1
    candidate_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_name", _require_nonempty_str(self.rule_name, "TriggerCandidate.rule_name"))
        _require_int(self.frame_id, "TriggerCandidate.frame_id", minimum=0)
        if not isinstance(self.box, Box):
            raise TypeError("TriggerCandidate.box must be a Box")
        object.__setattr__(self, "score", _require_finite_float(self.score, "TriggerCandidate.score", minimum=0.0))
        object.__setattr__(self, "center_x", _require_finite_float(self.center_x, "TriggerCandidate.center_x"))
        object.__setattr__(self, "center_y", _require_finite_float(self.center_y, "TriggerCandidate.center_y"))
        object.__setattr__(self, "velocity_x", _require_finite_float(self.velocity_x, "TriggerCandidate.velocity_x"))
        object.__setattr__(self, "velocity_y", _require_finite_float(self.velocity_y, "TriggerCandidate.velocity_y"))
        if self.ttc_s is not None:
            object.__setattr__(self, "ttc_s", _require_finite_float(self.ttc_s, "TriggerCandidate.ttc_s", minimum=0.0))
        object.__setattr__(self, "motion_score", _require_finite_float(self.motion_score, "TriggerCandidate.motion_score", minimum=0.0))
        _require_int(self.track_id, "TriggerCandidate.track_id")
        if not self.candidate_id:
            cid = f"{self.rule_name}:{self.frame_id}:{self.box.x},{self.box.y},{self.box.width},{self.box.height}"
            object.__setattr__(self, "candidate_id", cid)

    def to_dict(self) -> dict[str, object]:
        return {
            "rule": self.rule_name,
            "frame_id": self.frame_id,
            "box": [self.box.x, self.box.y, self.box.width, self.box.height],
            "score": round(self.score, 4),
            "cx": round(self.center_x, 2),
            "cy": round(self.center_y, 2),
            "vx": round(self.velocity_x, 2),
            "vy": round(self.velocity_y, 2),
            "ttc_s": None if self.ttc_s is None else round(self.ttc_s, 4),
            "motion_score": round(self.motion_score, 3),
            "track_id": self.track_id,
            "candidate_id": self.candidate_id,
        }


@dataclass(frozen=True)
class EvidenceFrame:
    frame_id: int
    episode_id: str
    kind: EvidenceKind
    mime_type: str
    width: int
    height: int
    data: bytes
    source_frame_id: int
    derived_from: tuple[str, ...] = ()
    transform: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _require_int(self.frame_id, "EvidenceFrame.frame_id", minimum=0)
        object.__setattr__(self, "episode_id", _require_nonempty_str(self.episode_id, "EvidenceFrame.episode_id"))
        if not isinstance(self.kind, EvidenceKind):
            object.__setattr__(self, "kind", EvidenceKind(str(self.kind)))
        object.__setattr__(self, "mime_type", _require_nonempty_str(self.mime_type, "EvidenceFrame.mime_type"))
        _require_int(self.width, "EvidenceFrame.width", minimum=1)
        _require_int(self.height, "EvidenceFrame.height", minimum=1)
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError("EvidenceFrame.data must be non-empty immutable bytes")
        _require_int(self.source_frame_id, "EvidenceFrame.source_frame_id", minimum=0)
        derived = tuple(_require_nonempty_str(d, "EvidenceFrame.derived_from[]") for d in self.derived_from)
        if self.kind == EvidenceKind.DERIVED and not derived:
            raise ValueError("Derived EvidenceFrame must specify non-empty derived_from provenance")
        if self.kind == EvidenceKind.CURRENT and derived:
            raise ValueError("Current EvidenceFrame must not declare derived_from")
        object.__setattr__(self, "derived_from", derived)
        object.__setattr__(self, "transform", _freeze_value(dict(self.transform)))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True)
class ParsedReflexOutput:
    candidate_index: int | None
    action: Mapping[str, object] | None
    is_none: bool

    def __post_init__(self) -> None:
        if type(self.is_none) is not bool:
            raise TypeError("ParsedReflexOutput.is_none must be a bool")
        if self.is_none:
            if self.candidate_index is not None or self.action is not None:
                raise ValueError("NONE ParsedReflexOutput cannot carry candidate_index or action")
        else:
            if self.candidate_index is not None:
                _require_int(self.candidate_index, "ParsedReflexOutput.candidate_index", minimum=1)
            if self.action is not None:
                object.__setattr__(self, "action", _freeze_value(dict(self.action)))


@dataclass(frozen=True)
class ReflexDecision:
    candidate_id: str | None
    candidate_index: int | None
    action: Mapping[str, object] | None
    raw_output: str
    status: DecisionStatus
    parser_version: int = 2
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.status, DecisionStatus):
            object.__setattr__(self, "status", DecisionStatus(str(self.status)))
        _require_int(self.parser_version, "ReflexDecision.parser_version", minimum=1)
        if self.candidate_index is not None:
            _require_int(self.candidate_index, "ReflexDecision.candidate_index", minimum=1)
        if self.action is not None:
            object.__setattr__(self, "action", _freeze_value(dict(self.action)))
        if self.status == DecisionStatus.MATCHED and (self.action is None or self.candidate_index is None):
            raise ValueError("MATCHED ReflexDecision requires both candidate_index and action")


@dataclass(frozen=True)
class FrameDescriptor:
    frame_id: int
    episode_id: str
    width: int
    height: int
    stride: int
    pixel_format: str
    slot: int
    generation: int
    monotonic_ns: int

    def __post_init__(self) -> None:
        _require_int(self.frame_id, "FrameDescriptor.frame_id", minimum=0)
        object.__setattr__(self, "episode_id", _require_nonempty_str(self.episode_id, "FrameDescriptor.episode_id"))
        _require_int(self.width, "FrameDescriptor.width", minimum=1)
        _require_int(self.height, "FrameDescriptor.height", minimum=1)
        _require_int(self.stride, "FrameDescriptor.stride", minimum=self.width * 3)
        if self.pixel_format != "RGB8":
            raise ValueError(f"Unsupported pixel_format: {self.pixel_format!r}")
        _require_int(self.slot, "FrameDescriptor.slot", minimum=0, maximum=1)
        _require_int(self.generation, "FrameDescriptor.generation", minimum=0)
        _require_int(self.monotonic_ns, "FrameDescriptor.monotonic_ns", minimum=0)


@dataclass(frozen=True)
class DetectionBatch:
    frame_id: int
    generation: int
    candidates: tuple[TriggerCandidate, ...]
    anchors: Mapping[str, tuple[float, float]] = field(default_factory=lambda: MappingProxyType({}))
    elapsed_ms: float = 0.0

    def __post_init__(self) -> None:
        _require_int(self.frame_id, "DetectionBatch.frame_id", minimum=0)
        _require_int(self.generation, "DetectionBatch.generation", minimum=0)
        object.__setattr__(self, "candidates", tuple(self.candidates))
        frozen_anchors = {
            str(k): (
                _require_finite_float(v[0], f"anchors[{k}][0]"),
                _require_finite_float(v[1], f"anchors[{k}][1]"),
            )
            for k, v in self.anchors.items()
        }
        object.__setattr__(self, "anchors", MappingProxyType(frozen_anchors))
        object.__setattr__(self, "elapsed_ms", _require_finite_float(self.elapsed_ms, "DetectionBatch.elapsed_ms", minimum=0.0))


@dataclass(frozen=True)
class ReflexEvent:
    kind: str
    monotonic_s: float
    payload: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _require_nonempty_str(self.kind, "ReflexEvent.kind"))
        object.__setattr__(self, "monotonic_s", _require_finite_float(self.monotonic_s, "ReflexEvent.monotonic_s", minimum=0.0))
        object.__setattr__(self, "payload", _freeze_value(dict(self.payload)))

    def to_dict(self) -> dict[str, object]:
        return {"event": self.kind, "monotonic": self.monotonic_s, **_thaw_value(self.payload)}


@runtime_checkable
class FrameSource(Protocol):
    @property
    def latest(self) -> Any: ...
    @property
    def episode_id(self) -> str: ...
    async def next(self, *, after: int | None = None, captured_after: float | None = None) -> Any: ...


@runtime_checkable
class ActionSink(Protocol):
    @property
    def can_run_reflexes(self) -> bool: ...
    @property
    def episode_id(self) -> str | None: ...
    @property
    def lifecycle_epoch(self) -> int: ...
    async def submit(self, action: dict[str, Any] | None, *, source: str, frame: Any, **kwargs: Any) -> dict[str, Any]: ...


@runtime_checkable
class RuleSandbox(Protocol):
    async def start(self) -> None: ...
    async def load_card(self, card: ReflexCard, asset_dir: str) -> None: ...
    async def detect(
        self,
        rgb_bytes: bytes,
        *,
        frame_id: int,
        episode_id: str,
        width: int,
        height: int,
        monotonic_ns: int,
        timeout_s: float,
    ) -> DetectionBatch: ...
    async def close(self) -> None: ...


@runtime_checkable
class ReflexModelClient(Protocol):
    async def infer(
        self,
        *,
        system_prompt: str,
        user_suggestion: str,
        evidence: EvidenceFrame,
        actions: Any,
    ) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None, float]: ...
    async def close(self) -> None: ...


@runtime_checkable
class ReflexArtifactStore(Protocol):
    def write_manifest(self, manifest: Mapping[str, object]) -> None: ...
    def record(self, event: ReflexEvent) -> None: ...
    def write_evidence(self, evidence: EvidenceFrame) -> str: ...
