"""Declarative TriggerRule / ReflexCard compilation, spatial CandidateFilter, and legacy archive migration."""

from __future__ import annotations

import ast
import base64
import binascii
import hashlib
import io
import math
from typing import Any, Callable, Mapping, Sequence

from PIL import Image

from .contracts import (
    Box,
    CandidateFilter,
    DetectionMode,
    ImageBinding,
    ReflexCard,
    RotationMode,
    TriggerCandidate,
    TriggerRule,
)

CARD_SCHEMA_VERSION = 2
MAX_IMAGE_BASE64_CHARS = 4 * 1024 * 1024
MAX_IMAGE_PNG_BYTES = 3 * 1024 * 1024
MAX_IMAGE_DIM_PX = 2048
MAX_IMAGE_PIXELS = 2048 * 2048

_ALLOWED_TOP_KEYS = frozenset({"name", "images", "rules", "memory"})
_ALLOWED_IMAGE_KEYS = frozenset({"png_base64", "event", "moment", "view", "frame_id", "region"})
_ALLOWED_RULE_KEYS = frozenset(
    {
        "name",
        "mode",
        "target",
        "anchor",
        "roi",
        "threshold",
        "scales",
        "flip_h",
        "rotation",
        "min_motion_score",
        "diff_threshold",
        "bp_threshold",
        "min_area",
        "max_area",
        "min_width",
        "min_height",
        "max_candidates",
        "cooldown_ms",
        "candidate_gate",
        "action_prompt",
    }
)

DEPLOY_REFLEX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name": {
            "type": "string",
            "minLength": 1,
            "description": "Identifier for the reflex card (e.g. 'dodge').",
        },
        "images": {
            "type": "object",
            "description": (
                "Bind named RGB crops from your current observation or visual history. "
                "Regions use original-image pixels. Omit to retain existing bound images on update."
            ),
            "additionalProperties": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "event": {"type": "integer", "minimum": 0},
                    "moment": {"type": "integer", "minimum": 0},
                    "view": {"type": "string"},
                    "frame_id": {"type": "integer", "minimum": 0},
                    "region": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "x": {"type": "integer", "minimum": 0},
                            "y": {"type": "integer", "minimum": 0},
                            "width": {"type": "integer", "minimum": 1},
                            "height": {"type": "integer", "minimum": 1},
                        },
                        "required": ["x", "y", "width", "height"],
                    },
                },
                "required": [],
            },
        },
        "rules": {
            "type": "array",
            "minItems": 1,
            "description": "Declarative visual trigger rules evaluated in the isolated detection worker.",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "mode": {"type": "string", "enum": ["template", "motion", "appearance"]},
                    "target": {"type": "string", "minLength": 1},
                    "anchor": {"type": "string", "minLength": 1},
                    "roi": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "x": {"type": "integer", "minimum": 0},
                            "y": {"type": "integer", "minimum": 0},
                            "width": {"type": "integer", "minimum": 1},
                            "height": {"type": "integer", "minimum": 1},
                        },
                        "required": ["x", "y", "width", "height"],
                    },
                    "threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "scales": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                    },
                    "flip_h": {"type": "boolean"},
                    "rotation": {"type": "string", "enum": ["none", "rot90"]},
                    "min_motion_score": {"type": "number", "minimum": 0.0},
                    "diff_threshold": {"type": "integer", "minimum": 1, "maximum": 255},
                    "bp_threshold": {"type": "integer", "minimum": 1, "maximum": 255},
                    "min_area": {"type": "integer", "minimum": 1},
                    "max_area": {"type": "integer", "minimum": 1},
                    "min_width": {"type": "integer", "minimum": 1},
                    "min_height": {"type": "integer", "minimum": 1},
                    "max_candidates": {"type": "integer", "minimum": 1, "maximum": 32},
                    "cooldown_ms": {"type": "integer", "minimum": 0},
                    "candidate_gate": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "max_distance_px": {"type": "number", "exclusiveMinimum": 0.0},
                            "min_distance_px": {"type": "number", "minimum": 0.0},
                            "min_dx_px": {"type": "number"},
                            "max_dx_px": {"type": "number"},
                            "min_dy_px": {"type": "number"},
                            "max_dy_px": {"type": "number"},
                            "min_y_px": {"type": "number"},
                            "max_y_px": {"type": "number"},
                        },
                    },
                    "action_prompt": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Concise instruction describing what action to take when this rule fires.",
                    },
                },
                "required": ["mode", "action_prompt"],
            },
        },
        "memory": {
            "type": "string",
            "description": "Optional short summary of the reflex strategy.",
        },
    },
    "required": ["rules"],
}


def _parse_box(raw: Any, name: str) -> Box:
    if isinstance(raw, Box):
        return raw
    if isinstance(raw, Mapping):
        return Box(
            x=int(raw["x"]),
            y=int(raw["y"]),
            width=int(raw["width"]),
            height=int(raw["height"]),
        )
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return Box(x=int(raw[0]), y=int(raw[1]), width=int(raw[2]), height=int(raw[3]))
    raise ValueError(f"{name} must be a {{x,y,width,height}} mapping or 4-tuple")


def _parse_candidate_filter(raw: Mapping[str, Any] | None) -> CandidateFilter:
    if raw is None:
        return CandidateFilter()
    if isinstance(raw, CandidateFilter):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("candidate_gate must be a mapping")
    allowed = {
        "max_distance_px",
        "min_distance_px",
        "min_dx_px",
        "max_dx_px",
        "min_dy_px",
        "max_dy_px",
        "min_y_px",
        "max_y_px",
    }
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown candidate_gate fields: {sorted(unknown)}")
    return CandidateFilter(**{k: float(v) for k, v in raw.items() if v is not None})


def build_image_binding(
    name: str,
    raw_entry: Mapping[str, Any],
) -> tuple[ImageBinding, bytes]:
    """Decode and validate an image binding entry, returning (ImageBinding, png_bytes)."""
    if not isinstance(raw_entry, Mapping):
        raise ValueError(f"Image binding {name!r} must be a mapping")
    unknown_img = set(raw_entry.keys()) - _ALLOWED_IMAGE_KEYS
    if unknown_img:
        raise ValueError(f"Unknown fields in image binding {name!r}: {sorted(unknown_img)}")
    b64 = raw_entry.get("png_base64")
    if not isinstance(b64, str) or not b64.strip():
        raise ValueError(f"Image binding {name!r} missing non-empty png_base64")
    if len(b64) > MAX_IMAGE_BASE64_CHARS:
        raise ValueError(f"Image binding {name!r} base64 exceeds limit ({MAX_IMAGE_BASE64_CHARS} chars)")
    try:
        png_bytes = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Image binding {name!r} has invalid base64: {exc}") from exc
    if not png_bytes or len(png_bytes) > MAX_IMAGE_PNG_BYTES:
        raise ValueError(f"Image binding {name!r} decoded size {len(png_bytes)} exceeds limit ({MAX_IMAGE_PNG_BYTES} bytes)")
    with Image.open(io.BytesIO(png_bytes)) as img:
        width, height = img.size
        if width <= 0 or height <= 0 or width > MAX_IMAGE_DIM_PX or height > MAX_IMAGE_DIM_PX or width * height > MAX_IMAGE_PIXELS:
            raise ValueError(
                f"Image binding {name!r} dimensions {width}x{height} exceed allowed limit ({MAX_IMAGE_DIM_PX}px)"
            )
        img.verify()
    digest = hashlib.sha256(png_bytes).hexdigest()
    region = _parse_box(raw_entry["region"], f"images[{name}].region") if raw_entry.get("region") is not None else None
    binding = ImageBinding(
        name=name,
        sha256=digest,
        width=width,
        height=height,
        region=region,
        event=raw_entry.get("event"),
        moment=raw_entry.get("moment"),
        view=raw_entry.get("view"),
        asset_relpath=f"assets/{digest}.png",
    )
    return binding, png_bytes


def crop_png_to_binding_entry(
    raw_png_bytes: bytes,
    *,
    region: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared image-crop-to-binding adapter used by both VISTA and Coordinator entrypoints."""
    with Image.open(io.BytesIO(raw_png_bytes)) as source:
        rgb = source.convert("RGB")
        if region is not None:
            box = _parse_box(region, "region")
            if not box.fits_within(rgb.width, rgb.height):
                raise ValueError(f"Image binding region {box} outside source frame {rgb.size}")
            crop = rgb.crop((box.x, box.y, box.x + box.width, box.y + box.height))
            resolved_region: dict[str, int] | None = {
                "x": box.x,
                "y": box.y,
                "width": box.width,
                "height": box.height,
            }
        else:
            crop = rgb
            resolved_region = {"x": 0, "y": 0, "width": rgb.width, "height": rgb.height}
        encoded = io.BytesIO()
        crop.save(encoded, format="PNG")
    entry: dict[str, Any] = {
        "png_base64": base64.b64encode(encoded.getvalue()).decode("ascii"),
        "region": resolved_region,
    }
    if metadata:
        for key in ("event", "moment", "view", "frame_id"):
            if key in metadata and metadata[key] is not None:
                entry[key] = metadata[key]
    return entry


def compile_reflex_card(
    payload: Mapping[str, Any],
    *,
    default_name: str = "visual_program",
    version: int = 1,
    existing_images: Mapping[str, ImageBinding] | None = None,
    image_resolver: Callable[[str, Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> tuple[ReflexCard, dict[str, bytes]]:
    """Validate and construct an immutable ReflexCard from a declarative deploy_reflex payload."""
    if not isinstance(payload, Mapping):
        raise ValueError("deploy_reflex payload must be a JSON object")
    unknown_top = set(payload.keys()) - _ALLOWED_TOP_KEYS
    if unknown_top:
        raise ValueError(f"Unknown top-level fields in deploy_reflex payload: {sorted(unknown_top)}")
    card_name = str(payload.get("name") or default_name).strip()

    image_bindings: dict[str, ImageBinding] = {}
    asset_blobs: dict[str, bytes] = {}
    if "images" in payload and payload["images"] is not None:
        raw_images = payload["images"]
        if not isinstance(raw_images, Mapping):
            raise ValueError("images must be a mapping of name -> image spec")
        for key, entry in raw_images.items():
            if isinstance(entry, ImageBinding):
                image_bindings[key] = entry
            else:
                resolved_entry = entry
                if isinstance(entry, Mapping) and not entry.get("png_base64") and image_resolver is not None:
                    resolved_entry = image_resolver(str(key), entry)
                binding, blob = build_image_binding(str(key), resolved_entry)
                image_bindings[binding.name] = binding
                asset_blobs[binding.sha256] = blob
    elif existing_images is not None:
        image_bindings.update(existing_images)

    raw_rules = payload.get("rules")
    if not isinstance(raw_rules, Sequence) or isinstance(raw_rules, (str, bytes)) or not raw_rules:
        raise ValueError("deploy_reflex requires a non-empty 'rules' list")

    compiled_rules: list[TriggerRule] = []
    for idx, raw_rule in enumerate(raw_rules, 1):
        if not isinstance(raw_rule, Mapping):
            raise ValueError(f"rules[{idx - 1}] must be an object")
        unknown_rule = set(raw_rule.keys()) - _ALLOWED_RULE_KEYS
        if unknown_rule:
            raise ValueError(f"Unknown fields in rules[{idx - 1}]: {sorted(unknown_rule)}")
        if "mode" not in raw_rule:
            raise ValueError(f"rules[{idx - 1}] missing required field 'mode'")
        if "action_prompt" not in raw_rule:
            raise ValueError(f"rules[{idx - 1}] missing required field 'action_prompt'")
        rule_name = str(raw_rule.get("name") or f"rule_{idx}").strip()
        mode = DetectionMode(str(raw_rule["mode"]))
        default_thr = 0.35 if mode == DetectionMode.APPEARANCE else 0.65
        roi = _parse_box(raw_rule["roi"], f"rules[{rule_name}].roi") if raw_rule.get("roi") is not None else None
        scales_raw = raw_rule.get("scales")
        scales = (
            tuple(float(s) for s in scales_raw)
            if scales_raw is not None
            else (1.0, 0.75, 1.3, 0.6, 1.6)
        )
        compiled_rules.append(
            TriggerRule(
                name=rule_name,
                mode=mode,
                target=raw_rule.get("target"),
                anchor=raw_rule.get("anchor"),
                roi=roi,
                threshold=float(raw_rule.get("threshold", default_thr)),
                scales=scales,
                flip_h=bool(raw_rule.get("flip_h", False)),
                rotation=RotationMode(str(raw_rule.get("rotation", "none"))),
                min_motion_score=float(raw_rule.get("min_motion_score", 0.0)),
                diff_threshold=int(raw_rule.get("diff_threshold", 15)),
                bp_threshold=int(raw_rule.get("bp_threshold", 42)),
                min_area=int(raw_rule.get("min_area", 140)),
                max_area=int(raw_rule.get("max_area", 60000)),
                min_width=int(raw_rule.get("min_width", 14)),
                min_height=int(raw_rule.get("min_height", 18)),
                max_candidates=int(raw_rule.get("max_candidates", 5)),
                cooldown_ms=int(raw_rule.get("cooldown_ms", 200)),
                candidate_gate=_parse_candidate_filter(raw_rule.get("candidate_gate")),
                action_prompt=str(raw_rule["action_prompt"]),
            )
        )

    card = ReflexCard(
        schema_version=CARD_SCHEMA_VERSION,
        name=card_name,
        version=version,
        rules=tuple(compiled_rules),
        images=image_bindings,
        memory=str(payload.get("memory") or ""),
    )
    return card, asset_blobs


def apply_candidate_filter(
    candidates: Sequence[TriggerCandidate],
    gate: CandidateFilter,
    *,
    anchor_xy: tuple[float, float] | None = None,
) -> tuple[TriggerCandidate, ...]:
    """Stateless spatial gate over detected candidates."""
    kept: list[TriggerCandidate] = []
    for cand in candidates:
        if gate.min_y_px is not None and cand.center_y < gate.min_y_px:
            continue
        if gate.max_y_px is not None and cand.center_y > gate.max_y_px:
            continue
        if anchor_xy is not None:
            dx = cand.center_x - anchor_xy[0]
            dy = cand.center_y - anchor_xy[1]
            dist = math.hypot(dx, dy)
            if gate.min_distance_px is not None and dist < gate.min_distance_px:
                continue
            if gate.max_distance_px is not None and dist > gate.max_distance_px:
                continue
            if gate.min_dx_px is not None and dx < gate.min_dx_px:
                continue
            if gate.max_dx_px is not None and dx > gate.max_dx_px:
                continue
            if gate.min_dy_px is not None and dy < gate.min_dy_px:
                continue
            if gate.max_dy_px is not None and dy > gate.max_dy_px:
                continue
        kept.append(cand)
    return tuple(kept)


def migrate_legacy_card_dict(legacy_card: Mapping[str, Any]) -> tuple[ReflexCard, dict[str, bytes]]:
    """One-way read-only migrator for archived v1 Python-based cards (offline replay only).

    Extracts static literal `rules = [...]` passed to `api.run_rules(...)` using AST literal_eval
    without ever executing arbitrary Python.
    """
    source = str(legacy_card.get("trigger_py") or "")
    images = legacy_card.get("images") or {}
    tree = ast.parse(source, mode="exec")

    extracted_rules: list[dict[str, Any]] | None = None
    assigned: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                assigned[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run_rules"
            and node.args
        ):
            arg0 = node.args[0]
            if isinstance(arg0, ast.Name) and isinstance(assigned.get(arg0.id), list):
                extracted_rules = assigned[arg0.id]
                break
            try:
                val = ast.literal_eval(arg0)
                if isinstance(val, list):
                    extracted_rules = val
                    break
            except Exception:
                pass

    if not extracted_rules:
        raise ValueError(f"Legacy card {legacy_card.get('name')!r} does not contain static literal run_rules([...])")

    migrated_rules: list[dict[str, Any]] = []
    for idx, old in enumerate(extracted_rules, 1):
        if not isinstance(old, Mapping):
            continue
        raw_mode = old.get("mode")
        img_key = old.get("target") or old.get("image") or old.get("target_image") or old.get("template")
        if raw_mode is None:
            raw_mode = "motion" if (str(img_key or "").strip().lower() == "motion" and "motion" not in images) else "template"
        if str(raw_mode) not in ("template", "motion", "appearance"):
            raise ValueError(f"Unsupported legacy mode {raw_mode!r} in card {legacy_card.get('name')!r}")
        anchor_key = old.get("anchor_image") or (old.get("player") if isinstance(old.get("player"), str) else None)
        if anchor_key and anchor_key not in images:
            anchor_key = None
        if img_key and img_key not in images:
            img_key = None
        prompt = str(
            old.get("action_prompt") or old.get("prompt") or legacy_card.get("memory_40w") or "React to detected target."
        ).strip()
        cooldown_ms = (
            int(old["cooldown_ms"])
            if old.get("cooldown_ms") is not None
            else int(round(float(old.get("cooldown", 0.2)) * 1000))
        )
        migrated: dict[str, Any] = {
            "name": str(old.get("name") or f"rule_{idx}"),
            "mode": str(raw_mode),
            "action_prompt": prompt,
            "cooldown_ms": cooldown_ms,
            "max_candidates": int(old.get("max_candidates", old.get("max_k", 5))),
        }
        if img_key is not None:
            migrated["target"] = str(img_key)
        if anchor_key is not None:
            migrated["anchor"] = str(anchor_key)
        if old.get("roi") is not None:
            r = old["roi"]
            migrated["roi"] = {"x": int(r[0]), "y": int(r[1]), "width": int(r[2]), "height": int(r[3])}
        if old.get("threshold") is not None:
            migrated["threshold"] = float(old["threshold"])
        if old.get("scales") is not None:
            migrated["scales"] = [float(s) for s in old["scales"]]
        if old.get("flip_h") is not None:
            migrated["flip_h"] = bool(old["flip_h"])
        if old.get("rotate_90"):
            migrated["rotation"] = "rot90"
        if old.get("min_area") is not None:
            migrated["min_area"] = int(old["min_area"])
        if old.get("max_area") is not None:
            migrated["max_area"] = int(old["max_area"])
        if old.get("min_w") is not None:
            migrated["min_width"] = int(old["min_w"])
        if old.get("min_h") is not None:
            migrated["min_height"] = int(old["min_height"])
        if old.get("diff_thr") is not None:
            migrated["diff_threshold"] = int(old["diff_thr"])
        if old.get("bp_thr") is not None:
            migrated["bp_threshold"] = int(old["bp_thr"])
        if old.get("motion_thr") is not None and old.get("dynamics") == "moving":
            migrated["min_motion_score"] = float(old["motion_thr"])
        migrated_rules.append(migrated)

    return compile_reflex_card(
        {
            "name": str(legacy_card.get("name") or "visual_program"),
            "images": images,
            "rules": migrated_rules,
            "memory": str(legacy_card.get("memory_40w") or ""),
        },
        version=max(1, int(legacy_card.get("version", 1))),
    )
