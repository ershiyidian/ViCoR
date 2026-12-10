"""Layered immutable configuration, canonical manifest, and environment parity checks."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .contracts import (
    SandboxBackend,
    VisualMode,
    _require_finite_float,
    _require_int,
    _require_nonempty_str,
    canonical_hash,
)

PROTOCOL_VERSION = 2
PARSER_VERSION = 2
MANIFEST_SCHEMA_VERSION = 1


def _parse_bool(raw: str | bool, name: str) -> bool:
    if type(raw) is bool:
        return raw
    norm = str(raw).strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _read_env(
    environ: Mapping[str, str],
    primary: str,
    *legacy: str,
    default: str | None = None,
) -> str | None:
    if primary in environ and environ[primary].strip() != "":
        return environ[primary].strip()
    for old_key in legacy:
        if old_key in environ and environ[old_key].strip() != "":
            warnings.warn(
                f"Environment variable {old_key!r} is deprecated; use {primary!r} instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            return environ[old_key].strip()
    return default


def _pick(overrides: Mapping[str, Any], key: str, fallback: Any) -> Any:
    if key in overrides and overrides[key] is not None:
        return overrides[key]
    return fallback


@dataclass(frozen=True)
class SandboxConfig:
    backend: SandboxBackend = SandboxBackend.PROCESS
    max_frame_bytes: int = 1920 * 1080 * 3
    ipc_max_message_bytes: int = 256 * 1024
    frame_timeout_s: float = 0.045
    worker_memory_bytes: int = 1024 * 1024 * 1024
    worker_cpu_seconds: int = 3600
    worker_nofile: int = 64
    max_restarts: int = 8
    restart_backoff_s: float = 0.15
    docker_image: str = "vicor-reflex-worker:latest"
    run_dir: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend, SandboxBackend):
            object.__setattr__(self, "backend", SandboxBackend(str(self.backend)))
        _require_int(self.max_frame_bytes, "SandboxConfig.max_frame_bytes", minimum=1024)
        _require_int(self.ipc_max_message_bytes, "SandboxConfig.ipc_max_message_bytes", minimum=1024)
        object.__setattr__(self, "frame_timeout_s", _require_finite_float(self.frame_timeout_s, "SandboxConfig.frame_timeout_s", strictly_positive=True))
        _require_int(self.worker_memory_bytes, "SandboxConfig.worker_memory_bytes", minimum=64 * 1024 * 1024)
        _require_int(self.worker_cpu_seconds, "SandboxConfig.worker_cpu_seconds", minimum=1)
        _require_int(self.worker_nofile, "SandboxConfig.worker_nofile", minimum=16)
        _require_int(self.max_restarts, "SandboxConfig.max_restarts", minimum=0)
        object.__setattr__(self, "restart_backoff_s", _require_finite_float(self.restart_backoff_s, "SandboxConfig.restart_backoff_s", minimum=0.0))
        object.__setattr__(self, "docker_image", _require_nonempty_str(self.docker_image, "SandboxConfig.docker_image"))
        if self.run_dir is not None and not isinstance(self.run_dir, Path):
            object.__setattr__(self, "run_dir", Path(self.run_dir))

    def manifest_fields(self) -> dict[str, object]:
        return {
            "backend": self.backend.value,
            "max_frame_bytes": self.max_frame_bytes,
            "ipc_max_message_bytes": self.ipc_max_message_bytes,
            "frame_timeout_s": self.frame_timeout_s,
            "worker_memory_bytes": self.worker_memory_bytes,
            "worker_cpu_seconds": self.worker_cpu_seconds,
            "worker_nofile": self.worker_nofile,
            "docker_image": self.docker_image if self.backend == SandboxBackend.DOCKER else None,
        }


@dataclass(frozen=True)
class AblationConfig:
    adaptive_lead: bool = True
    disable_none: bool = False
    pause_ttft: bool = False
    injected_delay_s: float = 0.0
    fallback_hint: bool = False
    api_slot_dir: Path | None = None
    api_slot_limit: int = 5

    def __post_init__(self) -> None:
        for bname in ("adaptive_lead", "disable_none", "pause_ttft", "fallback_hint"):
            if type(getattr(self, bname)) is not bool:
                raise TypeError(f"AblationConfig.{bname} must be a bool")
        object.__setattr__(self, "injected_delay_s", _require_finite_float(self.injected_delay_s, "AblationConfig.injected_delay_s", minimum=0.0))
        if self.api_slot_dir is not None and not isinstance(self.api_slot_dir, Path):
            object.__setattr__(self, "api_slot_dir", Path(self.api_slot_dir))
        _require_int(self.api_slot_limit, "AblationConfig.api_slot_limit", minimum=1)

    def manifest_fields(self) -> dict[str, object]:
        return {
            "adaptive_lead": self.adaptive_lead,
            "disable_none": self.disable_none,
            "pause_ttft": self.pause_ttft,
            "injected_delay_s": self.injected_delay_s,
            "fallback_hint": self.fallback_hint,
            "api_slot_limit": self.api_slot_limit,
        }


@dataclass(frozen=True)
class ReflexConfig:
    enabled: bool = True
    mode: str = "full"
    endpoint: str = "http://127.0.0.1:8189/v1/chat/completions"
    model: str = "default"
    visual_mode: VisualMode = VisualMode.TRAIL_TTC
    crop_size: int = 168
    reasoning_effort: str = "none"
    service_tier: str | None = None
    http_read_timeout_s: float = 30.0
    default_lead_s: float = 0.20
    bank_enabled: bool = True
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("ReflexConfig.enabled must be a bool")
        if self.mode not in ("full", "pure-python", "pure-vlm", "no-bank"):
            raise ValueError(f"Unsupported ReflexConfig.mode: {self.mode!r}")
        object.__setattr__(self, "endpoint", _require_nonempty_str(self.endpoint, "ReflexConfig.endpoint"))
        object.__setattr__(self, "model", _require_nonempty_str(self.model, "ReflexConfig.model"))
        if not isinstance(self.visual_mode, VisualMode):
            object.__setattr__(self, "visual_mode", VisualMode(str(self.visual_mode)))
        _require_int(self.crop_size, "ReflexConfig.crop_size", minimum=32, maximum=1024)
        object.__setattr__(self, "reasoning_effort", _require_nonempty_str(self.reasoning_effort, "ReflexConfig.reasoning_effort"))
        if self.service_tier is not None:
            tier = self.service_tier.strip()
            object.__setattr__(self, "service_tier", tier or None)
        object.__setattr__(self, "http_read_timeout_s", _require_finite_float(self.http_read_timeout_s, "ReflexConfig.http_read_timeout_s", strictly_positive=True))
        object.__setattr__(self, "default_lead_s", _require_finite_float(self.default_lead_s, "ReflexConfig.default_lead_s", minimum=0.0))
        if type(self.bank_enabled) is not bool:
            raise TypeError("ReflexConfig.bank_enabled must be a bool")
        if not isinstance(self.sandbox, SandboxConfig):
            raise TypeError("ReflexConfig.sandbox must be a SandboxConfig")
        if not isinstance(self.ablation, AblationConfig):
            raise TypeError("ReflexConfig.ablation must be an AblationConfig")

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str],
        *,
        endpoint: str | None = None,
        model: str | None = None,
        mode: str = "full",
        cli_overrides: Mapping[str, Any] | None = None,
    ) -> ReflexConfig:
        overrides = dict(cli_overrides or {})
        resolved_mode = str(overrides.get("mode", mode))
        enabled = resolved_mode != "pure-vlm"
        if "enabled" in overrides:
            enabled = _parse_bool(overrides["enabled"], "enabled")

        resolved_endpoint = (
            _pick(
                overrides,
                "endpoint",
                endpoint or _read_env(environ, "VICOR_REFLEX_ENDPOINT") or "http://127.0.0.1:8189/v1/chat/completions",
            )
        )
        resolved_model = (
            _pick(overrides, "model", model or _read_env(environ, "VICOR_REFLEX_MODEL") or "default")
        )
        visual_mode_raw = _pick(
            overrides,
            "visual_mode",
            _read_env(environ, "VICOR_REFLEX_VISUAL_MODE", "VICOR_VIS_MODE", default="trail_ttc"),
        )
        crop_size_raw = _pick(
            overrides,
            "crop_size",
            _read_env(environ, "VICOR_REFLEX_CROP_SIZE", default="168"),
        )
        effort_raw = _pick(
            overrides,
            "reasoning_effort",
            _read_env(environ, "VICOR_REFLEX_REASONING_EFFORT", "REFLEX_REASONING_EFFORT", default="none"),
        )
        tier_raw = overrides.get("service_tier")
        if tier_raw is None:
            tier_raw = _read_env(environ, "VICOR_REFLEX_SERVICE_TIER", "REFLEX_SERVICE_TIER")
        http_timeout_raw = _pick(
            overrides,
            "http_read_timeout_s",
            _read_env(environ, "VICOR_REFLEX_HTTP_READ_TIMEOUT_S", "REFLEX_HTTP_READ_TIMEOUT", default="30.0"),
        )
        lead_raw = _pick(
            overrides,
            "default_lead_s",
            _read_env(environ, "VICOR_REFLEX_DEFAULT_LEAD_S", default="0.20"),
        )

        backend_raw = _pick(
            overrides,
            "sandbox_backend",
            _read_env(environ, "VICOR_REFLEX_SANDBOX_BACKEND", default="process"),
        )
        frame_timeout_raw = _pick(
            overrides,
            "frame_timeout_s",
            _read_env(environ, "VICOR_REFLEX_SANDBOX_FRAME_TIMEOUT_S", default="0.045"),
        )
        max_frame_bytes_raw = _pick(
            overrides,
            "max_frame_bytes",
            _read_env(environ, "VICOR_REFLEX_SANDBOX_MAX_FRAME_BYTES", default=str(1920 * 1080 * 3)),
        )
        worker_mem_raw = _pick(
            overrides,
            "worker_memory_bytes",
            _read_env(environ, "VICOR_REFLEX_SANDBOX_MEMORY_BYTES", default=str(1024 * 1024 * 1024)),
        )
        worker_cpu_raw = _pick(
            overrides,
            "worker_cpu_seconds",
            _read_env(environ, "VICOR_REFLEX_SANDBOX_CPU_SECONDS", default="3600"),
        )
        worker_nofile_raw = _pick(
            overrides,
            "worker_nofile",
            _read_env(environ, "VICOR_REFLEX_SANDBOX_NOFILE", default="64"),
        )
        docker_image = _pick(
            overrides,
            "docker_image",
            _read_env(environ, "VICOR_REFLEX_SANDBOX_DOCKER_IMAGE", default="vicor-reflex-worker:latest"),
        )
        run_dir_raw = _pick(overrides, "sandbox_run_dir", _read_env(environ, "VICOR_REFLEX_SANDBOX_RUN_DIR"))

        sandbox = SandboxConfig(
            backend=SandboxBackend(str(backend_raw)),
            max_frame_bytes=int(max_frame_bytes_raw),
            frame_timeout_s=float(frame_timeout_raw),
            worker_memory_bytes=int(worker_mem_raw),
            worker_cpu_seconds=int(worker_cpu_raw),
            worker_nofile=int(worker_nofile_raw),
            docker_image=str(docker_image),
            run_dir=Path(run_dir_raw) if run_dir_raw else None,
        )

        adaptive_lead_raw = overrides.get("adaptive_lead")
        if adaptive_lead_raw is None:
            adaptive_lead_raw = _read_env(
                environ, "VICOR_REFLEX_ABLATION_ADAPTIVE_LEAD", "VICOR_ADAPTIVE_LEAD", default="true"
            )
        disable_none_raw = overrides.get("disable_none")
        if disable_none_raw is None:
            disable_none_raw = _read_env(
                environ, "VICOR_REFLEX_ABLATION_DISABLE_NONE", "VICOR_DISABLE_NONE", default="false"
            )
        pause_ttft_raw = overrides.get("pause_ttft")
        if pause_ttft_raw is None:
            pause_ttft_raw = _read_env(
                environ, "VICOR_REFLEX_ABLATION_PAUSE_TTFT", "REFLEX_PAUSE_TTFT", "PAUSE_TTFT", default="false"
            )
        injected_delay_raw = overrides.get("injected_delay_s")
        if injected_delay_raw is None:
            injected_delay_raw = _read_env(
                environ, "VICOR_REFLEX_ABLATION_INJECTED_DELAY_S", "VICOR_INJECT_REFLEX_DELAY_S", default="0.0"
            )
        fallback_hint_raw = overrides.get("fallback_hint")
        if fallback_hint_raw is None:
            fallback_hint_raw = _read_env(
                environ, "VICOR_REFLEX_ABLATION_FALLBACK_HINT", "VICOR_REFLEX_FALLBACK_HINT", default="false"
            )
        slot_dir_raw = overrides.get("api_slot_dir")
        if slot_dir_raw is None:
            slot_dir_raw = _read_env(environ, "VICOR_REFLEX_ABLATION_API_SLOT_DIR", "API_SLOT_DIR")
        slot_limit_raw = overrides.get("api_slot_limit")
        if slot_limit_raw is None:
            slot_limit_raw = _read_env(environ, "VICOR_REFLEX_ABLATION_API_SLOT_LIMIT", "API_SLOT_LIMIT", default="5")

        ablation = AblationConfig(
            adaptive_lead=_parse_bool(adaptive_lead_raw, "adaptive_lead"),
            disable_none=_parse_bool(disable_none_raw, "disable_none"),
            pause_ttft=_parse_bool(pause_ttft_raw, "pause_ttft"),
            injected_delay_s=float(injected_delay_raw),
            fallback_hint=_parse_bool(fallback_hint_raw, "fallback_hint"),
            api_slot_dir=Path(slot_dir_raw) if slot_dir_raw else None,
            api_slot_limit=int(slot_limit_raw),
        )

        bank_enabled = bool(overrides.get("bank_enabled", resolved_mode not in ("no-bank", "pure-vlm")))
        return cls(
            enabled=enabled,
            mode=resolved_mode,
            endpoint=str(resolved_endpoint),
            model=str(resolved_model),
            visual_mode=VisualMode(str(visual_mode_raw)),
            crop_size=int(crop_size_raw),
            reasoning_effort=str(effort_raw),
            service_tier=str(tier_raw) if tier_raw else None,
            http_read_timeout_s=float(http_timeout_raw),
            default_lead_s=float(lead_raw),
            bank_enabled=bank_enabled,
            sandbox=sandbox,
            ablation=ablation,
        )

    def manifest(self, *, card_digest: str | None = None, prompt_digest: str | None = None) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "parser_version": PARSER_VERSION,
            "enabled": self.enabled,
            "mode": self.mode,
            "model": self.model,
            "visual_mode": self.visual_mode.value,
            "crop_size": self.crop_size,
            "reasoning_effort": self.reasoning_effort,
            "service_tier": self.service_tier,
            "http_read_timeout_s": self.http_read_timeout_s,
            "default_lead_s": self.default_lead_s,
            "bank_enabled": self.bank_enabled,
            "sandbox": self.sandbox.manifest_fields(),
            "ablation": self.ablation.manifest_fields(),
            "card_digest": card_digest,
            "prompt_digest": prompt_digest,
        }
        payload["identity"] = canonical_hash({k: v for k, v in payload.items() if k != "identity"})
        return payload

    @property
    def identity(self) -> str:
        return str(self.manifest()["identity"])

    def matched_environment(
        self,
        other: ReflexConfig,
        *,
        exempt_fields: Iterable[str] = (),
    ) -> bool:
        """Compare two configs for experimental parity, exempting only explicitly declared variables."""
        exempt = set(exempt_fields)
        left = self.manifest()
        right = other.manifest()
        left.pop("identity", None)
        right.pop("identity", None)

        def _strip(obj: dict[str, Any], prefix: str = "") -> dict[str, Any]:
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                path = f"{prefix}.{k}" if prefix else k
                if path in exempt:
                    continue
                if isinstance(v, dict):
                    cleaned[k] = _strip(v, path)
                else:
                    cleaned[k] = v
            return cleaned

        return _strip(left) == _strip(right)
