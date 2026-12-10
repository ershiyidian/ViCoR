"""ViCoR declarative visual reflex package.

Uses PEP 562 lazy exports so lightweight worker subprocesses/containers
(e.g. ``python3 -m vicor.core.reflex.worker`` inside ``--network=none`` Docker)
never eagerly import host-only or HTTP client modules such as ``decision.py``.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AblationConfig": (".config", "AblationConfig"),
    "ReflexConfig": (".config", "ReflexConfig"),
    "SandboxConfig": (".config", "SandboxConfig"),
    "Box": (".contracts", "Box"),
    "CandidateFilter": (".contracts", "CandidateFilter"),
    "DecisionStatus": (".contracts", "DecisionStatus"),
    "DetectionBatch": (".contracts", "DetectionBatch"),
    "DetectionMode": (".contracts", "DetectionMode"),
    "EvidenceFrame": (".contracts", "EvidenceFrame"),
    "EvidenceKind": (".contracts", "EvidenceKind"),
    "FrameDescriptor": (".contracts", "FrameDescriptor"),
    "ImageBinding": (".contracts", "ImageBinding"),
    "ParsedReflexOutput": (".contracts", "ParsedReflexOutput"),
    "ReflexCard": (".contracts", "ReflexCard"),
    "ReflexDecision": (".contracts", "ReflexDecision"),
    "ReflexEvent": (".contracts", "ReflexEvent"),
    "RotationMode": (".contracts", "RotationMode"),
    "RuleSandbox": (".contracts", "RuleSandbox"),
    "SandboxBackend": (".contracts", "SandboxBackend"),
    "TriggerCandidate": (".contracts", "TriggerCandidate"),
    "TriggerRule": (".contracts", "TriggerRule"),
    "VisualMode": (".contracts", "VisualMode"),
    "build_reflex_prompt": (".decision", "build_reflex_prompt"),
    "evaluate_reflex_decision": (".decision", "evaluate_reflex_decision"),
    "normalize_provider_text": (".decision", "normalize_provider_text"),
    "parse_reflex_output": (".decision", "parse_reflex_output"),
    "DEPLOY_REFLEX_SCHEMA": (".rules", "DEPLOY_REFLEX_SCHEMA"),
    "apply_candidate_filter": (".rules", "apply_candidate_filter"),
    "compile_reflex_card": (".rules", "compile_reflex_card"),
    "crop_png_to_binding_entry": (".rules", "crop_png_to_binding_entry"),
    "migrate_legacy_card_dict": (".rules", "migrate_legacy_card_dict"),
    "ExecutionGate": (".runtime", "ExecutionGate"),
    "ReflexRuntime": (".runtime", "ReflexRuntime"),
    "DockerRuleSandbox": (".sandbox", "DockerRuleSandbox"),
    "ProcessRuleSandbox": (".sandbox", "ProcessRuleSandbox"),
    "create_rule_sandbox": (".sandbox", "create_rule_sandbox"),
    "FileReflexArtifactStore": (".store", "FileReflexArtifactStore"),
    "StatusWriter": (".store", "StatusWriter"),
    "atomic_write_bytes": (".store", "atomic_write_bytes"),
    "atomic_write_text": (".store", "atomic_write_text"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
