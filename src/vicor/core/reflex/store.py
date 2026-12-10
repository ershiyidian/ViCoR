"""Single-writer atomic artifact store and race-free status writer."""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Mapping

from .contracts import EvidenceFrame, ReflexEvent, _thaw_value


def atomic_write_bytes(path: Path, data: bytes, *, mode: int = 0o644) -> None:
    """Write bytes atomically using a unique per-process temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str, *, mode: int = 0o644) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), mode=mode)


class StatusWriter:
    """Single-writer atomic publisher for status JSON files (e.g. PATROL_STATUS.json)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._revision = 0

    def write(self, payload: Mapping[str, Any]) -> int:
        with self._lock:
            self._revision += 1
            body = {**_thaw_value(payload), "revision": self._revision}
            atomic_write_text(self.path, json.dumps(body, ensure_ascii=False, indent=2) + "\n")
            return self._revision


class FileReflexArtifactStore:
    """Single-writer artifact store for reflex manifests, JSONL events, and content-addressed evidence."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.root / "assets"
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_dir = self.root / "evidence"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "reflex_manifest.json"
        self.events_path = self.root / "reflex_events.jsonl"
        self._lock = threading.Lock()

    def write_manifest(self, manifest: Mapping[str, object]) -> None:
        with self._lock:
            atomic_write_text(self.manifest_path, json.dumps(_thaw_value(manifest), ensure_ascii=False, indent=2) + "\n")

    def write_asset(self, sha256: str, png_bytes: bytes) -> Path:
        dest = self.assets_dir / f"{sha256}.png"
        if not dest.exists():
            atomic_write_bytes(dest, png_bytes, mode=0o444)
        return dest

    def record(self, event: ReflexEvent) -> None:
        line = json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()

    def write_evidence(self, evidence: EvidenceFrame) -> str:
        digest = evidence.sha256
        dest = self.evidence_dir / f"{digest}.png"
        if not dest.exists():
            atomic_write_bytes(dest, evidence.data)
        meta_dest = self.evidence_dir / f"{digest}.json"
        if not meta_dest.exists():
            meta = {
                "sha256": digest,
                "frame_id": evidence.frame_id,
                "episode_id": evidence.episode_id,
                "kind": evidence.kind.value,
                "width": evidence.width,
                "height": evidence.height,
                "source_frame_id": evidence.source_frame_id,
                "derived_from": list(evidence.derived_from),
                "transform": _thaw_value(evidence.transform),
            }
            atomic_write_text(meta_dest, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        return str(dest)
