"""Process and Docker RuleSandbox implementations sharing the identical file-backed mmap + JSON IPC protocol."""

from __future__ import annotations

import asyncio
import collections
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from .config import SandboxConfig
from .contracts import Box, DetectionBatch, ReflexCard, SandboxBackend, TriggerCandidate
from .ipc import IPC_VERSION, FrameMmapWriter, IPCProtocolError, async_read_json_frame, encode_json_frame

MAX_TOTAL_CANDIDATES = 64


class _WorkerRejectedRulesError(RuntimeError):
    """Raised when the worker explicitly rejected LOAD_RULES with ok=False without mutating state."""


def _pid_start_ticks(pid: int) -> int | None:
    """Read Linux process start ticks from /proc/<pid>/stat (field 22) to guard against PID reuse."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        rparen = stat.rfind(")")
        if rparen < 0:
            return None
        fields = stat[rparen + 2 :].split()
        if len(fields) >= 20:
            return int(fields[19])
    except Exception:
        return None
    return None


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _owner_is_alive(pid: int, recorded_start_ticks: int | None) -> bool:
    if not _pid_is_alive(pid):
        return False
    if recorded_start_ticks is not None:
        current_ticks = _pid_start_ticks(pid)
        if current_ticks is not None and current_ticks != recorded_start_ticks:
            return False
    return True


def cleanup_stale_run_dirs(base_dir: Path, *, prefix: str = "vicor_reflex_") -> int:
    """Remove orphaned session run directories whose owner PID is confirmed dead."""
    removed = 0
    if not base_dir.is_dir():
        return 0
    for entry in base_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        owner_file = entry / "owner.json"
        if not owner_file.is_file():
            continue
        try:
            meta = json.loads(owner_file.read_text(encoding="utf-8"))
            pid = int(meta.get("pid", -1))
            ticks_raw = meta.get("pid_start_ticks")
            start_ticks = int(ticks_raw) if ticks_raw is not None else None
        except Exception:
            continue
        if not _owner_is_alive(pid, start_ticks):
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
    return removed


def _parse_candidates(raw_list: list[dict[str, Any]], *, frame_width: int, frame_height: int) -> tuple[TriggerCandidate, ...]:
    if len(raw_list) > MAX_TOTAL_CANDIDATES:
        raise IPCProtocolError(
            f"Worker returned {len(raw_list)} candidates exceeding limit {MAX_TOTAL_CANDIDATES}"
        )
    out: list[TriggerCandidate] = []
    for item in raw_list:
        bx, by, bw, bh = (int(v) for v in item["box"])
        box = Box(x=bx, y=by, width=bw, height=bh)
        if not box.fits_within(frame_width, frame_height):
            raise IPCProtocolError(f"Worker returned out-of-bounds box {box} for {frame_width}x{frame_height}")
        out.append(
            TriggerCandidate(
                rule_name=str(item["rule"]),
                frame_id=int(item["frame_id"]),
                box=box,
                score=float(item["score"]),
                center_x=float(item["cx"]),
                center_y=float(item["cy"]),
                velocity_x=float(item.get("vx", 0.0)),
                velocity_y=float(item.get("vy", 0.0)),
                ttc_s=None if item.get("ttc_s") is None else float(item["ttc_s"]),
                motion_score=float(item.get("motion_score", 0.0)),
                track_id=int(item.get("track_id", -1)),
                candidate_id=str(item.get("candidate_id") or ""),
            )
        )
    return tuple(out)


class _BaseMmapSandbox:
    """Shared lifecycle, single-in-flight framing, watchdog kill/respawn, and card-sync logic."""

    def __init__(self, config: SandboxConfig) -> None:
        self._config = config
        self._base_dir = config.run_dir or Path(tempfile.gettempdir())
        self._run_dir: Path | None = None
        self._asset_dir: Path | None = None
        self._writer: FrameMmapWriter | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._pending_waiter: asyncio.Future[None] | None = None
        self._detect_ticket = 0
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=32)
        self._request_seq = 0
        self._restart_count = 0
        self._active_card: ReflexCard | None = None
        self._active_card_asset_dir: str | None = None
        self._closed = False
        self.dropped_frame_count = 0

    def _build_worker_command(self, mmap_path: Path, asset_dir: Path) -> tuple[list[str], dict[str, str]]:
        raise NotImplementedError

    def _ensure_session_dir(self) -> tuple[Path, Path]:
        if self._run_dir is None:
            self._base_dir.mkdir(parents=True, exist_ok=True)
            cleanup_stale_run_dirs(self._base_dir)
            run_dir = self._base_dir / f"vicor_reflex_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            run_dir.mkdir(parents=True, exist_ok=False)
            asset_dir = run_dir / "assets"
            asset_dir.mkdir(mode=0o755, exist_ok=True)
            (run_dir / "owner.json").write_text(
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "pid_start_ticks": _pid_start_ticks(os.getpid()),
                        "started_at": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            self._run_dir = run_dir
            self._asset_dir = asset_dir
            self._writer = FrameMmapWriter(run_dir / "frames.mmap", self._config.max_frame_bytes)
        assert self._run_dir is not None and self._asset_dir is not None
        return self._run_dir, self._asset_dir

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                self._stderr_tail.append(line.decode("utf-8", errors="replace").rstrip()[:256])
        except asyncio.CancelledError:
            return
        except Exception:
            return

    async def _spawn_worker(self) -> None:
        run_dir, asset_dir = self._ensure_session_dir()
        assert self._writer is not None
        cmd, env = self._build_worker_command(run_dir / "frames.mmap", asset_dir)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            close_fds=True,
        )
        self._stderr_tail.clear()
        if self._proc.stderr is not None:
            self._stderr_task = asyncio.create_task(self._drain_stderr(self._proc.stderr))
        assert self._proc.stdout is not None
        ready = await asyncio.wait_for(
            async_read_json_frame(self._proc.stdout, max_bytes=self._config.ipc_max_message_bytes),
            timeout=5.0,
        )
        if not ready or ready.get("type") != "READY":
            raise IPCProtocolError(f"Worker failed READY handshake: {ready!r}")
        if self._active_card is not None and self._active_card_asset_dir is not None:
            await self._send_load_rules_locked(self._active_card, self._active_card_asset_dir)

    async def _kill_worker(self) -> None:
        proc = self._proc
        self._proc = None
        stderr_task = self._stderr_task
        self._stderr_task = None
        if proc is None:
            if stderr_task is not None:
                stderr_task.cancel()
                await asyncio.gather(stderr_task, return_exceptions=True)
            return
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
        if stderr_task is not None:
            stderr_task.cancel()
            await asyncio.gather(stderr_task, return_exceptions=True)

    async def _restart_worker_locked(self) -> None:
        await self._kill_worker()
        if self._writer is not None:
            self._writer.bump_generation()
        self._restart_count += 1
        if self._restart_count > self._config.max_restarts:
            raise RuntimeError(f"RuleSandbox exceeded max_restarts ({self._config.max_restarts})")
        backoff = min(self._config.restart_backoff_s * self._restart_count, 2.0)
        if backoff > 0:
            await asyncio.sleep(backoff)
        await self._spawn_worker()

    async def start(self) -> None:
        async with self._lock:
            self._closed = False
            if self._proc is None or self._proc.returncode is not None:
                await self._spawn_worker()

    async def _send_load_rules_locked(self, card: ReflexCard, asset_dir: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        _, local_asset_dir = self._ensure_session_dir()
        src_root = Path(asset_dir)
        for binding in card.images.values():
            dst = local_asset_dir / f"{binding.sha256}.png"
            if not dst.exists():
                src = src_root / f"{binding.sha256}.png"
                if not src.is_file():
                    raise FileNotFoundError(f"Missing verified asset {src}")
                tmp = local_asset_dir / f".{binding.sha256}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
                shutil.copyfile(src, tmp)
                os.chmod(tmp, 0o444)
                os.replace(tmp, dst)

        self._request_seq += 1
        req_id = self._request_seq
        msg = {
            "v": IPC_VERSION,
            "type": "LOAD_RULES",
            "request_id": req_id,
            "card_digest": card.source_digest,
            "rules": [r.to_dict() for r in card.rules],
            "images": {k: {"sha256": v.sha256} for k, v in card.images.items()},
        }
        self._proc.stdin.write(encode_json_frame(msg, max_bytes=self._config.ipc_max_message_bytes))
        await self._proc.stdin.drain()
        reply = await asyncio.wait_for(
            async_read_json_frame(self._proc.stdout, max_bytes=self._config.ipc_max_message_bytes),
            timeout=5.0,
        )
        if not reply or reply.get("type") != "LOAD_ACK" or reply.get("request_id") != req_id:
            raise IPCProtocolError(f"Invalid LOAD_ACK response: {reply!r}")
        if not reply.get("ok"):
            raise _WorkerRejectedRulesError(f"Worker rejected LOAD_RULES: {reply.get('error') or reply!r}")

    async def load_card(self, card: ReflexCard, asset_dir: str) -> None:
        async with self._lock:
            if self._closed:
                raise RuntimeError("RuleSandbox is closed")
            if self._proc is None or self._proc.returncode is not None:
                await self._spawn_worker()
            try:
                await self._send_load_rules_locked(card, asset_dir)
            except (FileNotFoundError, _WorkerRejectedRulesError):
                raise
            except Exception as exc:
                # Any post-send IPC/timeout/protocol/runtime failure may leave worker activated on
                # the new card while host considers the old card active. Force respawn + reload.
                await self._restart_worker_locked()
                raise RuntimeError(f"Worker LOAD_RULES IPC failed (worker rolled back): {exc}") from exc
            self._active_card = card
            self._active_card_asset_dir = asset_dir

    async def detect(
        self,
        rgb_bytes: bytes,
        *,
        frame_id: int,
        episode_id: str,
        width: int,
        height: int,
        monotonic_ns: int,
        timeout_s: float | None = None,
    ) -> DetectionBatch:
        deadline_s = self._config.frame_timeout_s if timeout_s is None else float(timeout_s)
        # Race-free drop-old, keep-latest coalescing:
        # Each arrival takes a monotonic ticket. Only the latest ticket may proceed once the lock is held.
        self._detect_ticket += 1
        my_ticket = self._detect_ticket
        if self._lock.locked():
            prev = self._pending_waiter
            if prev is not None and not prev.done():
                self.dropped_frame_count += 1
                prev.cancel()
            loop = asyncio.get_running_loop()
            waiter: asyncio.Future[None] = loop.create_future()
            self._pending_waiter = waiter
            try:
                await asyncio.wait_for(waiter, timeout=max(deadline_s * 2.0, 0.2))
            except asyncio.TimeoutError as exc:
                if self._pending_waiter is waiter:
                    self._pending_waiter = None
                self.dropped_frame_count += 1
                raise asyncio.CancelledError("sandbox_busy_wait_timeout") from exc
            except asyncio.CancelledError:
                if self._pending_waiter is waiter:
                    self._pending_waiter = None
                raise
        async with self._lock:
            try:
                if my_ticket != self._detect_ticket:
                    self.dropped_frame_count += 1
                    raise asyncio.CancelledError("sandbox_superseded_by_newer_frame")
                if self._closed:
                    raise RuntimeError("RuleSandbox is closed")
                if self._proc is None or self._proc.returncode is not None:
                    await self._restart_worker_locked()
                assert self._writer is not None and self._proc is not None
                assert self._proc.stdin is not None and self._proc.stdout is not None

                slot, gen = self._writer.write_frame(
                    rgb_bytes,
                    frame_id=frame_id,
                    width=width,
                    height=height,
                    monotonic_ns=monotonic_ns,
                )
                self._request_seq += 1
                req_id = self._request_seq
                msg = {
                    "v": IPC_VERSION,
                    "type": "FRAME",
                    "request_id": req_id,
                    "generation": gen,
                    "slot": slot,
                    "frame_id": frame_id,
                    "episode_id": episode_id,
                    "width": width,
                    "height": height,
                    "stride": width * 3,
                    "format": "RGB8",
                }
                try:
                    self._proc.stdin.write(encode_json_frame(msg, max_bytes=self._config.ipc_max_message_bytes))
                    await self._proc.stdin.drain()
                    reply = await asyncio.wait_for(
                        async_read_json_frame(self._proc.stdout, max_bytes=self._config.ipc_max_message_bytes),
                        timeout=deadline_s,
                    )
                except (asyncio.TimeoutError, BrokenPipeError, ConnectionResetError, IPCProtocolError) as exc:
                    stderr_hint = " | ".join(list(self._stderr_tail)[-4:])
                    await self._restart_worker_locked()
                    raise TimeoutError(
                        f"Worker timed out or failed on frame {frame_id}: {exc}"
                        + (f" (stderr: {stderr_hint})" if stderr_hint else "")
                    ) from exc

                if not reply:
                    await self._restart_worker_locked()
                    raise RuntimeError("Worker closed stdout unexpectedly")
                if reply.get("type") == "ERROR":
                    raise RuntimeError(f"Worker detection error: {reply.get('error')}")
                if (
                    reply.get("type") != "RESULT"
                    or reply.get("request_id") != req_id
                    or reply.get("generation") != gen
                    or reply.get("frame_id") != frame_id
                ):
                    await self._restart_worker_locked()
                    raise IPCProtocolError(f"Mismatched worker RESULT header: {reply!r}")
                if self._active_card is not None and reply.get("card_digest") != self._active_card.source_digest:
                    raise IPCProtocolError("Stale card_digest in worker RESULT")

                candidates = _parse_candidates(reply.get("candidates") or [], frame_width=width, frame_height=height)
                anchors = {str(k): (float(v[0]), float(v[1])) for k, v in (reply.get("anchors") or {}).items()}
                self._restart_count = 0
                return DetectionBatch(
                    frame_id=frame_id,
                    generation=gen,
                    candidates=candidates,
                    anchors=anchors,
                    elapsed_ms=float(reply.get("elapsed_ms", 0.0)),
                )
            finally:
                waiter_next = self._pending_waiter
                if waiter_next is not None and not waiter_next.done():
                    self._pending_waiter = None
                    waiter_next.set_result(None)

    async def close(self) -> None:
        waiter = self._pending_waiter
        self._pending_waiter = None
        if waiter is not None and not waiter.done():
            waiter.cancel()
        async with self._lock:
            self._closed = True
            proc = self._proc
            if proc is not None and proc.returncode is None and proc.stdin is not None and proc.stdout is not None:
                try:
                    self._request_seq += 1
                    proc.stdin.write(
                        encode_json_frame(
                            {"v": IPC_VERSION, "type": "SHUTDOWN", "request_id": self._request_seq},
                            max_bytes=self._config.ipc_max_message_bytes,
                        )
                    )
                    await proc.stdin.drain()
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except Exception:
                    pass
            await self._kill_worker()
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            if self._run_dir is not None:
                shutil.rmtree(self._run_dir, ignore_errors=True)
                self._run_dir = None
                self._asset_dir = None


class ProcessRuleSandbox(_BaseMmapSandbox):
    """Default low-latency isolated subprocess worker using read-only mmap + rlimits."""

    def _build_worker_command(self, mmap_path: Path, asset_dir: Path) -> tuple[list[str], dict[str, str]]:
        src_root = str(Path(__file__).resolve().parents[3])
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": src_root,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
        cmd = [
            sys.executable,
            "-m",
            "vicor.core.reflex.worker",
            "--mmap-path",
            str(mmap_path),
            "--asset-dir",
            str(asset_dir),
            "--max-message-bytes",
            str(self._config.ipc_max_message_bytes),
            "--memory-bytes",
            str(self._config.worker_memory_bytes),
            "--cpu-seconds",
            str(self._config.worker_cpu_seconds),
            "--nofile",
            str(self._config.worker_nofile),
        ]
        return cmd, env


class DockerRuleSandbox(_BaseMmapSandbox):
    """Optional container-isolated resident worker mounting mmap file + asset dir strictly read-only.

    The host retains write access on the host filesystem to publish immutable 0o444 content-addressed
    assets into `<asset_dir>` before sending `LOAD_RULES`, while the container sees both
    `/run/vicor/frames.mmap` and `/run/vicor/assets` strictly read-only (`:ro`).
    """

    def _build_worker_command(self, mmap_path: Path, asset_dir: Path) -> tuple[list[str], dict[str, str]]:
        resolved_mmap = mmap_path.resolve()
        resolved_assets = asset_dir.resolve()
        mem_mb = max(128, self._config.worker_memory_bytes // (1024 * 1024))
        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--pids-limit=64",
            f"--memory={mem_mb}m",
            "-v",
            f"{resolved_mmap}:/run/vicor/frames.mmap:ro",
            "-v",
            f"{resolved_assets}:/run/vicor/assets:ro",
            self._config.docker_image,
            "python3",
            "-m",
            "vicor.core.reflex.worker",
            "--mmap-path",
            "/run/vicor/frames.mmap",
            "--asset-dir",
            "/run/vicor/assets",
            "--max-message-bytes",
            str(self._config.ipc_max_message_bytes),
            "--memory-bytes",
            str(self._config.worker_memory_bytes),
            "--cpu-seconds",
            str(self._config.worker_cpu_seconds),
            "--nofile",
            str(self._config.worker_nofile),
        ]
        return cmd, {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}


def create_rule_sandbox(config: SandboxConfig) -> ProcessRuleSandbox | DockerRuleSandbox:
    if config.backend == SandboxBackend.DOCKER:
        return DockerRuleSandbox(config)
    return ProcessRuleSandbox(config)
