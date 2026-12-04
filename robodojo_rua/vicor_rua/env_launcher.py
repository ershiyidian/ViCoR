"""Launcher wrapper for `uni_robot_agent.integrations.robodojo.environment.server`.

Supports local RoboDojo checkouts (e.g. local RoboDojo workspace checkouts ahead of `ee67a14`) via `--allow-local-checkout` while keeping `--strict-official`
available for pinned `ee67a1468510da7624a089164402359f2afc72c8` verification.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_local_or_official_root(root: Path | None, *, allow_local: bool = True) -> Path:
    if not allow_local:
        from uni_robot_agent.integrations.robodojo.environment import native_compat
        return native_compat.resolve_native_root(root)
    if root is None:
        raise ValueError("--native-root is required")
    resolved = Path(root).expanduser().resolve()
    if not (resolved / "env_cfg/arx_x5.yml").is_file():
        raise ValueError(f"Invalid RoboDojo root (missing env_cfg/arx_x5.yml): {resolved}")
    if not (resolved / "Assets/Robots/x5").is_dir():
        raise ValueError(f"Missing Assets/Robots/x5 under RoboDojo root: {resolved}")
    return resolved


def resolve_frozen_layout(native_root: Path, task: str, *, seed: int = 0, episode_idx: int = 0) -> tuple[Path, str]:
    layout = (native_root / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed) / f"{task}_{episode_idx}.json").resolve()
    if not layout.is_file():
        raise FileNotFoundError(f"Frozen RoboDojo layout not found: {layout}")
    return layout, sha256_file(layout)


def _ensure_ffmpeg_on_path(output_dir: Path) -> None:
    import os
    import shutil
    if shutil.which("ffmpeg") is not None:
        return
    try:
        import imageio_ffmpeg
        exe = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
        if exe.is_file():
            bin_dir = (output_dir / "_bin").resolve()
            bin_dir.mkdir(parents=True, exist_ok=True)
            link = bin_dir / "ffmpeg"
            if not link.exists():
                link.symlink_to(exe)
            os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}".rstrip(":")
    except Exception:
        pass


def main(argv: list[str] | None = None) -> None:
    repo_rua = Path(__file__).resolve().parents[1] / "uni-robot-agent"
    if str(repo_rua) not in sys.path:
        sys.path.insert(0, str(repo_rua))

    from uni_robot_agent.integrations.robodojo.environment import native_compat, server

    parser = argparse.ArgumentParser(description="Launch calibrated uni-robot-agent RoboDojo HTTP server")
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-idx", type=int, default=0)
    parser.add_argument("--layout", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18760)
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-camera-calibration", action="store_true")
    parser.add_argument("--strict-official", action="store_true", help="Enforce upstream git HEAD==ee67a14 check")
    args = parser.parse_args(argv)

    root = resolve_local_or_official_root(args.native_root, allow_local=not args.strict_official)
    if args.layout is not None:
        layout = args.layout.expanduser().resolve()
        digest = sha256_file(layout)
    else:
        layout, digest = resolve_frozen_layout(root, args.task, seed=args.seed, episode_idx=args.episode_idx)

    _ensure_ffmpeg_on_path(args.output_dir.expanduser().resolve())
    run_id = args.run_id or f"{args.task}_s{args.seed}_ep{args.episode_idx}"
    runtime_shim = SimpleNamespace(
        create_native=native_compat.create_native,
        create_adapter=native_compat.create_adapter,
        resolve_native_root=lambda p: resolve_local_or_official_root(p, allow_local=not args.strict_official),
    )

    forwarded = [
        "--native-root", str(root),
        "--task", args.task,
        "--layout", str(layout),
        "--layout-sha256", digest,
        "--output-dir", str(args.output_dir),
        "--run-id", run_id,
        "--host", args.host,
        "--port", str(args.port),
    ]
    if args.no_depth:
        forwarded.append("--no-depth")
    if args.no_camera_calibration:
        forwarded.append("--no-camera-calibration")
    server.main(forwarded, integration="robodojo", runtime=runtime_shim)


if __name__ == "__main__":
    main()
