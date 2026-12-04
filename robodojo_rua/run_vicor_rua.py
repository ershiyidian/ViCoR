#!/usr/bin/env python3
"""Standalone CLI entrypoint for ViCoR x uni-robot-agent (`robodojo_rua/run_vicor_rua.py`)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vicor_rua import ViCoRRuaConfig, ViCoRRuaRunner  # noqa: E402


def _wait_for_env_server(url: str, proc: subprocess.Popen[str], timeout_s: float = 360.0) -> None:
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"RoboDojo env server exited early with code {proc.returncode}")
            try:
                r = client.get(f"{url.rstrip('/')}/info")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for RoboDojo env server at {url}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ViCoR x Clean-RUA on RoboDojo")
    parser.add_argument("--task", required=True, help="RoboDojo native task name (e.g., stack_bowls, pick_from_conveyor_by_image)")
    parser.add_argument("--mode", choices=["full", "pure-vlm", "pure-python"], default="full")
    parser.add_argument("--tool-profile", choices=["direct", "clean"], default="direct")
    parser.add_argument("--env-url", default=None, help="Connect to an already running uni-robot-agent RoboDojo server")
    parser.add_argument("--spawn-env", action="store_true", help="Spawn local RoboDojo HTTP server for this episode")
    parser.add_argument("--native-root", type=Path, default=Path(os.environ.get("ROBODOJO_NATIVE_ROOT", "../robodojo_ws/RoboDojo")))
    parser.add_argument("--env-python", type=Path, default=Path(os.environ.get("ROBODOJO_PYTHON", sys.executable)))
    parser.add_argument("--env-gpu", type=int, default=0)
    parser.add_argument("--env-port", type=int, default=18760)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-idx", type=int, default=0)
    parser.add_argument("--no-depth", action="store_true", help="RGB + camera calibration only (no depth)")
    parser.add_argument("--main-model", default="Qwen3.8-Flash-Next")
    parser.add_argument("--main-url", default="http://127.0.0.1:8188/v1")
    parser.add_argument("--main-api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--reflex-model", default="Qwen3.8-Flash-Next")
    parser.add_argument("--reflex-url", default="http://127.0.0.1:8189/v1")
    parser.add_argument("--reflex-api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--pause-during-inference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent-reflex", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    args = parser.parse_args(argv)

    os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
    if not args.env_url and not args.spawn_env:
        parser.error("Provide either --env-url URL or --spawn-env")

    cfg = ViCoRRuaConfig(
        task=args.task,
        mode=args.mode,
        tool_profile=args.tool_profile,
        main_model=args.main_model,
        main_base_url=args.main_url,
        main_api_key=args.main_api_key,
        reflex_model=args.reflex_model,
        reflex_base_url=args.reflex_url,
        reflex_api_key=args.reflex_api_key,
        pause_during_inference=args.pause_during_inference,
        persistent_reflex=args.persistent_reflex,
        max_turns=args.max_turns,
        output_dir=args.output_dir,
    )
    runner = ViCoRRuaRunner(cfg)

    env_proc: subprocess.Popen[str] | None = None
    env_url = args.env_url or f"http://127.0.0.1:{args.env_port}"
    try:
        if args.spawn_env:
            ep_out = args.output_dir / f"env_{args.task}_s{args.seed}_ep{args.episode_idx}_{int(time.time())}"
            launcher = Path(__file__).resolve().parent / "vicor_rua" / "env_launcher.py"
            cmd = [
                str(args.env_python),
                str(launcher),
                "--native-root", str(args.native_root),
                "--task", args.task,
                "--seed", str(args.seed),
                "--episode-idx", str(args.episode_idx),
                "--output-dir", str(ep_out),
                "--port", str(args.env_port),
            ]
            if args.no_depth:
                cmd.append("--no-depth")
            child_env = dict(os.environ)
            child_env["CUDA_VISIBLE_DEVICES"] = str(args.env_gpu)
            child_env["ROBODOJO_PHYS_GPU"] = str(args.env_gpu)
            child_env["ROBODOJO_DEVICE_ID"] = str(args.env_gpu)
            rua_pkg = str(Path(__file__).resolve().parent / "uni-robot-agent")
            child_env["PYTHONPATH"] = f"{rua_pkg}:{child_env.get('PYTHONPATH', '')}".rstrip(":")
            env_proc = subprocess.Popen(cmd, env=child_env, text=True)
            _wait_for_env_server(env_url, env_proc)

        summary = runner.run_session(env_url)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary.get("task_success") is not False else 1
    finally:
        if env_proc is not None and env_proc.poll() is None:
            env_proc.terminate()
            try:
                env_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                env_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
