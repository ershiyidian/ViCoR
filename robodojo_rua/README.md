# ViCoR × Clean-RUA (`robodojo_rua`)

Isolated RoboDojo 3D manipulation bridge coupling [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent) (`robodojo_rua/uni-robot-agent/`) with **ViCoR** (`src/vicor/`), strictly isolated from the GameWorld 2D/3D game-agent runtime (`src/vicor/` is 100% untouched).

## Architecture Overview

1. **Calibrated 3D Substrate (`uni-robot-agent` + `vicor_rua/geometry_sandbox.py`)**
   - Uses `uni-robot-agent`'s official RoboDojo HTTP Environment Service (`uni_robot_agent.integrations.robodojo.environment.server`) with Replicator `CameraParams` integer-pixel-center intrinsics `K`, optical-to-world extrinsics `T_world_from_optical`, `x5_grasp_site` 6-DoF `[x, y, z, roll, pitch, yaw]` control, metric jaw openings (`gripper_opening_m`), and `instruction_supplements.json`.
   - Adds `inspect_geometry`: a read-only Python geometry calculator pre-bound with `cameras`, `arms`, `initial_poses` (`step=0` poses for `return-to-start`), `ray_plane_xyz(camera, col_u, row_v, z_world)`, and multi-view `triangulate_uv(...)`.
   - Applies sliding-window multimodal compaction (`keep_recent_image_turns=3` + pinned `step=0` state) so local `Qwen3.8-Flash-Next` (`65k` context) never overflows.

2. **Event-Triggered 3D Visual Reflex Layer (`vicor_rua/reflex_bridge.py`)**
   - Directly reuses ViCoR's lightweight OpenCV detector (`vicor.core.trigger_template._detect` supporting `mode="appearance"` HSV backprojection, `"motion"`, `"template"`, and `"color"`, plus track velocity `(vx, vy)`) and motion-annotated local crop renderer (`vicor.core.visual_reflex._render_reflex_image`).
   - Composes `[REF TARGET | LIVE CANDIDATES]` panels when `reference_crop_box` is provided (`pick_from_conveyor_by_image`, `match_and_pick_from_conveyor`) and wakes a fast minimal-thinking (`enable_thinking=False`) `Qwen3.8-Flash-Next` branch (`--reflex-url`, e.g. `http://127.0.0.1:8189/v1`) to either confirm `FIRE <k>` or reject distractors (`0`).
   - Automatically zeroes predictive lead (`lead_s = 0.0`) when `--pause-during-inference` is active and enables velocity lead (`lead_s = 0.24s`) when `--no-pause-during-inference` runs against a continuous clock.
   - Projects verified 2D candidate centers `(u_pred, v_pred)` via calibrated `(K, T_world_from_optical)` into 3D world coordinates (`STRIKE_GRASP`, `CLOSE_LIFT`, `ALERT_ESCALATE`) and persists cross-episode reflex memory under `runs/reflex_memory/<task>.json`.

## Quick Verification (CPU-Only, Zero GPU Impact)

```bash
CUDA_VISIBLE_DEVICES="" ${ROBODOJO_PYTHON:-python3.11} robodojo_rua/test_vicor_rua_integration.py
```

## Running on RoboDojo (Once an Isaac Sim GPU Is Free)

### 1. Full ViCoR (`--mode full`: Deliberative Main VLM + Event-Triggered Visual Reflex)
```bash
${ROBODOJO_PYTHON:-python3.11} robodojo_rua/run_vicor_rua.py \
  --spawn-env \
  --native-root ${ROBODOJO_NATIVE_ROOT:-../robodojo_ws/RoboDojo} \
  --env-python ${ROBODOJO_PYTHON:-python3.11} \
  --env-gpu 0 \
  --task pick_from_conveyor_by_image \
  --seed 0 --episode-idx 0 \
  --mode full \
  --no-depth \
  --main-model Qwen3.8-Flash-Next --main-url http://127.0.0.1:8188/v1 \
  --reflex-model Qwen3.8-Flash-Next --reflex-url http://127.0.0.1:8189/v1
```

### 2. Controlled Ablations on Identical 3D Substrate
- **Deliberative Clean-RUA Baseline (`--mode pure-vlm`)**: disables reflex tools; Main VLM uses calibrated `uni-robot-agent` + `inspect_geometry`.
- **Programmatic Trigger Baseline (`--mode pure-python`)**: fires Python `_detect` triggers directly without fast VLM false-alarm verification.
