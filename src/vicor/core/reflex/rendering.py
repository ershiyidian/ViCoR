"""Candidate overlay and crop rendering with explicit EvidenceFrame provenance."""

from __future__ import annotations

import io
import math
from typing import Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .contracts import EvidenceFrame, EvidenceKind, TriggerCandidate, VisualMode


def render_reflex_evidence(
    current_rgb: np.ndarray,
    candidates: Sequence[TriggerCandidate],
    *,
    frame_id: int,
    episode_id: str,
    visual_mode: VisualMode = VisualMode.TRAIL_TTC,
    crop_size: int = 168,
    lead_s: float = 0.20,
    anchor_xy: tuple[float, float] | None = None,
    rgb_history: Sequence[np.ndarray] = (),
    scene: bool = False,
) -> EvidenceFrame:
    """Render a candidate-annotated crop (or scene overview) as a derived EvidenceFrame."""
    img = np.asarray(current_rgb, dtype=np.uint8)
    source_height, source_width = img.shape[:2]
    active_candidates = () if scene else tuple(candidates)

    if visual_mode == VisualMode.GHOSTING and not scene:
        prevs = [p for p in rgb_history if isinstance(p, np.ndarray) and p.shape == img.shape]
        if len(prevs) >= 2:
            ghost = cv2.addWeighted(prevs[-1], 0.65, prevs[-2], 0.35, 0.0)
            img = cv2.addWeighted(img, 0.55, ghost, 0.45, 0.0)
        elif len(prevs) == 1:
            img = cv2.addWeighted(img, 0.65, prevs[-1], 0.35, 0.0)

    left, top, right, bottom = 0, 0, source_width, source_height
    if active_candidates and not scene:
        x0 = min(c.box.x for c in active_candidates)
        y0 = min(c.box.y for c in active_candidates)
        x1 = max(c.box.x + c.box.width for c in active_candidates)
        y1 = max(c.box.y + c.box.height for c in active_candidates)
        if visual_mode == VisualMode.TRAIL_TTC and lead_s > 1e-3:
            for c in active_candidates:
                if math.hypot(c.velocity_x, c.velocity_y) >= 20.0:
                    px = c.center_x + c.velocity_x * lead_s
                    py = c.center_y + c.velocity_y * lead_s
                    x0 = min(x0, int(px - 0.5 * c.box.width))
                    y0 = min(y0, int(py - 0.5 * c.box.height))
                    x1 = max(x1, int(px + 0.5 * c.box.width))
                    y1 = max(y1, int(py + 0.5 * c.box.height))
        if anchor_xy is not None:
            ax, ay = anchor_xy
            if math.hypot(ax - 0.5 * (x0 + x1), ay - 0.5 * (y0 + y1)) <= 360.0:
                x0 = min(x0, int(ax - 24))
                y0 = min(y0, int(ay - 24))
                x1 = max(x1, int(ax + 24))
                y1 = max(y1, int(ay + 24))
        margin = max(160, x1 - x0, y1 - y0)
        left = max(0, x0 - margin)
        top = max(0, y0 - margin)
        right = min(source_width, x1 + margin)
        bottom = min(source_height, y1 + margin)

    region = {"x": left, "y": top, "width": right - left, "height": bottom - top}
    crop = img[top:bottom, left:right].copy()
    height, width = crop.shape[:2]
    max_width, max_height = (224, 140) if scene else (crop_size, crop_size)
    scale = min(1.0, max_width / max(1, width), max_height / max(1, height))

    result = Image.fromarray(crop)
    if scale < 1.0:
        result = result.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.BILINEAR,
        )
    draw = ImageDraw.Draw(result)

    def _to_pt(sx: float, sy: float) -> tuple[int, int]:
        return (
            round((sx - left) * result.width / max(1, width)),
            round((sy - top) * result.height / max(1, height)),
        )

    if not scene and anchor_xy is not None:
        ax, ay = anchor_xy
        if left <= ax <= right and top <= ay <= bottom:
            sax, say = _to_pt(ax, ay)
            draw.ellipse((sax - 4, say - 4, sax + 4, say + 4), outline=(0, 230, 64), width=2)
            draw.line((sax - 6, say, sax + 6, say), fill=(0, 230, 64), width=1)
            draw.line((sax, say - 6, sax, say + 6), fill=(0, 230, 64), width=1)

    for index, cand in enumerate(active_candidates, 1):
        b = cand.box
        x0, y0 = _to_pt(b.x, b.y)
        x1, y1 = _to_pt(b.x + b.width, b.y + b.height)
        x1, y1 = x1 - 1, y1 - 1
        if not scene and visual_mode == VisualMode.TRAIL_TTC:
            spd = math.hypot(cand.velocity_x, cand.velocity_y)
            if spd >= 20.0:
                for dt_back, col in ((0.16, (255, 140, 0)), (0.08, (255, 190, 0))):
                    bx_p, by_p = _to_pt(cand.center_x - cand.velocity_x * dt_back, cand.center_y - cand.velocity_y * dt_back)
                    draw.ellipse((bx_p - 2, by_p - 2, bx_p + 2, by_p + 2), fill=col)
                if lead_s > 1e-3:
                    px = cand.center_x + cand.velocity_x * lead_s
                    py = cand.center_y + cand.velocity_y * lead_s
                    scx, scy = _to_pt(cand.center_x, cand.center_y)
                    spx, spy = _to_pt(px, py)
                    px0, py0 = _to_pt(px - 0.5 * b.width, py - 0.5 * b.height)
                    px1, py1 = _to_pt(px + 0.5 * b.width, py + 0.5 * b.height)
                    draw.rectangle((px0, py0, max(px0, px1), max(py0, py1)), outline=(0, 220, 255), width=1)
                    draw.line((scx, scy, spx, spy), fill=(255, 230, 0), width=2)
                    ang = math.atan2(spy - scy, spx - scx)
                    for da in (2.6, -2.6):
                        wx = round(spx + 6.0 * math.cos(ang + da))
                        wy = round(spy + 6.0 * math.sin(ang + da))
                        draw.line((spx, spy, wx, wy), fill=(255, 230, 0), width=2)
        draw.rectangle((x0 - 2, y0 - 2, max(x0, x1) + 2, max(y0, y1) + 2), outline=(220, 32, 32), width=2)
        draw.text((max(0, x0 - 2), max(0, y0 - 14)), str(index), fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))

    buf = io.BytesIO()
    result.save(buf, format="PNG", optimize=False)
    source_id = f"episode-{episode_id}-frame-{frame_id}"
    transform: Mapping[str, object] = {
        "region": region,
        "resampling": "bilinear" if scale < 1.0 else "none",
        "source_size": {"width": source_width, "height": source_height},
        "visual_mode": visual_mode.value,
        "scene": scene,
    }
    return EvidenceFrame(
        frame_id=frame_id,
        episode_id=episode_id,
        kind=EvidenceKind.DERIVED,
        mime_type="image/png",
        width=result.width,
        height=result.height,
        data=buf.getvalue(),
        source_frame_id=frame_id,
        derived_from=(source_id,),
        transform=transform,
    )
