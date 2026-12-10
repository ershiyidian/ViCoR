"""Pure visual candidate detection (template, motion, appearance) + NMS.

No environment reads, no HTTP, no file I/O, no game-specific magic heuristics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import cv2
import numpy as np

from .contracts import Box, DetectionMode, RotationMode, TriggerRule


@dataclass(frozen=True)
class RawDetection:
    box: Box
    center_x: float
    center_y: float
    score: float
    motion_score: float = 0.0


def box_iou(a: Box, b: Box) -> float:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x + a.width, b.x + b.width)
    iy2 = min(a.y + a.height, b.y + b.height)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.width * a.height + b.width * b.height - inter
    return float(inter) / float(max(1, union))


def nms_detections(
    detections: Sequence[RawDetection],
    *,
    iou_threshold: float = 0.35,
    max_k: int = 12,
) -> tuple[RawDetection, ...]:
    kept: list[RawDetection] = []
    for det in sorted(detections, key=lambda d: d.score, reverse=True):
        if all(box_iou(det.box, prev.box) < iou_threshold for prev in kept):
            kept.append(det)
            if len(kept) >= max_k:
                break
    return tuple(kept)


def _crop_roi(arr: np.ndarray, roi: Box | None) -> tuple[np.ndarray, int, int]:
    if roi is None:
        return arr, 0, 0
    h, w = arr.shape[:2]
    x1 = max(0, min(w - 1, roi.x))
    y1 = max(0, min(h - 1, roi.y))
    x2 = max(x1 + 1, min(w, roi.x + roi.width))
    y2 = max(y1 + 1, min(h, roi.y + roi.height))
    return arr[y1:y2, x1:x2], x1, y1


def _foreground_centroid(patch: np.ndarray) -> tuple[float, float]:
    h, w = patch.shape[:2]
    if patch.ndim != 3 or h < 6 or w < 6:
        return 0.5 * w, 0.5 * h
    border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    diff = np.max(np.abs(patch.astype(np.float32) - bg), axis=2)
    ys, xs = np.where(diff > 28.0)
    if xs.size < 8 or xs.size > 0.88 * (h * w):
        return 0.5 * w, 0.5 * h
    return float(np.mean(xs)), float(np.mean(ys))


def _clip_box(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> Box | None:
    x1 = max(0, min(frame_w - 1, int(x)))
    y1 = max(0, min(frame_h - 1, int(y)))
    x2 = max(x1 + 1, min(frame_w, int(x + w)))
    y2 = max(y1 + 1, min(frame_h, int(y + h)))
    bw, bh = x2 - x1, y2 - y1
    if bw < 1 or bh < 1:
        return None
    return Box(x=x1, y=y1, width=bw, height=bh)


class FrameMotionModel:
    """Maintains frame-to-frame difference and running background model for motion detection."""

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None
        self._bg_float: np.ndarray | None = None
        self._frame_count: int = 0
        self._shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._bg_float = None
        self._frame_count = 0
        self._shape = None

    def update(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        h, w = gray.shape[:2]
        if self._shape != (h, w):
            self.reset()
            self._shape = (h, w)
        if self._prev_gray is None or self._bg_float is None:
            self._prev_gray = gray.copy()
            self._bg_float = gray.astype(np.float32)
            self._frame_count = 1
            zeros = np.zeros_like(gray)
            return gray, zeros, zeros, self._frame_count
        dprev = cv2.absdiff(gray, self._prev_gray)
        dbg = cv2.absdiff(gray, self._bg_float.astype(np.uint8))
        cv2.accumulateWeighted(gray.astype(np.float32), self._bg_float, 0.08)
        self._prev_gray = gray.copy()
        self._frame_count += 1
        return gray, dprev, dbg, self._frame_count


def detect_template(
    rgb: np.ndarray,
    gray: np.ndarray,
    patch: np.ndarray,
    *,
    roi: Box | None,
    threshold: float,
    scales: Sequence[float],
    flip_h: bool,
    rotation: RotationMode,
    max_raw: int,
) -> list[RawDetection]:
    if patch.size == 0:
        return []
    fh, fw = gray.shape[:2]
    vrgb, ox, oy = _crop_roi(rgb, roi)
    vg, _, _ = _crop_roi(gray, roi)
    vh, vw = vg.shape[:2]
    use_half = (vh * vw) > 160_000
    vrgb_s = cv2.resize(vrgb, (vw // 2, vh // 2), interpolation=cv2.INTER_AREA) if (use_half and vrgb.ndim == 3) else vrgb
    vg_s = cv2.resize(vg, (vw // 2, vh // 2), interpolation=cv2.INTER_AREA) if use_half else vg

    rots = (
        (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180)
        if rotation == RotationMode.ROT90
        else (None,)
    )
    flips = (False, True) if flip_h else (False,)

    raw: list[RawDetection] = []
    for sc in scales:
        for rot in rots:
            base_p = cv2.rotate(patch, rot) if rot is not None else patch
            for fl in flips:
                if rot is not None and fl:
                    continue
                p = cv2.flip(base_p, 1) if fl else base_p
                if abs(sc - 1.0) > 1e-3:
                    p = cv2.resize(p, (max(8, round(p.shape[1] * sc)), max(8, round(p.shape[0] * sc))))
                th, tw = p.shape[:2]
                if th >= vh or tw >= vw or th < 6 or tw < 6:
                    continue
                off_x, off_y = _foreground_centroid(p) if p.ndim == 3 else (0.5 * tw, 0.5 * th)
                step = 2 if (use_half and th >= 14 and tw >= 14) else 1
                p_m = cv2.resize(p, (max(4, tw // 2), max(4, th // 2)), interpolation=cv2.INTER_AREA) if step == 2 else p
                pg_m = cv2.cvtColor(p_m, cv2.COLOR_RGB2GRAY) if p_m.ndim == 3 else p_m
                res_g = cv2.matchTemplate(vg_s if step == 2 else vg, pg_m, cv2.TM_CCOEFF_NORMED)
                if p_m.ndim == 3 and vrgb.ndim == 3:
                    res_c = cv2.matchTemplate(vrgb_s if step == 2 else vrgb, p_m, cv2.TM_CCOEFF_NORMED)
                    res = np.maximum(res_c, 0.92 * res_g)
                else:
                    res = res_g
                ys, xs = np.where(res >= threshold)
                if ys.size:
                    scores = res[ys, xs]
                    for idx in np.argsort(scores)[::-1][:max_raw]:
                        bx = ox + int(xs[idx]) * step
                        by = oy + int(ys[idx]) * step
                        clipped = _clip_box(bx, by, tw, th, fw, fh)
                        if clipped is not None:
                            raw.append(
                                RawDetection(
                                    box=clipped,
                                    center_x=bx + off_x,
                                    center_y=by + off_y,
                                    score=float(scores[idx]),
                                )
                            )
    return raw


def detect_motion(
    gray: np.ndarray,
    dprev: np.ndarray,
    dbg: np.ndarray,
    frame_count: int,
    *,
    roi: Box | None,
    diff_threshold: int,
    min_area: int,
    max_area: int,
    min_width: int,
    min_height: int,
) -> list[RawDetection]:
    if frame_count < 2:
        return []
    fh, fw = gray.shape[:2]
    comb = cv2.min(dprev, cv2.scaleAdd(dbg, 1.25, np.zeros_like(dbg)))
    view, ox, oy = _crop_roi(comb, roi)
    gview, _, _ = _crop_roi(gray, roi)
    _, mask = cv2.threshold(view, diff_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw: list[RawDetection] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if w < min_width or h < min_height or not (min_area <= area <= max_area):
            continue
        if float(np.std(gview[y : y + h, x : x + w])) < 8.0:
            continue
        ms = float(np.mean(view[y : y + h, x : x + w]))
        score = min(1.0, (ms / 36.0) * min(1.0, math.sqrt(area) / 26.0))
        clipped = _clip_box(ox + x, oy + y, w, h, fw, fh)
        if clipped is not None:
            raw.append(
                RawDetection(
                    box=clipped,
                    center_x=clipped.x + 0.5 * clipped.width,
                    center_y=clipped.y + 0.5 * clipped.height,
                    score=score,
                )
            )
    return raw


def detect_appearance(
    rgb: np.ndarray,
    patch: np.ndarray,
    *,
    roi: Box | None,
    threshold: float,
    bp_threshold: int,
    min_area: int,
    max_area: int,
    min_width: int,
    min_height: int,
) -> list[RawDetection]:
    if patch.size == 0 or patch.ndim != 3:
        return []
    fh, fw = rgb.shape[:2]
    vrgb, ox, oy = _crop_roi(rgb, roi)
    ph0, pw0 = patch.shape[:2]
    if ph0 < 6 or pw0 < 6 or vrgb.shape[0] < 8 or vrgb.shape[1] < 8:
        return []
    border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    fg_mask = (np.max(np.abs(patch.astype(np.float32) - bg), axis=2) > 24.0).astype(np.uint8) * 255
    fg_cnt = int(cv2.countNonZero(fg_mask))
    if fg_cnt < 12 or fg_cnt > 0.90 * (ph0 * pw0):
        fg_mask = np.zeros((ph0, pw0), dtype=np.uint8)
        mx, my = max(1, pw0 // 6), max(1, ph0 // 6)
        fg_mask[my : max(my + 1, ph0 - my), mx : max(mx + 1, pw0 - mx)] = 255

    p_hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    v_hsv = cv2.cvtColor(vrgb, cv2.COLOR_RGB2HSV)
    fg_sat = p_hsv[:, :, 1][fg_mask > 0]
    use_hs = bool(fg_sat.size > 0 and float(np.mean(fg_sat >= 35)) >= 0.25)
    if use_hs:
        hist_mask = cv2.bitwise_and(
            fg_mask,
            ((p_hsv[:, :, 1] >= 35) & (p_hsv[:, :, 2] >= 30)).astype(np.uint8) * 255,
        )
        if cv2.countNonZero(hist_mask) < 8:
            hist_mask = fg_mask
        chans, bins, ranges = [0, 1], [24, 16], [0, 180, 0, 256]
    else:
        hist_mask = fg_mask
        chans, bins, ranges = [1, 2], [16, 16], [0, 256, 0, 256]

    tpl_hist = cv2.calcHist([p_hsv], chans, hist_mask, bins, ranges)
    cv2.normalize(tpl_hist, tpl_hist, 0, 255, cv2.NORM_MINMAX)
    bp = cv2.calcBackProject([v_hsv], chans, tpl_hist, ranges, 1)
    bp = cv2.GaussianBlur(bp, (5, 5), 0)
    _, mask = cv2.threshold(bp, bp_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    tpl_norm = tpl_hist.astype(np.float32)
    raw: list[RawDetection] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if w < min_width or h < min_height or not (min_area <= area <= max_area):
            continue
        sub_hsv = v_hsv[y : y + h, x : x + w]
        sub_mask = mask[y : y + h, x : x + w]
        cand_hist = cv2.calcHist([sub_hsv], chans, sub_mask, bins, ranges)
        cv2.normalize(cand_hist, cand_hist, 0, 255, cv2.NORM_MINMAX)
        corr = float(cv2.compareHist(tpl_norm, cand_hist.astype(np.float32), cv2.HISTCMP_CORREL))
        if corr < threshold:
            continue
        bp_mean = float(np.mean(bp[y : y + h, x : x + w])) / 255.0
        score = 0.65 * max(0.0, corr) + 0.35 * bp_mean
        clipped = _clip_box(ox + x, oy + y, w, h, fw, fh)
        if clipped is not None:
            raw.append(
                RawDetection(
                    box=clipped,
                    center_x=clipped.x + 0.5 * clipped.width,
                    center_y=clipped.y + 0.5 * clipped.height,
                    score=score,
                )
            )
    return raw


def detect_rule(
    rule: TriggerRule,
    rgb: np.ndarray,
    gray: np.ndarray,
    dprev: np.ndarray,
    dbg: np.ndarray,
    frame_count: int,
    templates: Mapping[str, np.ndarray],
) -> tuple[RawDetection, ...]:
    """Run one TriggerRule against the current frame and return NMS-filtered detections."""
    raw_limit = max(12, rule.max_candidates * 4)
    if rule.mode == DetectionMode.TEMPLATE:
        patch = templates.get(rule.target or "")
        if patch is None:
            return ()
        raw = detect_template(
            rgb,
            gray,
            patch,
            roi=rule.roi,
            threshold=rule.threshold,
            scales=rule.scales,
            flip_h=rule.flip_h,
            rotation=rule.rotation,
            max_raw=raw_limit,
        )
    elif rule.mode == DetectionMode.MOTION:
        raw = detect_motion(
            gray,
            dprev,
            dbg,
            frame_count,
            roi=rule.roi,
            diff_threshold=rule.diff_threshold,
            min_area=rule.min_area,
            max_area=rule.max_area,
            min_width=rule.min_width,
            min_height=rule.min_height,
        )
    elif rule.mode == DetectionMode.APPEARANCE:
        patch = templates.get(rule.target or "")
        if patch is None:
            return ()
        raw = detect_appearance(
            rgb,
            patch,
            roi=rule.roi,
            threshold=rule.threshold,
            bp_threshold=rule.bp_threshold,
            min_area=rule.min_area,
            max_area=rule.max_area,
            min_width=rule.min_width,
            min_height=rule.min_height,
        )
    else:
        raise ValueError(f"Unsupported detection mode: {rule.mode!r}")

    fh, fw = gray.shape[:2]
    scored: list[RawDetection] = []
    for det in raw:
        b = det.box
        x1, y1 = max(0, b.x), max(0, b.y)
        x2, y2 = min(fw, b.x + b.width), min(fh, b.y + b.height)
        ms = (
            0.65 * float(np.mean(dprev[y1:y2, x1:x2])) + 0.35 * float(np.mean(dbg[y1:y2, x1:x2]))
            if (x2 > x1 and y2 > y1)
            else 0.0
        )
        if rule.min_motion_score > 0.0 and ms < rule.min_motion_score:
            continue
        scored.append(
            RawDetection(
                box=b,
                center_x=det.center_x,
                center_y=det.center_y,
                score=det.score,
                motion_score=ms,
            )
        )
    return nms_detections(scored, iou_threshold=0.35, max_k=rule.max_candidates)
