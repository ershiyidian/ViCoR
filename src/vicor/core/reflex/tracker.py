"""Cross-frame object tracker for velocity and live TTC estimation."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Sequence

from .contracts import Box, TriggerCandidate
from .detector import RawDetection


@dataclass
class TrackState:
    track_id: int
    box: Box
    center_x: float
    center_y: float
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    last_monotonic_ns: int = 0
    hits: int = 1
    misses: int = 0
    history: collections.deque[tuple[int, float, float]] = field(
        default_factory=lambda: collections.deque(maxlen=8)
    )


def estimate_ttc(
    cx: float,
    cy: float,
    vx: float,
    vy: float,
    anchor_xy: tuple[float, float] | None,
) -> float | None:
    """Compute live time-to-contact (seconds) toward anchor along relative velocity vector."""
    if anchor_xy is None:
        return None
    dx = anchor_xy[0] - cx
    dy = anchor_xy[1] - cy
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return 0.0
    closing_speed = (dx * vx + dy * vy) / dist
    if closing_speed <= 15.0:
        return None
    ttc = dist / closing_speed
    return ttc if math.isfinite(ttc) and ttc <= 10.0 else None


class CandidateTracker:
    """Tracks detections per rule across monotonic frames; resets on episode/size discontinuities."""

    def __init__(self, *, stale_ns: int = 1_500_000_000) -> None:
        self._stale_ns = stale_ns
        self.previous_frame_id: int | None = None
        self.previous_monotonic_ns: int | None = None
        self._episode_id: str | None = None
        self._frame_size: tuple[int, int] | None = None
        self.tracks: dict[str, dict[int, TrackState]] = {}
        self.next_track_id: int = 1

    def reset(self) -> None:
        self.previous_frame_id = None
        self.previous_monotonic_ns = None
        self._episode_id = None
        self._frame_size = None
        self.tracks.clear()
        self.next_track_id = 1

    def begin_frame(
        self,
        *,
        frame_id: int,
        episode_id: str,
        width: int,
        height: int,
        monotonic_ns: int,
    ) -> float:
        """Validate continuity and return dt_s (0.0 on first frame or after reset)."""
        if (
            self._episode_id != episode_id
            or self._frame_size != (width, height)
            or (self.previous_frame_id is not None and frame_id <= self.previous_frame_id)
            or (self.previous_monotonic_ns is not None and monotonic_ns < self.previous_monotonic_ns)
        ):
            self.reset()
            self._episode_id = episode_id
            self._frame_size = (width, height)
            self.previous_frame_id = frame_id
            self.previous_monotonic_ns = monotonic_ns
            return 0.0

        dt_s = (
            max(0.0, (monotonic_ns - self.previous_monotonic_ns) / 1e9)
            if self.previous_monotonic_ns is not None
            else 0.0
        )
        self.previous_frame_id = frame_id
        self.previous_monotonic_ns = monotonic_ns
        return dt_s

    def update_rule(
        self,
        rule_name: str,
        detections: Sequence[RawDetection],
        *,
        frame_id: int,
        monotonic_ns: int,
        dt_s: float,
        anchor_xy: tuple[float, float] | None = None,
    ) -> tuple[TriggerCandidate, ...]:
        rule_tracks = self.tracks.setdefault(rule_name, {})
        for tid in [t for t, st in rule_tracks.items() if (monotonic_ns - st.last_monotonic_ns) > self._stale_ns]:
            rule_tracks.pop(tid, None)

        used: set[int] = set()
        assoc_r = max(125.0, min(220.0, 900.0 * max(dt_s, 1.0 / 15.0)))
        candidates: list[TriggerCandidate] = []

        for det in detections:
            best_tid = -1
            best_dist = assoc_r
            for tid, st in rule_tracks.items():
                if tid in used:
                    continue
                dist = math.hypot(det.center_x - st.center_x, det.center_y - st.center_y)
                if dist < best_dist:
                    best_dist = dist
                    best_tid = tid

            if best_tid < 0:
                best_tid = self.next_track_id
                self.next_track_id += 1
                st = TrackState(
                    track_id=best_tid,
                    box=det.box,
                    center_x=det.center_x,
                    center_y=det.center_y,
                    last_monotonic_ns=monotonic_ns,
                )
                st.history.append((monotonic_ns, det.center_x, det.center_y))
                rule_tracks[best_tid] = st
            else:
                st = rule_tracks[best_tid]
                st.box = det.box
                st.center_x = det.center_x
                st.center_y = det.center_y
                st.last_monotonic_ns = monotonic_ns
                st.hits += 1
                st.misses = 0
                st.history.append((monotonic_ns, det.center_x, det.center_y))
                if len(st.history) >= 2:
                    t0, x0, y0 = st.history[0]
                    t1, x1, y1 = st.history[-1]
                    span_s = (t1 - t0) / 1e9
                    if span_s > 1e-4:
                        st.velocity_x = (x1 - x0) / span_s
                        st.velocity_y = (y1 - y0) / span_s
            used.add(best_tid)

            ttc = estimate_ttc(st.center_x, st.center_y, st.velocity_x, st.velocity_y, anchor_xy)
            candidates.append(
                TriggerCandidate(
                    rule_name=rule_name,
                    frame_id=frame_id,
                    box=det.box,
                    score=det.score,
                    center_x=st.center_x,
                    center_y=st.center_y,
                    velocity_x=st.velocity_x,
                    velocity_y=st.velocity_y,
                    ttc_s=ttc,
                    motion_score=det.motion_score,
                    track_id=best_tid,
                )
            )

        for tid, st in rule_tracks.items():
            if tid not in used:
                st.misses += 1

        return tuple(candidates)
