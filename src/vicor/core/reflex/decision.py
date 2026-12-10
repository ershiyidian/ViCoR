"""Fast VLM prompt builder, outer provider adapter, and strict single-line output parser."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import time
from typing import Any, Callable, Collection

import httpx

from ...backends.api_slots import api_slot
from .config import PARSER_VERSION, ReflexConfig
from .contracts import DecisionStatus, EvidenceFrame, ParsedReflexOutput, ReflexDecision, TriggerCandidate

MIN_DURATION_S = 0.02
MAX_DURATION_S = 2.0
MAX_COMBO_KEYS = 2

_LINE_KEY_RE = re.compile(
    r"^(?P<idx>[1-9]\d*)\s+(?P<keys>[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)?)(?:\s+(?P<dur>\d+(?:\.\d+)?))?$"
)
_LINE_CLICK_RE = re.compile(r"^(?P<idx>[1-9]\d*)\s+click\s+(?P<x>\d+)\s+(?P<y>\d+)$")
_LINE_DRAG_RE = re.compile(
    r"^(?P<idx>[1-9]\d*)\s+drag\s+(?P<x1>\d+)\s+(?P<y1>\d+)\s+(?P<x2>\d+)\s+(?P<y2>\d+)$"
)
_CODE_FENCE_RE = re.compile(r"^```(?:[a-zA-Z0-9_-]*)\n?(.*?)\n?```$", flags=re.DOTALL)


def normalize_provider_text(raw: str | None) -> str:
    """Outer provider adapter normalization: unwrap a single code fence and outer whitespace only."""
    if raw is None:
        return ""
    text = str(raw).strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    return text


def parse_reflex_output(
    text: str,
    *,
    candidate_count: int,
    allowed_keys: Collection[str],
    allow_clicks: bool = False,
    allow_unrestricted_keys: bool = False,
    action_validator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> ParsedReflexOutput:
    """Strict single-line parser for fast reflex model output.

    Accepted grammar (after stripping terminal newline only):
      NONE
      <box_id> <key>
      <box_id> <key>+<key>
      <box_id> <key>[+<key>] <duration_seconds>
      <box_id> click <x> <y>                      (only if allow_clicks=True)
      <box_id> drag <x1> <y1> <x2> <y2>           (only if allow_clicks=True)
    """
    line = text.rstrip("\r\n")
    if "\n" in line or "\r" in line or not line:
        raise ValueError(f"Reflex output must be a single non-empty line (got {text!r})")
    if line == "NONE":
        return ParsedReflexOutput(candidate_index=None, action=None, is_none=True)

    allowed_set = frozenset(allowed_keys)
    action: dict[str, Any] | None = None
    idx: int | None = None

    if allow_clicks:
        cm = _LINE_CLICK_RE.match(line)
        if cm:
            idx = int(cm.group("idx"))
            action = {"action": "click", "x": int(cm.group("x")), "y": int(cm.group("y")), "button": "left"}
        else:
            dm = _LINE_DRAG_RE.match(line)
            if dm:
                idx = int(dm.group("idx"))
                action = {
                    "action": "drag",
                    "x1": int(dm.group("x1")),
                    "y1": int(dm.group("y1")),
                    "x2": int(dm.group("x2")),
                    "y2": int(dm.group("y2")),
                    "button": "left",
                }

    if action is None:
        km = _LINE_KEY_RE.match(line)
        if not km:
            raise ValueError(f"Output violates reflex grammar: {line!r}")
        idx = int(km.group("idx"))
        keys = km.group("keys").split("+")
        if len(keys) > MAX_COMBO_KEYS or len(set(keys)) != len(keys):
            raise ValueError(f"Invalid key combination: {km.group('keys')!r}")
        if not allowed_set and not allow_unrestricted_keys:
            raise ValueError("Key actions are not permitted when allowed_keys is empty")
        if allowed_set:
            for key in keys:
                if key not in allowed_set:
                    raise ValueError(f"Key {key!r} is not in allowed_keys")
        action = {"action": "press_key", "key": keys[0]} if len(keys) == 1 else {"action": "press_keys", "keys": keys}
        if km.group("dur") is not None:
            dur = float(km.group("dur"))
            if not (MIN_DURATION_S <= dur <= MAX_DURATION_S):
                raise ValueError(f"Duration {dur} out of allowed range [{MIN_DURATION_S}, {MAX_DURATION_S}]")
            action["duration"] = dur

    assert idx is not None
    if not (1 <= idx <= candidate_count):
        raise ValueError(f"Candidate index {idx} out of bounds 1..{candidate_count}")

    if action_validator is not None:
        inspection = action_validator(action)
        if not inspection.get("is_valid"):
            raise ValueError(f"Action rejected by validator: {inspection.get('reason')}")
        action = dict(inspection.get("normalized_action") or action)

    return ParsedReflexOutput(candidate_index=idx, action=action, is_none=False)


def evaluate_reflex_decision(
    raw_provider_text: str | None,
    candidates: tuple[TriggerCandidate, ...],
    *,
    allowed_keys: Collection[str],
    allow_clicks: bool = False,
    allow_unrestricted_keys: bool = False,
    action_validator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> ReflexDecision:
    """Run adapter normalization + strict grammar parsing and return a typed ReflexDecision."""
    normalized = normalize_provider_text(raw_provider_text)
    try:
        parsed = parse_reflex_output(
            normalized,
            candidate_count=len(candidates),
            allowed_keys=allowed_keys,
            allow_clicks=allow_clicks,
            allow_unrestricted_keys=allow_unrestricted_keys,
            action_validator=action_validator,
        )
    except ValueError as exc:
        return ReflexDecision(
            candidate_id=None,
            candidate_index=None,
            action=None,
            raw_output=str(raw_provider_text or ""),
            status=DecisionStatus.INVALID,
            parser_version=PARSER_VERSION,
            reason=str(exc),
        )
    if parsed.is_none:
        return ReflexDecision(
            candidate_id=None,
            candidate_index=None,
            action=None,
            raw_output=str(raw_provider_text or ""),
            status=DecisionStatus.NONE,
            parser_version=PARSER_VERSION,
        )
    assert parsed.candidate_index is not None
    chosen = candidates[parsed.candidate_index - 1]
    return ReflexDecision(
        candidate_id=chosen.candidate_id,
        candidate_index=parsed.candidate_index,
        action=parsed.action,
        raw_output=str(raw_provider_text or ""),
        status=DecisionStatus.MATCHED,
        parser_version=PARSER_VERSION,
    )


def build_reflex_prompt(
    *,
    allowed_keys: Collection[str],
    allow_clicks: bool,
    disable_none: bool,
    paused_clock: bool,
) -> tuple[str, str]:
    """Build the fast-model system prompt and return (prompt_text, sha256_digest)."""
    allowed_parts: list[str] = []
    sorted_keys = sorted(allowed_keys)
    if sorted_keys:
        allowed_parts.append(
            "Allowed keys: "
            + ", ".join(sorted_keys)
            + " (omit duration for a default short tap, e.g. `1 Space` or `1 ArrowRight`; add hold seconds only when explicitly needed)"
        )
    if allow_clicks:
        allowed_parts.append("Mouse allowed: `1 click <x> <y>` or `1 drag <x1> <y1> <x2> <y2>`")
    controls_desc = " | ".join(allowed_parts) if allowed_parts else "Output `<box_number> <action>`"
    overlay_desc = (
        "red box = candidate; orange dots = recent motion trail; green circle = player/anchor; ttc = estimated seconds to contact"
        if paused_clock
        else "red box = candidate; yellow arrow & cyan box = latency-adjusted predicted position; green circle = player/anchor; ttc = estimated seconds to contact"
    )
    if disable_none:
        body = (
            "1. You MUST choose an action for one of the numbered candidates (do NOT reply NONE). "
            "Output the best action for what you see in the image.\n"
            f"{controls_desc}\n"
            "Reply with ONLY one line `<box_number> <action>` (for example `1 Space` or `1 ArrowRight`). "
            "Do not output explanations."
        )
    else:
        body = (
            "1. If the boxed region is just background/UI, not a real obstacle/target, or no action should be taken right now, reply ONLY: `NONE`\n"
            "2. If immediate action is needed, output the best action for what you see in the image. "
            "You may follow the script's suggestion when it fits the image, or change the key, hold duration, or reply `NONE` if the suggestion does not fit the actual scene.\n"
            f"{controls_desc}\n"
            "Reply with ONLY `NONE` or one line `<box_number> <action>` (for example `1 Space` or `1 ArrowRight`). "
            "Do not output explanations."
        )
    prompt = (
        "You are playing a live video game. "
        "A helper detector marked numbered box(es) (1..N) on the image and provided a suggested action below, "
        "but the suggestion is only a rough guess and may be wrong (wrong timing, wrong direction, obstacle still too far away, or a false alarm).\n"
        f"Look at the actual game image ({overlay_desc}) and decide flexibly:\n"
        + body
    )
    return prompt, hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def extract_provider_response(data: dict[str, Any], *, is_responses_api: bool) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    """Extract (raw_text, usage, timings) from OpenAI Chat Completions or Responses API JSON."""
    if is_responses_api:
        texts: list[str] = []
        for item in data.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if part.get("type") in ("output_text", "text") and part.get("text"):
                        texts.append(str(part["text"]))
        u = data.get("usage") or {}
        usage = {
            "prompt_tokens": u.get("input_tokens", 0),
            "completion_tokens": u.get("output_tokens", 0),
            "total_tokens": u.get("total_tokens", 0),
            "prompt_tokens_details": {"cached_tokens": (u.get("input_tokens_details") or {}).get("cached_tokens", 0)},
            "completion_tokens_details": u.get("output_tokens_details") or {},
        }
        return "\n".join(texts), usage, None
    choices = data.get("choices") or []
    raw = str((choices[0].get("message") or {}).get("content") or "") if choices else ""
    return raw, data.get("usage"), data.get("timings")


class OpenAIReflexClient:
    """Async HTTP client for fast reflex VLM inference (Chat Completions + Responses API)."""

    def __init__(self, config: ReflexConfig, *, api_key: str | None = None) -> None:
        self._config = config
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=config.http_read_timeout_s, write=30.0, pool=10.0),
            headers=headers,
        )

    async def infer(
        self,
        *,
        system_prompt: str,
        user_suggestion: str,
        evidence: EvidenceFrame,
        actions: Any,
    ) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None, float]:
        is_responses = self._config.endpoint.rstrip("/").endswith("/responses")
        b64_img = "data:image/png;base64," + base64.b64encode(evidence.data).decode("ascii")
        effort = self._config.reasoning_effort
        thinking = effort != "none"

        if is_responses:
            body: dict[str, Any] = {
                "model": self._config.model,
                "instructions": system_prompt,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Script suggestion (may be inaccurate; judge flexibly from the image):\n" + user_suggestion},
                            {"type": "input_image", "image_url": b64_img},
                            {"type": "input_text", "text": "Your decision (`NONE` or `<box_number> <action>`):"},
                        ],
                    }
                ],
                "reasoning": {"effort": effort},
                "max_output_tokens": 256 if thinking else 64,
                "store": False,
            }
        else:
            body = {
                "model": self._config.model,
                "temperature": 0,
                "max_tokens": 256 if thinking else 12,
                "reasoning_effort": effort,
                "chat_template_kwargs": {"enable_thinking": thinking},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Script suggestion (may be inaccurate; judge flexibly from the image):\n" + user_suggestion},
                            {"type": "image_url", "image_url": {"url": b64_img}},
                            {"type": "text", "text": "Your decision (`NONE` or `<box_number> <action>`):"},
                        ],
                    },
                ],
            }

        if self._config.service_tier:
            body["service_tier"] = self._config.service_tier

        slot_dir = str(self._config.ablation.api_slot_dir) if self._config.ablation.api_slot_dir else None
        slot_limit = self._config.ablation.api_slot_limit
        pause_ttft = (
            self._config.ablation.pause_ttft
            and getattr(actions, "clock_env", None) is None
            and getattr(actions, "game_env", None) is not None
        )

        paused_s = 0.0
        if pause_ttft:
            raw, usage, timings, paused_s = await self._infer_streaming_ttft(
                body, is_responses=is_responses, actions=actions, slot_dir=slot_dir, slot_limit=slot_limit
            )
            return raw, usage, timings, paused_s

        async with actions.inference():
            transport_errors = 0
            response = None
            for attempt in range(120):
                try:
                    async with api_slot(slot_dir, slot_limit):
                        response = await self._http.post(self._config.endpoint, json=body)
                except httpx.TransportError:
                    transport_errors += 1
                    if transport_errors >= 8:
                        raise
                    await asyncio.sleep(min(0.5 * transport_errors, 3.0))
                    continue
                if response.status_code not in (429, 500, 502, 503, 504, 520, 522, 524):
                    break
                await asyncio.sleep(min(0.5 + 0.25 * attempt, 3.0))
            assert response is not None
            response.raise_for_status()
            data = response.json()

        raw, usage, timings = extract_provider_response(data, is_responses_api=is_responses)
        return raw, usage, timings, paused_s

    async def _infer_streaming_ttft(
        self,
        body: dict[str, Any],
        *,
        is_responses: bool,
        actions: Any,
        slot_dir: str | None,
        slot_limit: int,
    ) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None, float]:
        body["stream"] = True
        if not is_responses:
            body["stream_options"] = {"include_usage": True}
        transport_errors = 0
        raw_parts: list[str] = []
        usage: dict[str, Any] | None = None
        timings: dict[str, Any] | None = None
        paused_here = False
        resumed = False
        pause_started: float | None = None
        paused_s = 0.0
        completed_ok = False
        try:
            for attempt in range(120):
                raw_parts = []
                usage = None
                timings = None
                try:
                    if not paused_here and not resumed:
                        paused_here = await actions.ttft_pause_enter()
                        if paused_here:
                            pause_started = time.monotonic()
                    async with api_slot(slot_dir, slot_limit):
                        async with self._http.stream("POST", self._config.endpoint, json=body) as response:
                            if response.status_code in (429, 500, 502, 503, 504, 520, 522, 524):
                                await asyncio.sleep(min(0.5 + 0.25 * attempt, 3.0))
                                continue
                            response.raise_for_status()
                            async for line in response.aiter_lines():
                                line = line.strip()
                                if not line.startswith("data:"):
                                    continue
                                payload = line[5:].strip()
                                if payload == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(payload)
                                except Exception:
                                    continue
                                if is_responses:
                                    etype = chunk.get("type", "")
                                    if not resumed and etype in ("response.output_text.delta", "response.output_text.done", "response.completed"):
                                        if paused_here:
                                            await actions.ttft_pause_exit()
                                            if pause_started is not None:
                                                paused_s += max(0.0, time.monotonic() - pause_started)
                                                pause_started = None
                                        resumed = True
                                    if etype == "response.output_text.delta" and chunk.get("delta"):
                                        raw_parts.append(str(chunk["delta"]))
                                    elif etype == "response.output_text.done" and not raw_parts and chunk.get("text"):
                                        raw_parts.append(str(chunk["text"]))
                                    elif etype == "response.completed":
                                        resp_obj = chunk.get("response") or {}
                                        if not raw_parts:
                                            txt, _, _ = extract_provider_response(resp_obj, is_responses_api=True)
                                            if txt:
                                                raw_parts.append(txt)
                                        _, usage, _ = extract_provider_response(resp_obj, is_responses_api=True)
                                else:
                                    if not resumed:
                                        if paused_here:
                                            await actions.ttft_pause_exit()
                                            if pause_started is not None:
                                                paused_s += max(0.0, time.monotonic() - pause_started)
                                                pause_started = None
                                        resumed = True
                                    if chunk.get("usage"):
                                        usage = chunk["usage"]
                                    if chunk.get("timings"):
                                        timings = chunk["timings"]
                                    choices = chunk.get("choices") or []
                                    if choices:
                                        c = (choices[0].get("delta") or {}).get("content")
                                        if c:
                                            raw_parts.append(str(c))
                    completed_ok = True
                    break
                except httpx.TransportError:
                    transport_errors += 1
                    if transport_errors >= 8:
                        raise
                    await asyncio.sleep(min(0.5 * transport_errors, 3.0))
        finally:
            if paused_here and not resumed:
                try:
                    await asyncio.shield(asyncio.create_task(actions.ttft_pause_exit()))
                except BaseException:
                    pass
                if pause_started is not None:
                    paused_s += max(0.0, time.monotonic() - pause_started)
        if not completed_ok:
            raise RuntimeError("Reflex streaming request exhausted retries without response")
        return "".join(raw_parts), usage, timings, paused_s

    async def close(self) -> None:
        await self._http.aclose()
