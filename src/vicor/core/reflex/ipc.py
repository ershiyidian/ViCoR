"""Fixed-size file-backed mmap 2-slot frame buffer and length-prefixed UTF-8 JSON IPC framing.

Zero pickle usage. Host is the sole writer to the mmap file; worker opens mmap strictly read-only.
"""

from __future__ import annotations

import asyncio
import json
import mmap
import os
import struct
import zlib
from pathlib import Path
from typing import Any, BinaryIO, Mapping

IPC_MAGIC = b"VCRF"
IPC_VERSION = 1
PIXEL_FORMAT_RGB8 = 1

HEADER_SIZE = 64
SLOT_HEADER_SIZE = 64
NUM_SLOTS = 2
MIN_SLOT_CAPACITY = 1024
MAX_SLOT_CAPACITY = 64 * 1024 * 1024

_FILE_HEADER_FMT = "<4sIIQII"  # magic(4), version(4), slot_capacity(4), generation(8), active_slot(4), closed(4) = 28B
_SLOT_HEADER_FMT = "<QQQIIIIII"  # generation(8), frame_id(8), monotonic_ns(8), crc32(4), width(4), height(4), stride(4), payload_len(4), pixfmt(4) = 48B
_LEN_PREFIX_FMT = "<I"


class IPCProtocolError(RuntimeError):
    """Raised when IPC framing, mmap header, or slot verification fails."""


def compute_mmap_size(slot_capacity: int) -> int:
    return HEADER_SIZE + NUM_SLOTS * (SLOT_HEADER_SIZE + slot_capacity)


def slot_offset(slot_index: int, slot_capacity: int) -> int:
    if slot_index not in (0, 1):
        raise IPCProtocolError(f"Invalid slot index: {slot_index}")
    return HEADER_SIZE + slot_index * (SLOT_HEADER_SIZE + slot_capacity)


class FrameMmapWriter:
    """Single-writer host side for the fixed-size 2-slot frame mmap file."""

    def __init__(self, path: Path, slot_capacity: int) -> None:
        if type(slot_capacity) is not int or not (MIN_SLOT_CAPACITY <= slot_capacity <= MAX_SLOT_CAPACITY):
            raise ValueError(f"slot_capacity must be an int in [{MIN_SLOT_CAPACITY}, {MAX_SLOT_CAPACITY}]")
        self.path = Path(path)
        self.slot_capacity = slot_capacity
        self.total_size = compute_mmap_size(self.slot_capacity)
        self._generation = 0
        self._next_slot = 0
        self._mm: mmap.mmap | None = None
        self._fd: int | None = os.open(str(self.path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(self._fd, self.total_size)
            self._mm = mmap.mmap(self._fd, self.total_size, access=mmap.ACCESS_WRITE)
            self._write_header(generation=0, active_slot=0, closed=0)
        except BaseException:
            if self._mm is not None:
                try:
                    self._mm.close()
                finally:
                    self._mm = None
            if self._fd is not None:
                try:
                    os.close(self._fd)
                finally:
                    self._fd = None
            raise

    def _write_header(self, *, generation: int, active_slot: int, closed: int) -> None:
        packed = struct.pack(_FILE_HEADER_FMT, IPC_MAGIC, IPC_VERSION, self.slot_capacity, generation, active_slot, closed)
        self._mm[0 : len(packed)] = packed

    def bump_generation(self) -> int:
        self._generation += 1
        self._write_header(generation=self._generation, active_slot=self._next_slot, closed=0)
        return self._generation

    @property
    def generation(self) -> int:
        return self._generation

    def write_frame(
        self,
        rgb_bytes: bytes,
        *,
        frame_id: int,
        width: int,
        height: int,
        monotonic_ns: int,
    ) -> tuple[int, int]:
        """Write raw RGB8 frame into the alternate slot and return (slot, generation)."""
        stride = width * 3
        expected = stride * height
        if len(rgb_bytes) != expected:
            raise IPCProtocolError(f"RGB8 byte length {len(rgb_bytes)} != width*height*3 ({expected})")
        if expected > self.slot_capacity:
            raise IPCProtocolError(f"Frame size {expected} exceeds mmap slot_capacity {self.slot_capacity}")

        slot = self._next_slot
        self._next_slot = 1 - self._next_slot
        gen = self._generation
        checksum = zlib.crc32(rgb_bytes) & 0xFFFFFFFF

        base = slot_offset(slot, self.slot_capacity)
        payload_start = base + SLOT_HEADER_SIZE
        self._mm[payload_start : payload_start + expected] = rgb_bytes

        slot_hdr = struct.pack(
            _SLOT_HEADER_FMT,
            gen,
            frame_id,
            monotonic_ns,
            checksum,
            width,
            height,
            stride,
            expected,
            PIXEL_FORMAT_RGB8,
        )
        self._mm[base : base + len(slot_hdr)] = slot_hdr
        self._write_header(generation=gen, active_slot=slot, closed=0)
        return slot, gen

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                try:
                    self._write_header(generation=self._generation, active_slot=0, closed=1)
                except Exception:
                    pass
                self._mm.close()  # type: ignore[union-attr]
            finally:
                self._mm = None
        if getattr(self, "_fd", None) is not None:
            try:
                os.close(self._fd)  # type: ignore[arg-type]
            finally:
                self._fd = None


class FrameMmapReader:
    """Strictly read-only worker side for the fixed-size 2-slot frame mmap file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        try:
            st = os.fstat(self._fd)
            if st.st_size < HEADER_SIZE:
                raise IPCProtocolError(f"Mmap file too small: {st.st_size} bytes")
            self._mm = mmap.mmap(self._fd, st.st_size, access=mmap.ACCESS_READ)
            magic, version, slot_capacity, _, _, _ = struct.unpack_from(_FILE_HEADER_FMT, self._mm, 0)
            if magic != IPC_MAGIC:
                raise IPCProtocolError(f"Invalid mmap magic: {magic!r}")
            if version != IPC_VERSION:
                raise IPCProtocolError(f"Unsupported mmap version: {version}")
            if not (MIN_SLOT_CAPACITY <= slot_capacity <= MAX_SLOT_CAPACITY):
                raise IPCProtocolError(
                    f"Mmap slot_capacity {slot_capacity} outside [{MIN_SLOT_CAPACITY}, {MAX_SLOT_CAPACITY}]"
                )
            expected_total = compute_mmap_size(slot_capacity)
            if st.st_size != expected_total:
                raise IPCProtocolError(f"Mmap file size {st.st_size} != expected {expected_total}")
            self.slot_capacity = slot_capacity
        except BaseException:
            if getattr(self, "_mm", None) is not None:
                self._mm.close()
            os.close(self._fd)
            raise

    def read_slot(
        self,
        *,
        slot: int,
        expected_generation: int,
        expected_frame_id: int,
        expected_width: int,
        expected_height: int,
    ) -> tuple[bytes, int]:
        """Validate slot metadata + CRC32 and return (rgb_bytes, monotonic_ns)."""
        base = slot_offset(slot, self.slot_capacity)
        gen, frame_id, monotonic_ns, checksum, width, height, stride, payload_len, pixfmt = struct.unpack_from(
            _SLOT_HEADER_FMT, self._mm, base
        )
        if gen != expected_generation:
            raise IPCProtocolError(f"Slot generation mismatch: slot={gen}, expected={expected_generation}")
        if frame_id != expected_frame_id:
            raise IPCProtocolError(f"Slot frame_id mismatch: slot={frame_id}, expected={expected_frame_id}")
        if width != expected_width or height != expected_height or stride != width * 3:
            raise IPCProtocolError(
                f"Slot geometry mismatch: ({width}x{height}, stride={stride}) vs expected ({expected_width}x{expected_height})"
            )
        if pixfmt != PIXEL_FORMAT_RGB8:
            raise IPCProtocolError(f"Unsupported pixel format code: {pixfmt}")
        if payload_len != stride * height or payload_len > self.slot_capacity:
            raise IPCProtocolError(f"Invalid slot payload_len: {payload_len}")

        start = base + SLOT_HEADER_SIZE
        data = bytes(self._mm[start : start + payload_len])
        actual_crc = zlib.crc32(data) & 0xFFFFFFFF
        if actual_crc != checksum:
            raise IPCProtocolError(f"Slot CRC32 mismatch: actual={actual_crc:#x}, expected={checksum:#x}")
        return data, monotonic_ns

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            finally:
                self._mm = None
        if getattr(self, "_fd", None) is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None


def encode_json_frame(message: Mapping[str, Any], *, max_bytes: int = 256 * 1024) -> bytes:
    payload = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > max_bytes:
        raise IPCProtocolError(f"IPC message length {len(payload)} exceeds max_bytes {max_bytes}")
    return struct.pack(_LEN_PREFIX_FMT, len(payload)) + payload


def decode_json_payload(payload: bytes) -> dict[str, Any]:
    try:
        obj = json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise IPCProtocolError(f"Invalid UTF-8 JSON IPC payload: {exc}") from exc
    if not isinstance(obj, dict):
        raise IPCProtocolError("IPC message must be a JSON object")
    if obj.get("v") != IPC_VERSION:
        raise IPCProtocolError(f"Unsupported IPC message version: {obj.get('v')!r}")
    if not isinstance(obj.get("type"), str):
        raise IPCProtocolError("IPC message missing string 'type'")
    return obj


def write_json_frame(stream: BinaryIO, message: Mapping[str, Any], *, max_bytes: int = 256 * 1024) -> None:
    stream.write(encode_json_frame(message, max_bytes=max_bytes))
    stream.flush()


def read_json_frame(stream: BinaryIO, *, max_bytes: int = 256 * 1024) -> dict[str, Any] | None:
    hdr = stream.read(4)
    if not hdr:
        return None
    if len(hdr) < 4:
        raise IPCProtocolError("Truncated IPC length header")
    (length,) = struct.unpack(_LEN_PREFIX_FMT, hdr)
    if length == 0 or length > max_bytes:
        raise IPCProtocolError(f"Invalid IPC frame length {length} (max {max_bytes})")
    payload = stream.read(length)
    if len(payload) < length:
        raise IPCProtocolError("Truncated IPC JSON payload")
    return decode_json_payload(payload)


async def async_read_json_frame(
    reader: asyncio.StreamReader,
    *,
    max_bytes: int = 256 * 1024,
) -> dict[str, Any] | None:
    try:
        hdr = await reader.readexactly(4)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise IPCProtocolError("Truncated IPC length header") from exc
    (length,) = struct.unpack(_LEN_PREFIX_FMT, hdr)
    if length == 0 or length > max_bytes:
        raise IPCProtocolError(f"Invalid IPC frame length {length} (max {max_bytes})")
    try:
        payload = await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        raise IPCProtocolError("Truncated IPC JSON payload") from exc
    return decode_json_payload(payload)
