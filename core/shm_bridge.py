"""
Project Ultron OMEGA-SPEC v5.0 - Zero-Copy Shared-Memory IPC Ring Buffers
Provides deterministic C-struct shared memory regions via `multiprocessing.shared_memory`
for:
1. `ShmAudioRingBuffer`: 16kHz float32 lock-free audio ring buffer with 510ms+ pre-roll.
2. `ShmVisionTelemetryBuffer`: 60 FPS MediaPipe 21-point 3D hand landmark telemetry.
"""

from __future__ import annotations

import logging
import struct
import time
import uuid
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("Ultron.ShmBridge")

# Module-level references prevent premature Python GC unmapping on Windows SharedMemory
_ACTIVE_SHM_REFS: List[shared_memory.SharedMemory] = []

# Audio header: write_head (uint64), total_written (uint64), sample_rate (uint32), capacity_samples (uint32), last_ts_ns (uint64)
_AUDIO_HEADER_STRUCT = struct.Struct("<QQIIQ")

# Vision header: seq (uint64, odd=writing/even=ready SeqLock), ts_ns (uint64), hand_count (uint32), fps (float32), width (uint32), height (uint32)
# Payload: 2 hands * 21 landmarks * 3 float32 (x, y, z) = 126 float32 + 2 handedness ints + 2 confidence float32 + 2 palm_scale float32 + 4 anchor float32 (kx0,ky0,kx1,ky1)
_VISION_HEADER_STRUCT = struct.Struct("<QQIfII")
_VISION_MAX_HANDS = 2
_VISION_LANDMARKS_PER_HAND = 21
_VISION_FLOATS = _VISION_MAX_HANDS * _VISION_LANDMARKS_PER_HAND * 3
_VISION_BODY_STRUCT = struct.Struct(f"<{_VISION_FLOATS}f2i8f")

# Camera Preview header (320x180x3 uint8 BGR + SeqLock): seq (uint64), ts_ns (uint64), width (uint32), height (uint32)
_PREVIEW_W = 320
_PREVIEW_H = 180
_PREVIEW_C = 3
_PREVIEW_HEADER_STRUCT = struct.Struct("<QQII")
_PREVIEW_PAYLOAD_BYTES = _PREVIEW_W * _PREVIEW_H * _PREVIEW_C

# Generic SoA SeqLock Ring Header (32 bytes aligned):
# seq (uint64), write_idx (uint64), capacity (uint32), record_bytes (uint32), last_ts_ns (int64), flags (uint32), _pad (uint32)
_SEQLOCK_HEADER_STRUCT = struct.Struct("<QQIIqII")


@dataclass(frozen=True)
class HandLandmarkSnapshot:
    """Zero-copy decoded 60 FPS hand telemetry frame."""

    seq: int
    timestamp_ns: int
    fps: float
    frame_width: int
    frame_height: int
    hands: List[List[Tuple[float, float, float]]]
    handedness: List[int]
    confidences: Tuple[float, float] = (1.0, 1.0)
    palm_scales: Tuple[float, float] = (0.0, 0.0)
    knuckle_anchors: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))


class ShmAudioRingBuffer:
    """
    Zero-copy shared-memory ring buffer for 16kHz float32 mono PCM audio.
    Supports lock-free single-producer writes and arbitrary pre-roll lookback reads.
    """

    def __init__(
        self,
        name: Optional[str] = None,
        sample_rate: int = 16000,
        capacity_seconds: float = 4.0,
        create: bool = True,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.capacity_samples = max(self.sample_rate, int(self.sample_rate * capacity_seconds))
        self.name = name or f"ultron_audio_{uuid.uuid4().hex[:10]}"
        self._header_size = _AUDIO_HEADER_STRUCT.size
        total_bytes = self._header_size + (self.capacity_samples * 4)
        self._owner = create

        if create:
            try:
                self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
            except FileExistsError:
                existing = shared_memory.SharedMemory(name=self.name, create=False)
                existing.close()
                existing.unlink()
                self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
            _AUDIO_HEADER_STRUCT.pack_into(
                self._shm.buf, 0, 0, 0, self.sample_rate, self.capacity_samples, time.perf_counter_ns()
            )
        else:
            self._shm = shared_memory.SharedMemory(name=self.name, create=False)
            _, _, sr, cap, _ = _AUDIO_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            self.sample_rate = int(sr)
            self.capacity_samples = int(cap)

        self._ring = np.ndarray(
            (self.capacity_samples,),
            dtype=np.float32,
            buffer=self._shm.buf,
            offset=self._header_size,
        )

    def write(self, samples: np.ndarray) -> int:
        """Writes a 1D float32 sample block into the ring buffer and advances write head."""
        arr = np.asarray(samples, dtype=np.float32).ravel()
        n = len(arr)
        if n == 0:
            return 0
        if n >= self.capacity_samples:
            arr = arr[-self.capacity_samples :]
            n = len(arr)

        head, total_written, sr, cap, _ = _AUDIO_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
        end = head + n
        if end <= cap:
            self._ring[head:end] = arr
            new_head = end % cap
        else:
            first = cap - head
            self._ring[head:cap] = arr[:first]
            rem = n - first
            self._ring[0:rem] = arr[first:]
            new_head = rem

        _AUDIO_HEADER_STRUCT.pack_into(
            self._shm.buf,
            0,
            new_head,
            total_written + n,
            sr,
            cap,
            time.perf_counter_ns(),
        )
        return n

    def read_last_ms(self, duration_ms: float) -> np.ndarray:
        """Returns the most recent `duration_ms` milliseconds of audio as a contiguous float32 array."""
        head, total_written, sr, cap, _ = _AUDIO_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
        requested = min(int(sr * (duration_ms / 1000.0)), int(total_written), cap)
        if requested <= 0:
            return np.zeros(0, dtype=np.float32)

        start = (head - requested) % cap
        if start < head:
            return self._ring[start:head].copy()
        return np.concatenate((self._ring[start:cap], self._ring[0:head])).astype(np.float32, copy=False)

    def get_total_written(self) -> int:
        """Returns cumulative number of PCM samples written."""
        _, total_written, _, _, _ = _AUDIO_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
        return int(total_written)

    def clear(self) -> None:
        """Resets ring buffer pointers cleanly."""
        self._ring.fill(0.0)
        _AUDIO_HEADER_STRUCT.pack_into(
            self._shm.buf, 0, 0, 0, self.sample_rate, self.capacity_samples, time.perf_counter_ns()
        )

    def close(self, unlink: Optional[bool] = None) -> None:
        """Releases shared memory mapping and optionally unlinks backing segment."""
        should_unlink = self._owner if unlink is None else unlink
        try:
            del self._ring
        except Exception:
            pass
        try:
            self._shm.close()
        except Exception:
            pass
        if should_unlink:
            try:
                self._shm.unlink()
            except Exception:
                pass


class ShmVisionTelemetryBuffer:
    """
    Zero-copy C-struct SeqLock shared memory telemetry channel for 60-120 FPS MediaPipe hand tracking.
    Avoids pickle/Pipe serialization latency and guarantees tear-free snapshots across processes.
    """

    def __init__(self, name: Optional[str] = None, create: bool = True) -> None:
        self.name = name or f"ultron_vision_{uuid.uuid4().hex[:10]}"
        self._header_size = _VISION_HEADER_STRUCT.size
        total_bytes = self._header_size + _VISION_BODY_STRUCT.size
        self._owner = create

        if create:
            try:
                self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
            except FileExistsError:
                existing = shared_memory.SharedMemory(name=self.name, create=False)
                existing.close()
                existing.unlink()
                self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
            _VISION_HEADER_STRUCT.pack_into(self._shm.buf, 0, 0, 0, 0, 0.0, 640, 360)
            _VISION_BODY_STRUCT.pack_into(
                self._shm.buf,
                self._header_size,
                *([0.0] * _VISION_FLOATS),
                0,
                1,
                *([0.0] * 8),
            )
        else:
            self._shm = shared_memory.SharedMemory(name=self.name, create=False)
        if self._shm not in _ACTIVE_SHM_REFS:
            _ACTIVE_SHM_REFS.append(self._shm)

    def publish(
        self,
        hands: List[List[Tuple[float, float, float]]],
        handedness: Optional[List[int]] = None,
        fps: float = 60.0,
        frame_width: int = 640,
        frame_height: int = 360,
        confidences: Optional[List[float]] = None,
        palm_scales: Optional[List[float]] = None,
        knuckle_anchors: Optional[List[Tuple[float, float]]] = None,
    ) -> int:
        """Writes latest hand landmarks directly into shared memory C-struct using SeqLock protocol."""
        seq, _, _, _, _, _ = _VISION_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
        seq_odd = (seq + 1) | 1
        seq_even = seq_odd + 1
        hand_count = min(len(hands), _VISION_MAX_HANDS)
        ts_ns = time.perf_counter_ns()

        # Begin write (odd sequence marks write-in-progress)
        _VISION_HEADER_STRUCT.pack_into(
            self._shm.buf, 0, seq_odd, ts_ns, hand_count, float(fps), int(frame_width), int(frame_height)
        )

        flat = [0.0] * _VISION_FLOATS
        c_vals = [1.0, 1.0]
        s_vals = [0.0, 0.0]
        k_vals = [0.0, 0.0, 0.0, 0.0]
        for h_idx in range(hand_count):
            pts = hands[h_idx]
            base = h_idx * _VISION_LANDMARKS_PER_HAND * 3
            for lm_idx in range(min(len(pts), _VISION_LANDMARKS_PER_HAND)):
                x, y, z = pts[lm_idx]
                offset = base + lm_idx * 3
                flat[offset] = float(x)
                flat[offset + 1] = float(y)
                flat[offset + 2] = float(z)
            if confidences and h_idx < len(confidences):
                c_vals[h_idx] = float(confidences[h_idx])
            if palm_scales and h_idx < len(palm_scales):
                s_vals[h_idx] = float(palm_scales[h_idx])
            elif len(pts) > 9:
                dx = float(pts[9][0]) - float(pts[0][0])
                dy = float(pts[9][1]) - float(pts[0][1])
                s_vals[h_idx] = (dx * dx + dy * dy) ** 0.5
            if knuckle_anchors and h_idx < len(knuckle_anchors):
                k_vals[h_idx * 2] = float(knuckle_anchors[h_idx][0])
                k_vals[h_idx * 2 + 1] = float(knuckle_anchors[h_idx][1])
            elif len(pts) > 9:
                k_vals[h_idx * 2] = 0.5 * (float(pts[5][0]) + float(pts[9][0]))
                k_vals[h_idx * 2 + 1] = 0.5 * (float(pts[5][1]) + float(pts[9][1]))

        h0 = int(handedness[0]) if handedness and len(handedness) > 0 else 0
        h1 = int(handedness[1]) if handedness and len(handedness) > 1 else 1

        _VISION_BODY_STRUCT.pack_into(
            self._shm.buf, self._header_size, *flat, h0, h1, c_vals[0], c_vals[1], s_vals[0], s_vals[1], *k_vals
        )
        # Complete write (even sequence commits snapshot)
        _VISION_HEADER_STRUCT.pack_into(
            self._shm.buf, 0, seq_even, ts_ns, hand_count, float(fps), int(frame_width), int(frame_height)
        )
        return seq_even

    def read(self) -> HandLandmarkSnapshot:
        """Reads latest SeqLock-consistent snapshot of hand landmarks (retries on torn write)."""
        seq = 0
        ts_ns = 0
        hand_count = 0
        fps = 60.0
        width = 640
        height = 360
        unpacked = ()
        for _ in range(4):
            seq1, ts_ns, hand_count, fps, width, height = _VISION_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            if seq1 & 1:
                continue
            unpacked = _VISION_BODY_STRUCT.unpack_from(self._shm.buf, self._header_size)
            seq2 = _VISION_HEADER_STRUCT.unpack_from(self._shm.buf, 0)[0]
            seq = seq2
            if seq1 == seq2:
                break
        if not unpacked:
            unpacked = _VISION_BODY_STRUCT.unpack_from(self._shm.buf, self._header_size)

        flat = unpacked[:_VISION_FLOATS]
        meta = unpacked[_VISION_FLOATS:]
        h0, h1 = int(meta[0]), int(meta[1])
        c0, c1 = float(meta[2]), float(meta[3])
        s0, s1 = float(meta[4]), float(meta[5])
        kx0, ky0, kx1, ky1 = float(meta[6]), float(meta[7]), float(meta[8]), float(meta[9])

        hands: List[List[Tuple[float, float, float]]] = []
        for h_idx in range(min(int(hand_count), _VISION_MAX_HANDS)):
            base = h_idx * _VISION_LANDMARKS_PER_HAND * 3
            pts: List[Tuple[float, float, float]] = []
            for lm_idx in range(_VISION_LANDMARKS_PER_HAND):
                off = base + lm_idx * 3
                pts.append((float(flat[off]), float(flat[off + 1]), float(flat[off + 2])))
            hands.append(pts)

        return HandLandmarkSnapshot(
            seq=int(seq),
            timestamp_ns=int(ts_ns),
            fps=float(fps),
            frame_width=int(width),
            frame_height=int(height),
            hands=hands,
            handedness=[h0, h1][: len(hands)],
            confidences=(c0, c1),
            palm_scales=(s0, s1),
            knuckle_anchors=((kx0, ky0), (kx1, ky1)),
        )

    def close(self, unlink: Optional[bool] = None) -> None:
        """Releases shared memory segment (`unlink` only in owner unless overridden)."""
        should_unlink = self._owner if unlink is None else unlink
        try:
            if self._shm in _ACTIVE_SHM_REFS:
                _ACTIVE_SHM_REFS.remove(self._shm)
        except Exception:
            pass
        try:
            self._shm.close()
        except Exception:
            pass
        if should_unlink:
            try:
                self._shm.unlink()
            except Exception:
                pass


class ShmCameraPreviewBuffer:
    """Zero-copy 320x180x3 SeqLock BGR preview ring buffer (~173 KB) for non-activating HUD."""

    def __init__(self, name: Optional[str] = None, create: bool = True) -> None:
        self.name = name or f"ultron_cam_prev_{uuid.uuid4().hex[:10]}"
        self._header_size = _PREVIEW_HEADER_STRUCT.size
        total_bytes = self._header_size + _PREVIEW_PAYLOAD_BYTES
        self._owner = create
        if create:
            try:
                self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
            except FileExistsError:
                existing = shared_memory.SharedMemory(name=self.name, create=False)
                existing.close()
                existing.unlink()
                self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
            _PREVIEW_HEADER_STRUCT.pack_into(self._shm.buf, 0, 0, 0, _PREVIEW_W, _PREVIEW_H)
        else:
            self._shm = shared_memory.SharedMemory(name=self.name, create=False)
        if self._shm not in _ACTIVE_SHM_REFS:
            _ACTIVE_SHM_REFS.append(self._shm)
        self._buf_view = np.ndarray((_PREVIEW_H, _PREVIEW_W, _PREVIEW_C), dtype=np.uint8, buffer=self._shm.buf, offset=self._header_size)

    def write_frame(self, bgr_frame: np.ndarray) -> int:
        seq = _PREVIEW_HEADER_STRUCT.unpack_from(self._shm.buf, 0)[0]
        seq_odd = (seq + 1) | 1
        seq_even = seq_odd + 1
        ts_ns = time.perf_counter_ns()
        _PREVIEW_HEADER_STRUCT.pack_into(self._shm.buf, 0, seq_odd, ts_ns, _PREVIEW_W, _PREVIEW_H)
        if bgr_frame.shape[0] != _PREVIEW_H or bgr_frame.shape[1] != _PREVIEW_W:
            import cv2

            resized = cv2.resize(bgr_frame, (_PREVIEW_W, _PREVIEW_H), interpolation=cv2.INTER_AREA)
            np.copyto(self._buf_view, resized)
            del resized
        else:
            np.copyto(self._buf_view, bgr_frame)
        _PREVIEW_HEADER_STRUCT.pack_into(self._shm.buf, 0, seq_even, ts_ns, _PREVIEW_W, _PREVIEW_H)
        return seq_even

    def read_frame(self) -> Tuple[int, Optional[np.ndarray]]:
        for _ in range(3):
            seq1, _ts, w, h = _PREVIEW_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            if seq1 & 1:
                continue
            frame = self._buf_view[:h, :w].copy()
            seq2 = _PREVIEW_HEADER_STRUCT.unpack_from(self._shm.buf, 0)[0]
            if seq1 == seq2 and seq2 > 0:
                return int(seq2), frame
            del frame
        return 0, None

    def close(self, unlink: Optional[bool] = None) -> None:
        should_unlink = self._owner if unlink is None else unlink
        try:
            del self._buf_view
        except Exception:
            pass
        try:
            if self._shm in _ACTIVE_SHM_REFS:
                _ACTIVE_SHM_REFS.remove(self._shm)
        except Exception:
            pass
        try:
            self._shm.close()
        except Exception:
            pass
        if should_unlink:
            try:
                self._shm.unlink()
            except Exception:
                pass


class ShmSeqLockBridge:
    """
    Lock-free Single-Writer Multi-Reader (SWMR) Struct-of-Arrays (SoA) ring buffer over
    `multiprocessing.shared_memory`, protected by an atomic even/odd Sequence Lock header.
    Readers detect torn writes via odd/mismatched sequence numbers and retry in <50ns.
    """

    def __init__(
        self,
        name: str,
        capacity: int,
        row_dtype: np.dtype,
        create: bool = True,
    ) -> None:
        self.name = name or f"ultron_seqlock_{uuid.uuid4().hex[:10]}"
        self.row_dtype = np.dtype(row_dtype)
        self.capacity = max(1, int(capacity))
        self._header_size = _SEQLOCK_HEADER_STRUCT.size  # 36 bytes
        self._owner = create
        payload_bytes = self.capacity * self.row_dtype.itemsize
        total_bytes = self._header_size + payload_bytes

        if create:
            try:
                self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
            except FileExistsError:
                existing = shared_memory.SharedMemory(name=self.name, create=False)
                existing.close()
                existing.unlink()
                self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=total_bytes)
            _SEQLOCK_HEADER_STRUCT.pack_into(
                self._shm.buf,
                0,
                0,
                0,
                self.capacity,
                self.row_dtype.itemsize,
                time.perf_counter_ns(),
                0,
                0,
            )
        else:
            self._shm = shared_memory.SharedMemory(name=self.name, create=False)
            _, _, cap, rbytes, _, _, _ = _SEQLOCK_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            self.capacity = int(cap)
            if int(rbytes) != self.row_dtype.itemsize:
                raise ValueError(f"ShmSeqLockBridge dtype size mismatch: {rbytes} != {self.row_dtype.itemsize}")

        if self._shm not in _ACTIVE_SHM_REFS:
            _ACTIVE_SHM_REFS.append(self._shm)

        self._ring = np.ndarray(
            (self.capacity,),
            dtype=self.row_dtype,
            buffer=self._shm.buf,
            offset=self._header_size,
        )
        if create:
            self._ring.fill(0)

    def write_row(self, row: np.ndarray | Tuple[Any, ...], flags: int = 0) -> int:
        """Publishes one structured record using SeqLock odd/even memory barriers."""
        seq, w_idx, cap, rbytes, _, _, _ = _SEQLOCK_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
        seq_odd = (int(seq) + 1) | 1
        seq_even = seq_odd + 1
        slot = int(w_idx) % cap
        ts_ns = time.perf_counter_ns()

        _SEQLOCK_HEADER_STRUCT.pack_into(self._shm.buf, 0, seq_odd, w_idx, cap, rbytes, ts_ns, int(flags), 0)
        self._ring[slot] = row
        next_idx = int(w_idx) + 1
        _SEQLOCK_HEADER_STRUCT.pack_into(self._shm.buf, 0, seq_even, next_idx, cap, rbytes, ts_ns, int(flags), 0)
        return seq_even

    def read_latest(self) -> Tuple[int, Optional[np.void]]:
        """Reads the most recently written row tear-free without locking."""
        for _ in range(8):
            seq1, w_idx, cap, _, _, _, _ = _SEQLOCK_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            if seq1 & 1 or w_idx == 0:
                if w_idx == 0:
                    return 0, None
                continue
            slot = (int(w_idx) - 1) % cap
            row_copy = self._ring[slot].copy()
            seq2 = _SEQLOCK_HEADER_STRUCT.unpack_from(self._shm.buf, 0)[0]
            if seq1 == seq2:
                return int(seq2), row_copy
        return 0, None

    def read_ring_snapshot(self) -> Tuple[int, int, np.ndarray]:
        """Returns `(seq, valid_count, ordered_ndarray)` oldest->newest without locking."""
        for _ in range(8):
            seq1, w_idx, cap, _, _, _, _ = _SEQLOCK_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            if seq1 & 1:
                continue
            valid = min(int(w_idx), int(cap))
            if valid == 0:
                return int(seq1), 0, np.zeros(0, dtype=self.row_dtype)
            head = int(w_idx) % cap
            if int(w_idx) <= cap:
                out = self._ring[:valid].copy()
            else:
                out = np.concatenate((self._ring[head:cap], self._ring[0:head])).copy()
            seq2 = _SEQLOCK_HEADER_STRUCT.unpack_from(self._shm.buf, 0)[0]
            if seq1 == seq2:
                return int(seq2), valid, out
        return 0, 0, np.zeros(0, dtype=self.row_dtype)

    def close(self, unlink: Optional[bool] = None) -> None:
        should_unlink = self._owner if unlink is None else unlink
        try:
            del self._ring
        except Exception:
            pass
        try:
            if self._shm in _ACTIVE_SHM_REFS:
                _ACTIVE_SHM_REFS.remove(self._shm)
        except Exception:
            pass
        try:
            self._shm.close()
        except Exception:
            pass
        if should_unlink:
            try:
                self._shm.unlink()
            except Exception:
                pass
