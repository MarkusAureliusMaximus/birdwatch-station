"""Lock-friendly circular buffers for continuous high-quality capture."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Generic, Iterable, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass(slots=True)
class TimedItem(Generic[T]):
    t: float
    item: T


class RingBuffer(Generic[T]):
    """Time-aware ring of items with max duration (seconds)."""

    def __init__(self, max_duration_sec: float) -> None:
        self.max_duration = float(max_duration_sec)
        self._q: Deque[TimedItem[T]] = deque()
        self._lock = threading.RLock()

    def append(self, item: T, t: float | None = None) -> None:
        now = time.time() if t is None else t
        with self._lock:
            self._q.append(TimedItem(now, item))
            self._trim(now)

    def _trim(self, now: float) -> None:
        cutoff = now - self.max_duration
        while self._q and self._q[0].t < cutoff:
            self._q.popleft()

    def latest(self) -> TimedItem[T] | None:
        with self._lock:
            return self._q[-1] if self._q else None

    def snapshot(self) -> list[TimedItem[T]]:
        with self._lock:
            return list(self._q)

    def window(self, start_t: float, end_t: float) -> list[TimedItem[T]]:
        with self._lock:
            return [x for x in self._q if start_t <= x.t <= end_t]

    def duration_filled(self) -> float:
        with self._lock:
            if len(self._q) < 2:
                return 0.0
            return self._q[-1].t - self._q[0].t

    def __len__(self) -> int:
        with self._lock:
            return len(self._q)


class AudioRingBuffer:
    """Contiguous sample ring for multi-channel PCM (int32/float32)."""

    def __init__(
        self,
        sample_rate: int,
        channels: int,
        duration_sec: float,
        dtype: np.dtype | str = np.int32,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.capacity = int(sample_rate * duration_sec)
        self.dtype = np.dtype(dtype)
        self._buf = np.zeros((self.capacity, channels), dtype=self.dtype)
        self._write = 0
        self._filled = 0
        self._end_time = time.time()
        self._lock = threading.RLock()

    def write(self, block: np.ndarray, end_time: float | None = None) -> None:
        if block.ndim == 1:
            block = block.reshape(-1, 1)
        if block.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} ch, got {block.shape[1]}")
        block = np.ascontiguousarray(block, dtype=self.dtype)
        n = block.shape[0]
        with self._lock:
            self._end_time = end_time if end_time is not None else time.time()
            if n >= self.capacity:
                self._buf[:] = block[-self.capacity :]
                self._write = 0
                self._filled = self.capacity
                return
            end = self._write + n
            if end <= self.capacity:
                self._buf[self._write : end] = block
            else:
                first = self.capacity - self._write
                self._buf[self._write :] = block[:first]
                self._buf[: n - first] = block[first:]
            self._write = (self._write + n) % self.capacity
            self._filled = min(self.capacity, self._filled + n)

    def read_last_seconds(self, seconds: float) -> tuple[np.ndarray, float]:
        """Return (samples[n, ch], end_time)."""
        n = min(self.capacity, int(seconds * self.sample_rate))
        with self._lock:
            if self._filled == 0 or n <= 0:
                return np.zeros((0, self.channels), dtype=self.dtype), self._end_time
            n = min(n, self._filled)
            start = (self._write - n) % self.capacity
            if start + n <= self.capacity:
                out = self._buf[start : start + n].copy()
            else:
                first = self.capacity - start
                out = np.concatenate(
                    [self._buf[start:], self._buf[: n - first]], axis=0
                )
            return out, self._end_time

    def read_window(self, start_t: float, end_t: float) -> np.ndarray:
        """Best-effort extract by absolute time using end_time alignment."""
        with self._lock:
            if self._filled == 0:
                return np.zeros((0, self.channels), dtype=self.dtype)
            filled_sec = self._filled / self.sample_rate
            buf_start = self._end_time - filled_sec
            a = max(start_t, buf_start)
            b = min(end_t, self._end_time)
            if b <= a:
                return np.zeros((0, self.channels), dtype=self.dtype)
            # samples from end
            offset_end = int(round((self._end_time - b) * self.sample_rate))
            n = int(round((b - a) * self.sample_rate))
            n = max(0, min(n, self._filled - offset_end))
            if n == 0:
                return np.zeros((0, self.channels), dtype=self.dtype)
            end_idx = (self._write - offset_end) % self.capacity
            start_idx = (end_idx - n) % self.capacity
            if start_idx + n <= self.capacity:
                return self._buf[start_idx : start_idx + n].copy()
            first = self.capacity - start_idx
            return np.concatenate(
                [self._buf[start_idx:], self._buf[: n - first]], axis=0
            )

    @property
    def filled_seconds(self) -> float:
        with self._lock:
            return self._filled / self.sample_rate
