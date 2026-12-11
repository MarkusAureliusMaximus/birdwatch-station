"""POSIX shared-memory frame reader for kinect_grabber (1080p RGBX double-buffer)."""

from __future__ import annotations

import logging
import mmap
import os
import struct
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

# Must match scripts/kinect_shm.h
BWK_SHM_PATH = "/dev/shm/birdwatch_kinect_v2"
BWK_MAGIC = 0x32574B42
BWK_VERSION = 1
BWK_HEADER_SIZE = 256
BWK_MAX_W = 1920
BWK_MAX_H = 1080
BWK_BPP = 4
BWK_SLOT_BYTES = BWK_MAX_W * BWK_MAX_H * BWK_BPP
BWK_SHM_BYTES = BWK_HEADER_SIZE + 2 * BWK_SLOT_BYTES
BWK_FMT_RGBX = 1
BWK_FMT_IR_GRAY = 2
# libfreenect2 Color frame is stored as B,G,R,X on this platform (OpenCV-native).
# If red objects look blue, we had RGBX interpretation inverted.

# struct layout (first 48 bytes used; rest reserved)
# magic, version, width, height, stride, format, active_slot, frame_seq,
# timestamp (double), writer_pid, flags
_HDR = struct.Struct("<IIIIIIII d II")


@dataclass
class ShmFrame:
    bgr: np.ndarray
    frame_seq: int
    timestamp: float
    width: int
    height: int
    format: int


class KinectShmReader:
    def __init__(self, path: str = BWK_SHM_PATH) -> None:
        self.path = path
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._last_seq = 0
        self._open()

    def _open(self) -> None:
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"shm not ready: {self.path}")
        self._fd = os.open(self.path, os.O_RDONLY)
        self._mm = mmap.mmap(self._fd, BWK_SHM_BYTES, access=mmap.ACCESS_READ)
        magic, ver = struct.unpack_from("<II", self._mm, 0)
        if magic != BWK_MAGIC:
            raise RuntimeError(f"bad shm magic {magic:#x}")
        if ver != BWK_VERSION:
            log.warning("shm version %s (expected %s)", ver, BWK_VERSION)
        log.info("Attached Kinect shm %s", self.path)

    def close(self) -> None:
        """Release mmap + fd. Safe to call multiple times."""
        mm = self._mm
        self._mm = None
        fd = self._fd
        self._fd = None
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        if fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass

    def __enter__(self) -> KinectShmReader:
        return self

    def __exit__(self, *a) -> None:
        self.close()

    def poll(self) -> ShmFrame | None:
        """Return a new frame if seq advanced, else None."""
        if self._mm is None:
            return None
        # Read header twice for torn-write protection
        h1 = self._read_header()
        if h1 is None:
            return None
        magic, ver, w, h, stride, fmt, slot, seq, ts, pid, flags = h1
        if seq == 0:
            return None  # writer not publishing yet
        if seq == self._last_seq:
            return None
        if w == 0 or h == 0 or w > BWK_MAX_W or h > BWK_MAX_H:
            return None
        slot = slot & 1
        off = BWK_HEADER_SIZE + slot * BWK_SLOT_BYTES
        # Zero-copy view into mmap, then one BGR materialize for OpenCV
        try:
            rgbx = np.ndarray((h, w, 4), dtype=np.uint8, buffer=self._mm, offset=off)
        except TypeError:
            # older numpy / non-writable buffer path
            need = stride * h
            rgbx = np.frombuffer(self._mm[off : off + need], dtype=np.uint8).reshape(
                (h, w, 4)
            )
        h2 = self._read_header()
        if h2 is None or h2[7] != seq:
            return None
        self._last_seq = seq
        # Kinect v2 via libfreenect2: color bytes are B,G,R,X (BGRX) for OpenCV.
        # Take first 3 channels as BGR — do NOT R/B swap (that makes red feeders look blue).
        bgr = np.ascontiguousarray(rgbx[:, :, :3])
        return ShmFrame(
            bgr=bgr,
            frame_seq=seq,
            timestamp=ts,
            width=w,
            height=h,
            format=fmt,
        )

    def _read_header(self):
        assert self._mm is not None
        data = self._mm[0 : _HDR.size]
        magic, ver, w, h, stride, fmt, slot, seq, ts, pid, flags = _HDR.unpack(data)
        if magic != BWK_MAGIC:
            return None
        return magic, ver, w, h, stride, fmt, slot, seq, ts, pid, flags

    def wait_open(self, timeout: float = 15.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if os.path.exists(self.path):
                try:
                    if self._mm is None:
                        self._open()
                    return True
                except Exception:
                    time.sleep(0.1)
            time.sleep(0.05)
        return False


# --- Depth shm (native 512x424 + color-aligned 480x270, uint16 mm) ---
BWK_DEPTH_SHM_PATH = "/dev/shm/birdwatch_kinect_depth"
BWK_DEPTH_MAGIC = 0x44574B42
BWK_DEPTH_VERSION = 1
BWK_DEPTH_HEADER = 64
BWK_DEPTH_NW = 512
BWK_DEPTH_NH = 424
BWK_DEPTH_AW = 480
BWK_DEPTH_AH = 270
BWK_DEPTH_NATIVE_BYTES = BWK_DEPTH_NW * BWK_DEPTH_NH * 2
BWK_DEPTH_ALIGN_BYTES = BWK_DEPTH_AW * BWK_DEPTH_AH * 2
BWK_DEPTH_SHM_BYTES = BWK_DEPTH_HEADER + BWK_DEPTH_NATIVE_BYTES + BWK_DEPTH_ALIGN_BYTES
_DEPTH_HDR = struct.Struct("<IIIIIIII d II")


@dataclass
class DepthShmFrame:
    native: np.ndarray  # uint16 mm, 512x424
    aligned: np.ndarray | None  # uint16 mm, 480x270 color space (or None)
    frame_seq: int
    timestamp: float
    has_aligned: bool


class DepthShmReader:
    """Read Kinect v2 depth published by kinect_grabber --depth 1."""

    def __init__(self, path: str = BWK_DEPTH_SHM_PATH) -> None:
        self.path = path
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._last_seq = 0
        self._open()

    def _open(self) -> None:
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"depth shm not ready: {self.path}")
        self._fd = os.open(self.path, os.O_RDONLY)
        size = os.path.getsize(self.path)
        if size < BWK_DEPTH_SHM_BYTES:
            raise RuntimeError(f"depth shm too small ({size})")
        self._mm = mmap.mmap(self._fd, BWK_DEPTH_SHM_BYTES, access=mmap.ACCESS_READ)
        magic, ver = struct.unpack_from("<II", self._mm, 0)
        if magic != BWK_DEPTH_MAGIC:
            raise RuntimeError(f"bad depth shm magic {magic:#x}")
        if ver != BWK_DEPTH_VERSION:
            log.warning("depth shm version %s (expected %s)", ver, BWK_DEPTH_VERSION)
        log.info("Attached Kinect depth shm %s", self.path)

    def close(self) -> None:
        mm = self._mm
        self._mm = None
        fd = self._fd
        self._fd = None
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        if fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass

    def poll(self) -> DepthShmFrame | None:
        if self._mm is None:
            return None
        h1 = self._read_header()
        if h1 is None:
            return None
        _magic, _ver, nw, nh, aw, ah, seq, flags, ts, _pid, _r0 = h1
        if seq == 0 or seq == self._last_seq:
            return None
        nw = int(nw or BWK_DEPTH_NW)
        nh = int(nh or BWK_DEPTH_NH)
        aw = int(aw or BWK_DEPTH_AW)
        ah = int(ah or BWK_DEPTH_AH)
        if nw <= 0 or nh <= 0 or nw > BWK_DEPTH_NW or nh > BWK_DEPTH_NH:
            return None
        off_n = BWK_DEPTH_HEADER
        try:
            native = np.ndarray(
                (nh, nw), dtype=np.uint16, buffer=self._mm, offset=off_n
            ).copy()
        except Exception:
            return None
        aligned = None
        has_aligned = bool(flags & 1)
        if has_aligned and aw > 0 and ah > 0:
            off_a = BWK_DEPTH_HEADER + BWK_DEPTH_NATIVE_BYTES
            try:
                aligned = np.ndarray(
                    (ah, aw), dtype=np.uint16, buffer=self._mm, offset=off_a
                ).copy()
            except Exception:
                aligned = None
                has_aligned = False
        h2 = self._read_header()
        if h2 is None or h2[6] != seq:
            return None
        self._last_seq = seq
        return DepthShmFrame(
            native=native,
            aligned=aligned,
            frame_seq=int(seq),
            timestamp=float(ts),
            has_aligned=has_aligned,
        )

    def _read_header(self):
        assert self._mm is not None
        data = self._mm[0 : _DEPTH_HDR.size]
        unpacked = _DEPTH_HDR.unpack(data)
        if unpacked[0] != BWK_DEPTH_MAGIC:
            return None
        return unpacked

    def wait_open(self, timeout: float = 15.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if os.path.exists(self.path):
                try:
                    if self._mm is None:
                        self._open()
                    return True
                except Exception:
                    time.sleep(0.1)
            time.sleep(0.05)
        return False
