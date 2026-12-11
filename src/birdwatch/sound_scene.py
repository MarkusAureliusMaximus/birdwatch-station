"""YAMNet local environmental sound classifier (dog, door, speech, birds, …)."""

from __future__ import annotations

import csv
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Hard day rejects — only classes that are reliable on outdoor Kinect mics.
# (Music/Vehicle false-positive a lot on quiet outdoor noise; do not hard-block those.)
_REJECT_DAY = {
    # pets / mammals (core false-log problem)
    "dog": "mammal",
    "bark": "mammal",
    "bow-wow": "mammal",
    "yip": "mammal",
    "howl": "mammal",
    "growling": "mammal",
    "canid": "mammal",
    "cat": "mammal",
    "meow": "mammal",
    "purr": "mammal",
    # human voice / cough (user asked these off the bird feed)
    "speech": "human",
    "conversation": "human",
    "narration": "human",
    "whispering": "human",
    "shout": "human",
    "screaming": "human",
    "laughter": "human",
    "cough": "human",
    "throat clearing": "human",
    "sneeze": "human",
    "snoring": "human",
    # door / impact (core false-log problem)
    "door": "mechanical",
    "slam": "mechanical",
    "knock": "mechanical",
    "thump": "mechanical",
    "thud": "mechanical",
    "bang": "mechanical",
    "smash": "mechanical",
    "crash": "mechanical",
    "breaking": "mechanical",
    "glass": "mechanical",
    "gunshot": "mechanical",
    "explosion": "mechanical",
    "fireworks": "mechanical",
    "hammer": "mechanical",
    "power tool": "mechanical",
    "drill": "mechanical",
    "chainsaw": "mechanical",
    "lawn mower": "mechanical",
    "siren": "mechanical",
    "alarm": "mechanical",
}

# Soft labels only (shown in gallery; never outrank BirdNET species alone)
_SOFT_SCENE = {
    "singing": "human",
    "crowd": "human",
    "footsteps": "human",
    "engine": "mechanical",
    "vehicle": "mechanical",
    "car": "mechanical",
    "truck": "mechanical",
    "motorcycle": "mechanical",
    "aircraft": "mechanical",
    "helicopter": "mechanical",
    "train": "mechanical",
    "music": "mechanical",
    "rain": "other",
    "thunder": "other",
    "wind": "other",
    "white noise": "other",
}

_BIRD_HINTS = (
    "bird",
    "bird vocalization",
    "bird call",
    "bird song",
    "chirp",
    "squawk",
    "pigeon",
    "dove",
    "crow",
    "caw",
    "owl",
    "goose",
    "duck",
    "chicken",
    "rooster",
    "turkey",
    "peacock",
    "fowl",
)


@dataclass(slots=True)
class SceneHit:
    label: str
    confidence: float
    kind: str  # bird | mammal | human | mechanical | other | unknown
    is_bird: bool
    reject_day: bool


class YamnetSceneClassifier:
    """
    Google YAMNet (AudioSet, TFLite) — runs fully offline once models/ is populated.

    Used as a day gate to reject dog / door / speech / engines even when the
    spectral heuristic mis-labels them as bird-like.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        class_map_path: Path | None = None,
        *,
        min_score: float = 0.15,
    ) -> None:
        self.min_score = min_score
        self._interp = None
        self._input_details = None
        self._output_details = None
        self._labels: list[str] = []
        self._lock = threading.Lock()
        self._ok = False
        self._load(model_path, class_map_path)

    @property
    def available(self) -> bool:
        return self._ok

    def _load(self, model_path: Path | None, class_map_path: Path | None) -> None:
        root = Path(__file__).resolve().parents[2]
        models = root / "models"
        mp = model_path or (models / "yamnet.tflite")
        cp = class_map_path or (models / "yamnet_class_map.csv")
        if not mp.is_file() or not cp.is_file():
            log.warning(
                "YAMNet models missing (%s / %s) — scene gate disabled",
                mp,
                cp,
            )
            return
        try:
            import tensorflow as tf  # noqa: F401
            from tensorflow.lite.python.interpreter import Interpreter
        except Exception:
            try:
                from tflite_runtime.interpreter import Interpreter  # type: ignore
            except Exception as e:
                log.warning("YAMNet: no TFLite interpreter (%s)", e)
                return
        try:
            self._labels = _read_class_map(cp)
            interp = Interpreter(model_path=str(mp), num_threads=2)
            interp.allocate_tensors()
            self._interp = interp
            self._input_details = interp.get_input_details()
            self._output_details = interp.get_output_details()
            self._ok = True
            log.info(
                "Sound scene: YAMNet TFLite (%d classes) ready",
                len(self._labels),
            )
        except Exception:
            log.exception("YAMNet load failed")
            self._ok = False

    def classify_mono(
        self, mono: np.ndarray, sample_rate: int, *, top_k: int = 8
    ) -> list[SceneHit]:
        if not self._ok or self._interp is None:
            return []
        mono = np.asarray(mono, dtype=np.float32).ravel()
        if mono.size < int(sample_rate * 0.2):
            return []
        # Peak normalize for outdoor quiet mics
        peak = float(np.max(np.abs(mono)) + 1e-9)
        mono = mono / peak
        wave = _resample_mono(mono, sample_rate, 16000)
        # YAMNet expects ~0.96s frames of 15600 samples @ 16 kHz; pad/trim to multiple
        frame = 15600
        if wave.size < frame:
            wave = np.pad(wave, (0, frame - wave.size))
        # Average scores over non-overlapping frames (clip is usually 3–8s)
        scores_acc: np.ndarray | None = None
        n_frames = 0
        with self._lock:
            for start in range(0, max(1, wave.size - frame + 1), frame):
                chunk = wave[start : start + frame]
                if chunk.size < frame:
                    chunk = np.pad(chunk, (0, frame - chunk.size))
                try:
                    scores = self._run_frame(chunk)
                except Exception:
                    log.exception("YAMNet frame failed")
                    continue
                if scores_acc is None:
                    scores_acc = scores.astype(np.float64)
                else:
                    scores_acc += scores
                n_frames += 1
                if n_frames >= 8:  # cap CPU on long clips
                    break
        if scores_acc is None or n_frames == 0:
            return []
        scores_acc /= float(n_frames)
        order = np.argsort(scores_acc)[::-1]
        hits: list[SceneHit] = []
        for idx in order[: max(top_k, 12)]:
            conf = float(scores_acc[idx])
            if conf < self.min_score:
                break
            label = self._labels[int(idx)] if int(idx) < len(self._labels) else f"cls_{idx}"
            kind, is_bird, reject = _map_label(label)
            hits.append(
                SceneHit(
                    label=label,
                    confidence=conf,
                    kind=kind,
                    is_bird=is_bird,
                    reject_day=reject,
                )
            )
        return hits[:top_k]

    def _run_frame(self, waveform_16k: np.ndarray) -> np.ndarray:
        assert self._interp is not None and self._input_details is not None
        assert self._output_details is not None
        inp = self._input_details[0]
        # waveform shape (n,) float32
        x = np.asarray(waveform_16k, dtype=np.float32)
        # Some builds want [1, n]
        shape = inp["shape"]
        if len(shape) == 2:
            x = x.reshape(1, -1)
        self._interp.set_tensor(inp["index"], x)
        self._interp.invoke()
        # Outputs: scores, embeddings, log_mel — scores first for classification tflite
        out0 = self._interp.get_tensor(self._output_details[0]["index"])
        scores = np.asarray(out0, dtype=np.float32).reshape(-1)
        # If multi-frame internal, average
        if scores.size > len(self._labels) and len(self._labels) > 0:
            n = len(self._labels)
            if scores.size % n == 0:
                scores = scores.reshape(-1, n).mean(axis=0)
        return scores

    def day_should_reject(
        self, mono: np.ndarray, sample_rate: int, *, thr: float = 0.22
    ) -> tuple[bool, list[SceneHit]]:
        """
        True if a non-bird scene class is confident enough to block day save.
        Bird / animal vocalization classes do not block.
        """
        hits = self.classify_mono(mono, sample_rate, top_k=6)
        if not hits:
            return False, []
        top = hits[0]
        # Speech/cough need a higher bar — they false-positive on quiet outdoor hiss
        human_thr = max(float(thr), 0.42)
        if top.kind == "human" and top.reject_day and top.confidence >= human_thr:
            return True, hits
        # Strong reject class on top (dog / door / bang)
        if top.reject_day and top.kind != "human" and top.confidence >= thr:
            return True, hits
        # Any reject class that outranks bird-ish classes
        birdish = [h for h in hits if h.is_bird]
        rejectish = [h for h in hits if h.reject_day and h.confidence >= thr * 0.85]
        if rejectish and (
            not birdish or rejectish[0].confidence >= birdish[0].confidence * 0.9
        ):
            return True, hits
        return False, hits


def _read_class_map(path: Path) -> list[str]:
    labels: list[str] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # columns: index, mid, display_name
        for row in reader:
            name = row.get("display_name") or row.get("displayName") or ""
            if not name and len(row) >= 3:
                name = list(row.values())[2]
            labels.append(str(name).strip() or f"class_{len(labels)}")
    return labels


def _map_label(label: str) -> tuple[str, bool, bool]:
    """Return (kind, is_bird, reject_day)."""
    low = label.lower().strip()
    if any(h in low for h in _BIRD_HINTS):
        return "bird", True, False
    for frag, kind in _REJECT_DAY.items():
        if frag in low:
            return kind, False, True
    for frag, kind in _SOFT_SCENE.items():
        if frag in low:
            # Soft: annotate only — do not hard-block day bird saves
            return kind, False, False
    if any(x in low for x in ("silence", "quiet", "noise", "environmental")):
        return "other", False, False
    return "unknown", False, False


def _resample_mono(mono: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return mono.astype(np.float32)
    # Linear resample — fine for YAMNet gating
    n_dst = max(1, int(round(mono.size * dst_sr / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)
