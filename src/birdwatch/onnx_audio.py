"""
Local ONNX bird sound classifiers (BirdNET + Perch).

Fully offline after models are downloaded into models/.
Uses onnxruntime CPUExecutionProvider only — no network at inference time.
"""

from __future__ import annotations

import csv
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from birdwatch.onnx_runtime_local import make_session

log = logging.getLogger(__name__)


@dataclass(slots=True)
class OnnxHit:
    species: str
    scientific: str
    confidence: float
    source: str  # birdnet_onnx | perch_onnx
    is_bird: bool = True
    kind: str = "bird"


def _resample(mono: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return mono.astype(np.float32)
    n_dst = max(1, int(round(mono.size * dst_sr / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    return np.interp(x_new, x_old, mono.astype(np.float64)).astype(np.float32)


def _peak_norm(mono: np.ndarray) -> np.ndarray:
    x = np.asarray(mono, dtype=np.float32).ravel()
    peak = float(np.max(np.abs(x)) + 1e-9)
    return x / peak


def _window(mono: np.ndarray, n: int) -> list[np.ndarray]:
    """Non-overlapping windows; pad last if short."""
    if mono.size < n:
        return [np.pad(mono, (0, n - mono.size))]
    out = []
    for start in range(0, mono.size - n + 1, n):
        out.append(mono[start : start + n])
        if len(out) >= 4:
            break
    if not out:
        out = [np.pad(mono[:n], (0, max(0, n - mono.size)))]
    return out


def _parse_birdnet_label(line: str) -> tuple[str, str]:
    line = line.strip()
    if not line:
        return "", ""
    if "_" in line:
        sci, common = line.split("_", 1)
        return common.replace("_", " ").strip(), sci.replace("_", " ").strip()
    return line, ""


class BirdnetOnnx:
    """BirdNET GLOBAL 6K v2.4 ONNX — 48 kHz, 3 s windows (144_000 samples)."""

    SR = 48000
    WIN = 144_000  # 3.0 s

    def __init__(self, models_dir: Path, *, threads: int = 2) -> None:
        self.models_dir = Path(models_dir)
        self._sess = None
        self._input_name = "input"
        self._labels: list[tuple[str, str]] = []
        self._lock = threading.Lock()
        self._ok = False
        self._load(threads)

    @property
    def available(self) -> bool:
        return self._ok

    def _load(self, threads: int) -> None:
        model = self.models_dir / "birdnet.onnx"
        labels = self.models_dir / "birdnet_labels.txt"
        if not model.is_file() or not labels.is_file():
            log.info("BirdNET ONNX not installed (need birdnet.onnx + birdnet_labels.txt)")
            return
        try:
            self._labels = []
            for line in labels.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._labels.append(_parse_birdnet_label(line))
            self._sess = make_session(model, threads=threads)
            inp = self._sess.get_inputs()[0]
            self._input_name = inp.name
            # Probe shape
            log.info(
                "BirdNET ONNX ready labels=%d input=%s %s",
                len(self._labels),
                inp.name,
                inp.shape,
            )
            self._ok = True
        except Exception:
            log.exception("BirdNET ONNX load failed")
            self._ok = False

    def classify(
        self, mono: np.ndarray, sample_rate: int, *, top_k: int = 5, min_conf: float = 0.15
    ) -> list[OnnxHit]:
        if not self._ok or self._sess is None:
            return []
        x = _peak_norm(mono)
        x = _resample(x, sample_rate, self.SR)
        windows = _window(x, self.WIN)
        acc: np.ndarray | None = None
        with self._lock:
            for w in windows:
                # shape (1, 144000) or whatever model expects
                feed = w.reshape(1, -1).astype(np.float32)
                try:
                    outs = self._sess.run(None, {self._input_name: feed})
                except Exception:
                    # try (batch, samples) already; or NHWC variants
                    try:
                        outs = self._sess.run(None, {self._input_name: feed.reshape(1, self.WIN)})
                    except Exception:
                        log.exception("BirdNET ONNX infer failed")
                        return []
                scores = np.asarray(outs[0], dtype=np.float32).reshape(-1)
                if acc is None:
                    acc = scores
                else:
                    acc = np.maximum(acc, scores)
        if acc is None:
            return []
        # BirdNET often outputs logits — apply sigmoid if outside [0,1]
        if float(np.max(acc)) > 1.5 or float(np.min(acc)) < 0.0:
            acc = 1.0 / (1.0 + np.exp(-np.clip(acc, -20, 20)))
        order = np.argsort(acc)[::-1]
        hits: list[OnnxHit] = []
        for idx in order[: max(top_k * 3, 15)]:
            conf = float(acc[int(idx)])
            if conf < min_conf:
                break
            if int(idx) >= len(self._labels):
                continue
            common, sci = self._labels[int(idx)]
            hits.append(
                OnnxHit(
                    species=common or sci or f"class_{idx}",
                    scientific=sci,
                    confidence=conf,
                    source="birdnet_onnx",
                    is_bird=True,
                    kind="bird",
                )
            )
            if len(hits) >= top_k:
                break
        return hits


class PerchOnnx:
    """Google Perch v2 ONNX — 32 kHz, 5 s windows (160_000 samples)."""

    SR = 32000
    WIN = 160_000  # 5.0 s

    def __init__(self, models_dir: Path, *, threads: int = 2) -> None:
        self.models_dir = Path(models_dir)
        self._sess = None
        self._input_name = "inputs"
        self._label_out = "label"
        self._labels: list[tuple[str, str]] = []
        self._lock = threading.Lock()
        self._ok = False
        self._load(threads)

    @property
    def available(self) -> bool:
        return self._ok

    def _load(self, threads: int) -> None:
        model = self.models_dir / "perch_v2.onnx"
        labels = self.models_dir / "perch_labels.csv"
        if not model.is_file() or not labels.is_file():
            log.info("Perch ONNX not installed (need perch_v2.onnx + perch_labels.csv)")
            return
        try:
            self._labels = _read_perch_labels(labels)
            self._sess = make_session(model, threads=threads)
            inp = self._sess.get_inputs()[0]
            self._input_name = inp.name
            # Prefer output named 'label'
            out_names = [o.name for o in self._sess.get_outputs()]
            for cand in ("label", "StatefulPartitionedCall:1", "output_3"):
                if cand in out_names:
                    self._label_out = cand
                    break
            else:
                # last output is usually class logits for this conversion
                self._label_out = out_names[-1]
            log.info(
                "Perch ONNX ready labels=%d input=%s label_out=%s",
                len(self._labels),
                inp.name,
                self._label_out,
            )
            self._ok = True
        except Exception:
            log.exception("Perch ONNX load failed")
            self._ok = False

    def classify(
        self, mono: np.ndarray, sample_rate: int, *, top_k: int = 5, min_conf: float = 0.15
    ) -> list[OnnxHit]:
        if not self._ok or self._sess is None:
            return []
        x = _peak_norm(mono)
        x = _resample(x, sample_rate, self.SR)
        windows = _window(x, self.WIN)
        acc: np.ndarray | None = None
        n_cls = len(self._labels) or 14795
        with self._lock:
            for w in windows:
                feed = w.reshape(1, -1).astype(np.float32)
                try:
                    outs = self._sess.run([self._label_out], {self._input_name: feed})
                    scores = np.asarray(outs[0], dtype=np.float32).reshape(-1)
                except Exception:
                    try:
                        outs = self._sess.run(None, {self._input_name: feed})
                        scores = None
                        for o in outs:
                            a = np.asarray(o, dtype=np.float32).reshape(-1)
                            # Must match class count — do not pick embeddings
                            if a.size == n_cls or abs(a.size - n_cls) < 5:
                                scores = a[:n_cls]
                                break
                        if scores is None:
                            return []
                    except Exception:
                        log.exception("Perch ONNX infer failed")
                        return []
                if scores.size > n_cls:
                    scores = scores[:n_cls]
                if acc is None:
                    acc = scores
                else:
                    acc = np.maximum(acc, scores)
        if acc is None:
            return []
        # Perch logits → softmax probabilities (multi-class)
        logits = acc.astype(np.float64)
        logits = logits - float(np.max(logits))
        exp = np.exp(logits)
        acc = (exp / (exp.sum() + 1e-12)).astype(np.float32)
        order = np.argsort(acc)[::-1]
        hits: list[OnnxHit] = []
        for idx in order[: max(top_k * 3, 15)]:
            conf = float(acc[int(idx)])
            if conf < min_conf:
                break
            if int(idx) >= len(self._labels):
                common, sci = f"class_{idx}", ""
            else:
                common, sci = self._labels[int(idx)]
            display = common or sci or f"class_{idx}"
            # If common empty, show scientific
            if not common and sci:
                display = sci
            low = f"{display} {sci}".lower()
            try:
                from birdwatch.pnw import infer_taxa

                taxa = infer_taxa(display, sci, kind="perch_onnx")
            except Exception:
                taxa = "bird"
            nonbird = taxa != "bird" or any(
                k in low
                for k in (
                    "frog",
                    "toad",
                    "insect",
                    "cricket",
                    "cicada",
                    "katydid",
                    "dog",
                    "human",
                    "vehicle",
                    "engine",
                    "rain",
                    "wind",
                    "music",
                    "speech",
                    "fsd50k",
                    "inat",
                )
            )
            if taxa == "bird" and nonbird:
                taxa = "other"
            hits.append(
                OnnxHit(
                    species=display,
                    scientific=sci or (display if " " in display else ""),
                    confidence=conf,
                    source="perch_onnx",
                    is_bird=not nonbird and taxa == "bird",
                    kind=taxa if nonbird or taxa != "bird" else "bird",
                )
            )
            if len(hits) >= top_k:
                break
        return hits


def _read_perch_labels(path: Path) -> list[tuple[str, str]]:
    """
    Perch assets/labels.csv is typically one scientific name per line,
    first line a header like 'inat2024_fsd50k'.
    Returns (common, scientific) — common left blank when unknown.
    """
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    if not lines:
        return []
    # Drop header row
    if lines[0].lower().startswith("inat") or lines[0].lower().startswith("index"):
        lines = lines[1:]
    labels: list[tuple[str, str]] = []
    for line in lines:
        # CSV row with multiple columns?
        if "," in line:
            parts = next(csv.reader([line]))
            if len(parts) >= 2:
                # sci, common or common, sci — prefer binomial as scientific
                a, b = parts[0].strip(), parts[1].strip()
                if " " in a and a[:1].isupper():
                    labels.append((b, a))
                else:
                    labels.append((a, b))
                continue
            line = parts[0]
        if "_" in line and not line.startswith(" "):
            # scientific_common style
            sci, common = line.split("_", 1)
            labels.append((common.replace("_", " "), sci.replace("_", " ")))
        else:
            # scientific name only
            labels.append(("", line))
    return labels


class LocalOnnxAudioEnsemble:
    """
    Optional dual-model local ID (BirdNET ONNX + Perch ONNX).
    Complements birdnetlib; never phones home.
    """

    def __init__(self, models_dir: Path, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.birdnet: BirdnetOnnx | None = None
        self.perch: PerchOnnx | None = None
        if not enabled:
            return
        md = Path(models_dir)
        try:
            bn = BirdnetOnnx(md)
            if bn.available:
                self.birdnet = bn
        except Exception:
            log.exception("BirdNET ONNX init failed")
        try:
            pc = PerchOnnx(md)
            if pc.available:
                self.perch = pc
        except Exception:
            log.exception("Perch ONNX init failed")

    @property
    def backend_tag(self) -> str:
        parts = []
        if self.birdnet and self.birdnet.available:
            parts.append("birdnet_onnx")
        if self.perch and self.perch.available:
            parts.append("perch_onnx")
        return "+".join(parts) if parts else "none"

    @property
    def available(self) -> bool:
        return bool(
            (self.birdnet and self.birdnet.available)
            or (self.perch and self.perch.available)
        )

    def classify(
        self, mono: np.ndarray, sample_rate: int, *, min_conf: float = 0.15
    ) -> list[OnnxHit]:
        hits: list[OnnxHit] = []
        if self.birdnet and self.birdnet.available:
            try:
                hits.extend(
                    self.birdnet.classify(mono, sample_rate, min_conf=min_conf)
                )
            except Exception:
                log.exception("BirdNET ONNX classify failed")
        if self.perch and self.perch.available:
            try:
                hits.extend(
                    self.perch.classify(mono, sample_rate, min_conf=min_conf)
                )
            except Exception:
                log.exception("Perch ONNX classify failed")
        hits.sort(key=lambda h: h.confidence, reverse=True)
        # de-dupe by species name
        best: dict[str, OnnxHit] = {}
        for h in hits:
            key = h.species.lower()
            if key not in best or h.confidence > best[key].confidence:
                best[key] = h
        return sorted(best.values(), key=lambda h: h.confidence, reverse=True)[:8]
