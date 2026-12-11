"""Bird sound classification (BirdNET + YAMNet gate + spectral fallback)."""

from __future__ import annotations

import logging
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)


@dataclass(slots=True)
class BirdSoundHit:
    species: str
    scientific: str
    confidence: float
    is_bird: bool
    kind: str = "bird"  # bird | insect | mechanical | mammal | human | unknown


class BirdAudioClassifier:
    """
    Classify short mono clips for bird presence/species.

    Order:
      1) YAMNet scene gate (dog/door/speech → reject)
      2) BirdNET ModelV2M4 / birdnet.load / birdnetlib
      3) spectral multi-class heuristic (night / optional day fallback only)
    """

    def __init__(
        self,
        confidence: float = 0.25,
        sample_rate: int = 48000,
        lat: float | None = None,
        lon: float | None = None,
        *,
        allow_spectral_day: bool = False,
        yamnet_enabled: bool = True,
        yamnet_reject_thr: float = 0.22,
        models_dir: Path | None = None,
    ) -> None:
        self.confidence = confidence
        self.sample_rate = sample_rate
        self.lat = lat
        self.lon = lon
        self.allow_spectral_day = allow_spectral_day
        self.yamnet_reject_thr = yamnet_reject_thr
        self._model = None
        self._backend = "none"
        self._lock = threading.Lock()
        self._scene = None
        self._onnx = None
        self._models_dir = models_dir
        # Prefer ONNX first — if both BirdNET ONNX + Perch load, skip heavy TF birdnetlib
        # (TF + ONNX double-load was a major RAM cost; OOM under 6G cgroup).
        self._load_onnx(models_dir)
        if self._onnx is not None and getattr(self._onnx, "available", False):
            self._backend = "onnx_only"
            log.info(
                "Bird audio: ONNX-first (skipping birdnetlib/TF to save RAM)"
            )
        else:
            self._load()
        if yamnet_enabled:
            self._load_yamnet(models_dir)

    @property
    def backend(self) -> str:
        scene = "+yamnet" if self._scene and self._scene.available else ""
        onnx = ""
        if self._onnx and self._onnx.available:
            onnx = "+" + self._onnx.backend_tag
        return f"{self._backend}{scene}{onnx}"

    def _load_yamnet(self, models_dir: Path | None) -> None:
        try:
            from birdwatch.sound_scene import YamnetSceneClassifier

            mp = cp = None
            if models_dir is not None:
                mp = models_dir / "yamnet.tflite"
                cp = models_dir / "yamnet_class_map.csv"
            self._scene = YamnetSceneClassifier(model_path=mp, class_map_path=cp)
        except Exception:
            log.exception("YAMNet scene classifier init failed")
            self._scene = None

    def _load_onnx(self, models_dir: Path | None) -> None:
        """Local BirdNET/Perch ONNX — CPU only, offline after download."""
        try:
            from birdwatch.onnx_audio import LocalOnnxAudioEnsemble

            root = Path(__file__).resolve().parents[2]
            md = Path(models_dir) if models_dir else (root / "models")
            self._onnx = LocalOnnxAudioEnsemble(md, enabled=True)
            if self._onnx.available:
                log.info("Local ONNX audio: %s", self._onnx.backend_tag)
            else:
                log.info(
                    "Local ONNX audio models not present — run scripts/download_models.py"
                )
        except Exception:
            log.exception("ONNX audio ensemble init failed")
            self._onnx = None

    def _load(self) -> None:
        try:
            from birdnet.models import ModelV2M4  # type: ignore

            self._model = ModelV2M4(tflite_num_threads=2)
            self._backend = "birdnet_v2m4"
            log.info("Bird audio: BirdNET ModelV2M4 (tflite)")
            return
        except Exception as e:
            log.debug("birdnet ModelV2M4 unavailable: %s", e)

        try:
            import birdnet  # type: ignore

            if hasattr(birdnet, "load"):
                self._model = birdnet.load()
                self._backend = "birdnet_load"
                log.info("Bird audio: birdnet.load()")
                return
        except Exception as e:
            log.debug("birdnet.load unavailable: %s", e)

        try:
            # birdnetlib exports Analyzer from .analyzer, not always package root
            try:
                from birdnetlib.analyzer import Analyzer  # type: ignore
            except Exception:
                from birdnetlib import Analyzer  # type: ignore

            self._model = Analyzer()
            self._backend = "birdnetlib"
            log.info("Bird audio: birdnetlib Analyzer (BirdNET-Analyzer models)")
            return
        except Exception as e:
            log.debug("birdnetlib unavailable: %s", e)

        self._backend = "spectral_v2"
        log.warning(
            "BirdNET not available (TF/librosa deps heavy on Py3.12) — "
            "using improved spectral_v2 bird classifier. "
            "Install BirdNET later via scripts/install_birdnet.sh when ready."
        )

    def classify_mono(self, mono: np.ndarray, sample_rate: int) -> list[BirdSoundHit]:
        """Return ranked hits; empty if nothing confident."""
        if mono.size < int(sample_rate * 0.25):
            return []
        mono = np.asarray(mono, dtype=np.float32)
        peak = float(np.max(np.abs(mono)) + 1e-9)
        mono = mono / peak

        # YAMNet scene hits (dog/door/speech) — prepend when strong
        scene_hits: list[BirdSoundHit] = []
        if self._scene is not None and self._scene.available:
            try:
                for s in self._scene.classify_mono(mono, sample_rate, top_k=5):
                    scene_hits.append(
                        BirdSoundHit(
                            species=f"{s.label} (yamnet)",
                            scientific="",
                            confidence=float(s.confidence),
                            is_bird=bool(s.is_bird),
                            kind=s.kind,
                        )
                    )
            except Exception:
                log.exception("YAMNet classify failed")

        # Local ONNX ensemble (BirdNET.onnx / Perch) — offline CPU
        onnx_hits: list[BirdSoundHit] = []
        if self._onnx and self._onnx.available:
            try:
                for oh in self._onnx.classify(
                    mono, sample_rate, min_conf=max(0.12, self.confidence * 0.4)
                ):
                    # Apply same non-bird lexicon as BirdNET (human/engine/dog/…)
                    nb, nb_kind = _label_nonbird(oh.species, oh.scientific)
                    from birdwatch.pnw import annotate_hit

                    taxa, local = annotate_hit(
                        oh.species,
                        oh.scientific,
                        kind=nb_kind if nb else (oh.kind or "bird"),
                    )
                    is_bird = bool(oh.is_bird) and not nb and local and taxa == "bird"
                    onnx_hits.append(
                        BirdSoundHit(
                            species=oh.species,
                            scientific=oh.scientific,
                            confidence=float(oh.confidence),
                            is_bird=is_bird,
                            kind=taxa if taxa != "bird" else (
                                nb_kind if nb else (oh.source if oh.is_bird else oh.kind)
                            ),
                        )
                    )
            except Exception:
                log.exception("ONNX audio classify failed")

        with self._lock:
            bn_hits: list[BirdSoundHit] = []
            if self._backend.startswith("birdnet") or self._backend == "birdnetlib":
                try:
                    bn_hits = self._classify_birdnet(mono, sample_rate)
                except Exception:
                    log.exception("BirdNET classify failed; using spectral_v2")

            # Merge ONNX hits as additional candidates (same pool)
            merged = list(bn_hits) + list(onnx_hits)
            # Prefer higher confidence per species stem
            by_name: dict[str, BirdSoundHit] = {}
            for h in merged:
                key = h.species.lower().split(" (")[0]
                if key not in by_name or h.confidence > by_name[key].confidence:
                    by_name[key] = h
            bn_hits = sorted(by_name.values(), key=lambda h: h.confidence, reverse=True)

            birds = [
                h
                for h in bn_hits
                if h.is_bird and h.confidence >= max(0.15, self.confidence * 0.7)
            ]
            nonbirds = [
                h
                for h in bn_hits
                if (not h.is_bird) and h.confidence >= 0.12
            ]
            # Only hard YAMNet classes (dog/door/bang) can outrank BirdNET birds
            hard_nb = [
                h
                for h in scene_hits
                if (not h.is_bird)
                and h.kind in ("mammal", "mechanical")
                and h.confidence >= 0.25
                and any(
                    k in h.species.lower()
                    for k in (
                        "dog",
                        "bark",
                        "bow-wow",
                        "cat",
                        "meow",
                        "door",
                        "slam",
                        "knock",
                        "thump",
                        "thud",
                        "bang",
                        "gunshot",
                        "explosion",
                        "hammer",
                        "chainsaw",
                        "siren",
                    )
                )
            ]
            for sh in hard_nb:
                nonbirds.append(sh)
            nonbirds.sort(key=lambda h: h.confidence, reverse=True)

            # Hard dog/door clearly present and competitive → list first
            if hard_nb and nonbirds:
                top_nb = nonbirds[0]
                if not birds or top_nb.confidence >= (birds[0].confidence * 1.05):
                    return nonbirds[:5] + birds[:3]

            if birds:
                # Attach soft scene labels for gallery context only
                soft = [
                    h
                    for h in scene_hits
                    if h not in hard_nb and h.confidence >= 0.2
                ][:2]
                return birds + nonbirds[:2] + soft

            # Spectral only when BirdNET found nothing useful
            spec = self._classify_spectral_v2(mono, sample_rate)
            if hard_nb and hard_nb[0].confidence >= 0.28:
                return hard_nb[:3] + (spec or [])
            return spec or bn_hits or scene_hits

    def is_bird_clip(self, mono: np.ndarray, sample_rate: int) -> tuple[bool, list[BirdSoundHit]]:
        """
        Day recording gate:
          1) Named BirdNET species ≥ confidence → accept (YAMNet cannot veto)
          2) Hard YAMNet dog/door/bang (no BirdNET bird) → reject
          3) Spectral-only → reject by default (allow_spectral_day can reopen)
        """
        mono_n = np.asarray(mono, dtype=np.float32)
        peak = float(np.max(np.abs(mono_n)) + 1e-9)
        mono_n = mono_n / peak

        hits = self.classify_mono(mono, sample_rate)

        # Named model birds (BirdNET / Perch ONNX) — exclude spectral / yamnet
        def _is_named_bird(h: BirdSoundHit) -> bool:
            sp = h.species.lower()
            if not h.is_bird:
                return False
            if any(
                x in sp
                for x in (
                    "spectral",
                    "bird-like",
                    "bird-call",
                    "high-pitch bird",
                    "yamnet",
                    "class_",
                )
            ):
                return False
            return True

        named = [h for h in hits if _is_named_bird(h) and h.confidence >= self.confidence]
        if named:
            named = self._apply_pnw(named)
            local = [h for h in named if h.is_bird and h.kind not in ("exotic", "insect", "amphibian", "mammal")]
            if local:
                # Named local species wins — keep even if YAMNet also saw soft noise
                return True, local + [h for h in hits if h not in local][:3]
            # Extra-limital / non-avian named class — not a day bird
            return False, named + [h for h in hits if h not in named][:3]

        # Hard YAMNet dog/door only when BirdNET found no species
        if self._scene is not None and self._scene.available:
            try:
                reject, scene = self._scene.day_should_reject(
                    mono_n, sample_rate, thr=max(0.28, self.yamnet_reject_thr)
                )
                if reject and scene:
                    yhits = [
                        BirdSoundHit(
                            f"{s.label} (yamnet)",
                            "",
                            float(s.confidence),
                            False,
                            s.kind,
                        )
                        for s in scene
                        if s.reject_day
                    ][:5]
                    if yhits:
                        return False, yhits + list(hits[:2])
            except Exception:
                log.exception("YAMNet day reject failed")

        if not hits:
            return False, []

        top = hits[0]
        # Explicit non-bird (BirdNET non-avian / hard yamnet) → reject
        if not top.is_bird:
            return False, hits

        is_spectral = any(
            x in top.species.lower()
            for x in ("spectral", "bird-like", "bird-call", "high-pitch bird")
        )
        is_yamnet_only = "yamnet" in top.species.lower()

        # Spectral / generic yamnet-bird: off by default for day saves
        if is_spectral or is_yamnet_only:
            if not self.allow_spectral_day:
                return False, hits + [
                    BirdSoundHit(
                        "spectral-only (day rejected — need BirdNET species)",
                        "",
                        0.99,
                        False,
                        "unknown",
                    )
                ]
            need = max(0.55, self.confidence + 0.30)
            if top.confidence < need:
                return False, hits
            if _looks_like_impulse(mono_n, sample_rate):
                return False, hits + [
                    BirdSoundHit(
                        "impulse/bang (rejected)",
                        "",
                        0.9,
                        False,
                        "mechanical",
                    )
                ]
            birds = [h for h in hits if h.is_bird and h.confidence >= need]
            return bool(birds), birds or hits

        # Named bird below threshold
        return False, hits

    def _apply_pnw(self, hits: list[BirdSoundHit]) -> list[BirdSoundHit]:
        """Demote extra-limital names; apply BirdNET range model when loaded."""
        if not bool(getattr(self, "lat", None)) and not hits:
            return hits
        try:
            from birdwatch.pnw import annotate_hit, get_range_gate
        except Exception:
            return hits
        gate = None
        if getattr(self, "lat", None) is not None and getattr(self, "lon", None) is not None:
            md = self._models_dir
            if md is None:
                md = Path(__file__).resolve().parents[2] / "models"
            gate = get_range_gate(str(md), float(self.lat), float(self.lon), 0.03)
        out: list[BirdSoundHit] = []
        for h in hits:
            in_range = gate.in_range(h.species, h.scientific) if gate else None
            taxa, local = annotate_hit(
                h.species, h.scientific, kind=h.kind, in_range=in_range
            )
            out.append(
                BirdSoundHit(
                    species=h.species,
                    scientific=h.scientific,
                    confidence=h.confidence,
                    is_bird=bool(local and taxa == "bird"),
                    kind=taxa if taxa != "bird" else h.kind,
                )
            )
        return out

    def _classify_birdnet(self, mono: np.ndarray, sample_rate: int) -> list[BirdSoundHit]:
        target_sr = 48000
        if sample_rate != target_sr:
            mono = _resample(mono, sample_rate, target_sr)
            sample_rate = target_sr

        if self._backend == "birdnet_v2m4":
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp = Path(f.name)
            try:
                sf.write(str(tmp), mono, sample_rate, subtype="PCM_16")
                preds = self._model.predict_species_within_audio_file(  # type: ignore
                    tmp,
                    min_confidence=self.confidence * 0.5,
                )
                return _parse_birdnet_preds(preds, self.confidence)
            finally:
                tmp.unlink(missing_ok=True)

        if self._backend == "birdnetlib":
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp = Path(f.name)
            try:
                sf.write(str(tmp), mono, sample_rate, subtype="PCM_16")
                from birdnetlib import Recording  # type: ignore

                # Do NOT pass lat/lon=0 — that applies a broken species filter.
                kwargs: dict = {"min_conf": max(0.05, self.confidence * 0.4)}
                if self.lat is not None and self.lon is not None:
                    kwargs["lat"] = float(self.lat)
                    kwargs["lon"] = float(self.lon)
                rec = Recording(self._model, str(tmp), **kwargs)
                rec.analyze()
                hits: list[BirdSoundHit] = []
                dets = getattr(rec, "detections", None) or []
                for d in dets:
                    if isinstance(d, dict):
                        conf = float(d.get("confidence", 0))
                        common = str(d.get("common_name", d.get("label", "bird")))
                        sci = str(d.get("scientific_name", ""))
                    else:
                        conf = float(getattr(d, "confidence", 0) or 0)
                        common = str(
                            getattr(d, "common_name", None)
                            or getattr(d, "label", "bird")
                        )
                        sci = str(getattr(d, "scientific_name", "") or "")
                    if conf < self.confidence * 0.5:
                        continue
                    nonbird, kind = _label_nonbird(common, sci)
                    hits.append(
                        BirdSoundHit(
                            species=common,
                            scientific=sci,
                            confidence=conf,
                            is_bird=not nonbird,
                            kind=kind,
                        )
                    )
                hits.sort(key=lambda h: h.confidence, reverse=True)
                return hits[:8]
            finally:
                tmp.unlink(missing_ok=True)

        return self._classify_spectral_v2(mono, sample_rate)

    def _classify_spectral_v2(self, mono: np.ndarray, sample_rate: int) -> list[BirdSoundHit]:
        """
        Improved multi-class spectral heuristic for outdoor stations.

        Distinguishes:
          - bird-like (1–12 kHz, chirp modulation, tonal peaks)
          - insect-like (steady high narrowband)
          - mechanical/rumble (low broadband)
          - wind/noise (broadband flat)
        """
        from scipy import signal

        if mono.size < 512:
            return []

        # High-pass soft to kill rumble
        mono = mono - float(np.mean(mono))
        if sample_rate > 400:
            # simple 1st-order HP ~150 Hz
            rc = 1.0 / (2 * np.pi * 150.0)
            dt = 1.0 / sample_rate
            a = rc / (rc + dt)
            y = np.zeros_like(mono)
            for i in range(1, len(mono)):
                y[i] = a * (y[i - 1] + mono[i] - mono[i - 1])
            mono = y

        nperseg = min(1024, 1 << int(np.floor(np.log2(max(256, mono.size // 8)))))
        f, t, sxx = signal.spectrogram(
            mono,
            fs=sample_rate,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            mode="magnitude",
            scaling="spectrum",
        )
        if sxx.size == 0 or t.size < 2:
            return []

        # Power per band
        p = sxx**2
        total = float(p.sum() + 1e-20)
        def band(lo, hi):
            m = (f >= lo) & (f < hi)
            return float(p[m].sum() / total) if m.any() else 0.0

        e_low = band(0, 500)
        e_mid = band(1000, 5000)
        e_high = band(5000, 12000)
        e_vhi = band(12000, min(20000, sample_rate / 2 - 50))
        e_bird = band(1500, 9000)

        # Temporal modulation in bird band (chirps vary; wind is steadier)
        bm = (f >= 1500) & (f <= 9000)
        if bm.any():
            series = p[bm].mean(axis=0)
            series = series / (series.mean() + 1e-12)
            mod = float(np.std(series))
            # zero-crossing rate of energy envelope derivative → chirpiness
            d = np.diff(series)
            zcr = float(np.mean(d[:-1] * d[1:] < 0)) if len(d) > 2 else 0.0
        else:
            mod, zcr = 0.0, 0.0

        # Tonal peaks: max/median ratio in bird band (tones pop above floor)
        if bm.any():
            spec = p[bm].mean(axis=1)
            med = float(np.median(spec) + 1e-20)
            peakiness = float(np.max(spec) / med)
            peakiness = min(peakiness / 20.0, 1.0)
        else:
            peakiness = 0.0

        # Scores
        bird_score = (
            0.08
            + 1.35 * e_bird
            + 0.45 * e_high
            + 0.25 * e_mid
            + 0.20 * min(mod, 1.5)
            + 0.18 * zcr
            + 0.25 * peakiness
            - 1.15 * e_low
            - 0.35 * e_vhi  # pure ultrasonic insect wash slightly downweighted
        )
        insect_score = 0.1 + 1.4 * e_vhi + 0.4 * e_high - 0.5 * e_mid - 0.3 * mod
        mech_score = 0.1 + 1.5 * e_low + 0.3 * (1.0 - peakiness) - 0.8 * e_bird
        bird_score = float(np.clip(bird_score, 0.0, 0.97))
        insect_score = float(np.clip(insect_score, 0.0, 0.95))
        mech_score = float(np.clip(mech_score, 0.0, 0.95))

        hits: list[BirdSoundHit] = []
        thr = max(0.28, self.confidence * 0.9)
        if bird_score >= thr:
            # Label quality tiers for gallery readability
            if bird_score >= 0.55 and peakiness > 0.35 and mod > 0.25:
                name = "bird-call (spectral)"
            elif e_high > 0.15 and bird_score >= 0.4:
                name = "high-pitch bird-like"
            else:
                name = "bird-like (spectral)"
            hits.append(
                BirdSoundHit(
                    species=name,
                    scientific="",
                    confidence=bird_score,
                    is_bird=True,
                    kind="bird",
                )
            )
        if insect_score >= 0.55 and insect_score > bird_score:
            hits.append(
                BirdSoundHit(
                    species="insect-like (spectral)",
                    scientific="",
                    confidence=insect_score,
                    is_bird=False,
                    kind="insect",
                )
            )
        if mech_score >= 0.55 and mech_score > bird_score:
            hits.append(
                BirdSoundHit(
                    species="mechanical/rumble",
                    scientific="",
                    confidence=mech_score,
                    is_bird=False,
                    kind="mechanical",
                )
            )

        hits.sort(key=lambda h: h.confidence, reverse=True)
        return hits[:5]


def _token_match(hay: str, needle: str) -> bool:
    """Substring match that avoids 'horn'∈'horned', 'car'∈'cardinal', etc."""
    import re

    n = needle.lower().strip()
    if not n:
        return False
    if " " in n or "-" in n:
        return n in hay
    return re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", hay) is not None


def _label_nonbird(common: str, scientific: str = "") -> tuple[bool, str]:
    """Return (is_nonbird, kind). BirdNET labels many non-avian classes."""
    low = f"{common} {scientific}".lower()
    # Explicit bird-safe names that contain mechanical substrings
    if any(
        x in low
        for x in (
            "horned owl",
            "great horned",
            "bubo",
            "horned lark",
            "horned grebe",
            "bellbird",
            "bell miner",
        )
    ):
        return False, "bird"
    mammal = (
        "dog",
        "canis",
        "bark",
        "coyote",
        "wolf",
        "fox",
        "cat",
        "felis",
        "squirrel",
        "raccoon",
        "deer",
        "cow",
        "horse",
        "pig",
        "sheep",
        "domestic",
    )
    human = (
        "human",
        "speech",
        "non-vocal",
        "sneeze",
        "cough",
        "clap",
        "whistle",
        "conversation",
        "laughter",
        "shout",
        "crowd",
        "human vocal",
        "human non-vocal",
    )
    # Avoid bare "vocal" / "singing" — they appear in bird song notes
    mech = (
        "siren",
        "gunshot",
        "engine",
        "fireworks",
        "power tool",
        "chainsaw",
        "car",
        "truck",
        "airplane",
        "helicopter",
        "train",
        "footstep",
        "gun",
        "door",
        "slam",
        "knock",
        "hammer",
        "drill",
        "mower",
        "motor",
        "horn",
        "alarm",
        "bell",
        "chime",
        "wind chime",
        "glass",
        "impact",
        "explosion",
        "transport",
        "vehicle",
        "traffic",
        "machinery",
        "mechanical",
        "machine",
        "boat",
        "aircraft",
        "scooter",
        "motorcycle",
        "bus",
        "music",
        "radio",
        "television",
        "tools",
        "tool",
        "metro",
        "underground",
        "rumble",
    )
    nature = (
        "frog",
        "toad",
        "treefrog",
        "bullfrog",
        "cricket",
        "katydid",
        "grasshopper",
        "cicada",
        "insect",
        "rain",
        "thunder",
    )
    # Substring so "American Bullfrog" / "bush-cricket" match
    nature_sub = (
        "frog",
        "toad",
        "cricket",
        "katydid",
        "cicada",
        "insect",
        "squirrel",
    )
    if any(_token_match(low, x) for x in mammal) or "squirrel" in low:
        return True, "mammal"
    if any(_token_match(low, x) for x in human):
        return True, "human"
    if any(_token_match(low, x) for x in mech):
        return True, "mechanical"
    if any(_token_match(low, x) for x in nature) or any(x in low for x in nature_sub):
        if any(x in low for x in ("frog", "toad", "bullfrog")):
            return True, "amphibian"
        if any(x in low for x in ("cricket", "katydid", "cicada", "insect", "grasshopper")):
            return True, "insect"
        return True, "other"
    try:
        from birdwatch.pnw import infer_taxa

        taxa = infer_taxa(common, scientific, kind="bird")
        if taxa in ("insect", "amphibian", "mammal", "human", "mechanical"):
            return True, taxa
    except Exception:
        pass
    return False, "bird"


def is_broadband_noise(
    mono: np.ndarray, sample_rate: int
) -> tuple[bool, str]:
    """
    True when a clip is analog hiss / wind / rumble rather than a call.

    Measured analog false-positives: flatness ≈ 0.83, crest ≈ 3, ~22% energy
    in 16–24 kHz (ADC noise). Bird chirps are peaky (crest 8–20, flatness
    typically < 0.45) and concentrated in 1.5–10 kHz.
    """
    x = np.asarray(mono, dtype=np.float64).ravel()
    if x.size < 256:
        return False, ""
    x = x - float(np.mean(x))
    peak = float(np.max(np.abs(x)) + 1e-12)
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    crest = peak / rms

    n = min(x.size, int(sample_rate * 3.0))
    seg = x[:n] * np.hanning(n)
    spec = np.abs(np.fft.rfft(seg)) + 1e-20
    freqs = np.fft.rfftfreq(n, 1.0 / float(sample_rate))
    power = spec * spec
    tot = float(np.sum(power[(freqs >= 80) & (freqs < sample_rate / 2 - 1)]) + 1e-30)

    def frac(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(np.sum(power[m]) / tot) if np.any(m) else 0.0

    e_lf = frac(80, 350)
    e_bird = frac(1500, 10000)
    e_hf = frac(16000, min(24000, sample_rate / 2 - 1))

    mid = (freqs >= 300) & (freqs <= 16000)
    if np.count_nonzero(mid) > 8:
        s = spec[mid]
        flat = float(np.exp(np.mean(np.log(s))) / (np.mean(s) + 1e-20))
    else:
        flat = 0.0

    if flat >= 0.58 and crest < 6.5:
        return True, f"hiss/static flat={flat:.2f} crest={crest:.1f}"
    if e_hf >= 0.16 and e_bird < 0.28 and crest < 7.0:
        return True, f"adc-hiss hf={e_hf:.2f} bird={e_bird:.2f}"
    if e_lf >= 0.48 and e_bird < 0.22 and crest < 7.5:
        return True, f"wind/rumble lf={e_lf:.2f} bird={e_bird:.2f}"
    if flat >= 0.50 and e_bird < 0.20 and crest < 5.5:
        return True, f"broadband noise flat={flat:.2f}"
    return False, ""


def _looks_like_impulse(mono: np.ndarray, sample_rate: int) -> bool:
    """Door slam / bang: short attack, high crest factor, heavy low band."""
    x = np.asarray(mono, dtype=np.float64).ravel()
    if x.size < sample_rate // 4:
        return False
    x = x - np.mean(x)
    env = np.abs(x)
    n = len(env)
    # 10 ms peak vs overall RMS
    win = max(8, int(0.01 * sample_rate))
    peak = float(np.max(np.convolve(env, np.ones(win) / win, mode="valid")) + 1e-12)
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    crest = peak / rms
    from scipy import signal

    f, pxx = signal.welch(x, fs=sample_rate, nperseg=min(1024, max(256, n // 4)))
    total = float(pxx.sum() + 1e-20)
    low = float(pxx[f < 800].sum() / total)
    # slam/bark thump: sharp crest + bass-heavy
    return crest > 8.0 and low > 0.40


def _parse_birdnet_preds(preds, min_conf: float) -> list[BirdSoundHit]:
    hits: list[BirdSoundHit] = []
    try:
        if isinstance(preds, dict):
            for _window, species_map in preds.items():
                if not isinstance(species_map, dict):
                    continue
                for name, conf in species_map.items():
                    c = float(conf)
                    if c < min_conf * 0.5:
                        continue
                    if isinstance(name, (tuple, list)) and len(name) >= 2:
                        sci, common = str(name[0]), str(name[1])
                    else:
                        s = str(name)
                        if "_" in s:
                            sci, common = s.split("_", 1)
                        else:
                            sci, common = "", s
                    nb, kind = _label_nonbird(common, sci)
                    hits.append(
                        BirdSoundHit(
                            species=common.replace("_", " "),
                            scientific=sci.replace("_", " "),
                            confidence=c,
                            is_bird=not nb,
                            kind=kind,
                        )
                    )
        elif isinstance(preds, list):
            for item in preds:
                if isinstance(item, dict):
                    conf = float(item.get("confidence", item.get("score", 0)))
                    common = str(item.get("common_name", item.get("label", "bird")))
                    sci = str(item.get("scientific_name", ""))
                    nb, kind = _label_nonbird(common, sci)
                    hits.append(BirdSoundHit(common, sci, conf, not nb, kind))
    except Exception:
        log.exception("Could not parse BirdNET predictions")
    best: dict[str, BirdSoundHit] = {}
    for h in hits:
        key = h.species.lower()
        if key not in best or h.confidence > best[key].confidence:
            best[key] = h
    return sorted(best.values(), key=lambda x: x.confidence, reverse=True)[:8]


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    if n_out < 2:
        return x
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)
