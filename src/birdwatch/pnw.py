"""
Kitsap / Puget Sound plausibility + multi-taxa labeling.

Used so BirdNET/Perch global labels do not auto-file extra-limital birds
(Andean Solitaire, Great Hornbill, …) as local species, and so insects /
frogs / mammals land in wildlife folders instead of birds/.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np

log = logging.getLogger(__name__)

# Common names that are reasonable for Silverdale / Kitsap / central Salish Sea.
# Includes year-round, migrants, and occasional but real visitors.
_PNW_COMMON: frozenset[str] = frozenset(
    {
        "anna's hummingbird",
        "rufous hummingbird",
        "calliope hummingbird",
        "allen's hummingbird",
        "red-breasted nuthatch",
        "white-breasted nuthatch",
        "pygmy nuthatch",
        "black-capped chickadee",
        "chestnut-backed chickadee",
        "mountain chickadee",
        "steller's jay",
        "california scrub-jay",
        "american crow",
        "northwestern crow",
        "common raven",
        "house finch",
        "purple finch",
        "pine siskin",
        "american goldfinch",
        "red crossbill",
        "evening grosbeak",
        "house sparrow",
        "dark-eyed junco",
        "song sparrow",
        "white-crowned sparrow",
        "golden-crowned sparrow",
        "fox sparrow",
        "savannah sparrow",
        "lincoln's sparrow",
        "spotted towhee",
        "bewick's wren",
        "pacific wren",
        "house wren",
        "marsh wren",
        "american robin",
        "varied thrush",
        "swainson's thrush",
        "hermit thrush",
        "townsend's solitaire",
        "northern flicker",
        "downy woodpecker",
        "hairy woodpecker",
        "red-breasted sapsucker",
        "pileated woodpecker",
        "european starling",
        "brown-headed cowbird",
        "red-winged blackbird",
        "brewer's blackbird",
        "cedar waxwing",
        "golden-crowned kinglet",
        "ruby-crowned kinglet",
        "yellow-rumped warbler",
        "orange-crowned warbler",
        "townsend's warbler",
        "wilson's warbler",
        "yellow warbler",
        "common yellowthroat",
        "black-throated gray warbler",
        "macgillivray's warbler",
        "canada goose",
        "cackling goose",
        "mallard",
        "american wigeon",
        "gadwall",
        "green-winged teal",
        "hooded merganser",
        "common merganser",
        "bufflehead",
        "great blue heron",
        "green heron",
        "bald eagle",
        "osprey",
        "red-tailed hawk",
        "cooper's hawk",
        "sharp-shinned hawk",
        "american kestrel",
        "merlin",
        "peregrine falcon",
        "turkey vulture",
        "band-tailed pigeon",
        "mourning dove",
        "rock pigeon",
        "eurasian collared-dove",
        "glaucous-winged gull",
        "california gull",
        "ring-billed gull",
        "belgian kingfisher",
        "belted kingfisher",
        "barred owl",
        "great horned owl",
        "western screech-owl",
        "northern saw-whet owl",
        "northern pygmy-owl",
        "barn owl",
        "short-eared owl",
        "pacific-slope flycatcher",
        "willow flycatcher",
        "olive-sided flycatcher",
        "western wood-pewee",
        "warbling vireo",
        "cassin's vireo",
        "hutton's vireo",
        "black-headed grosbeak",
        "western tanager",
        "barn swallow",
        "violet-green swallow",
        "tree swallow",
        "northern rough-winged swallow",
        "purple martin",
        "cliff swallow",
        "bushtit",
        "american bushtit",
        "brown creeper",
        "killdeer",
        "spotted sandpiper",
        "california quail",
        "wild turkey",
        "american coot",
        "pied-billed grebe",
        "double-crested cormorant",
        "pelagic cormorant",
        "great egret",
        "snowy egret",
        "black-crowned night-heron",
        "american bittern",
        "common loon",
        "pacific loon",
        "horned grebe",
        "red-necked grebe",
        "western grebe",
        "surf scoter",
        "white-winged scoter",
        "harlequin duck",
        "common goldeneye",
        "barrow's goldeneye",
        "hooded oriole",
        "bullock's oriole",
        "purple finch",
        "lesser goldfinch",
        "american dipper",
        "northern shrike",
        "cedar waxwing",
        "european starling",
        "rock pigeon",
        "eurasian collared dove",
        "anna’s hummingbird",
    }
)

# Scientific names that are local even if the common-name map misses them.
_PNW_SCI: frozenset[str] = frozenset(
    {
        "calypte anna",
        "selasphorus rufus",
        "selasphorus calliope",
        "sitta canadensis",
        "sitta carolinensis",
        "sitta pygmaea",
        "poecile atricapillus",
        "poecile rufescens",
        "cyanocitta stelleri",
        "corvus brachyrhynchos",
        "corvus caurinus",
        "corvus corax",
        "haemorhous mexicanus",
        "haemorhous purpureus",
        "spinus pinus",
        "spinus tristis",
        "junco hyemalis",
        "melospiza melodia",
        "zonotrichia leucophrys",
        "pipilo maculatus",
        "turdus migratorius",
        "ixoreus naevius",
        "colaptes auratus",
        "dryobates pubescens",
        "dryobates villosus",
        "branta canadensis",
        "anas platyrhynchos",
        "ardea herodias",
        "haliaeetus leucocephalus",
        "buteo jamaicensis",
        "bubo virginianus",
        "strix varia",
        "megascops kennicottii",
        "regulus satrapa",
        "regulus calendula",
        "troglodytes pacificus",
        "thryomanes bewickii",
        "bombycilla cedrorum",
        "sturnus vulgaris",
        "passer domesticus",
        "zenaida macroura",
        "patagioenas fasciata",
        "larus glaucescens",
        "cathartes aura",
        "falco sparverius",
        "accipiter striatus",
        "accipiter cooperii",
        "setophaga coronata",
        "agelaius phoeniceus",
        "molothrus ater",
        "euphagus cyanocephalus",
        "sialia mexicana",
        "catharus ustulatus",
        "catharus guttatus",
        "megaceryle alcyon",
        "dryocopus pileatus",
        "sphyrapicus ruber",
        "poecile gambeli",
        "callipepla californica",
        "meleagris gallopavo",
        "columba livia",
    }
)

# Perch / iNat scientific stems that are never birds.
_TAXA_SCI_PREFIX: tuple[tuple[str, str], ...] = (
    # insects / orthoptera / hemiptera
    ("tessellana", "insect"),
    ("gryllus", "insect"),
    ("gryllotalpa", "insect"),
    ("oecanthus", "insect"),
    ("tettigonia", "insect"),
    ("locusta", "insect"),
    ("cicada", "insect"),
    ("magicicada", "insect"),
    ("neotibicen", "insect"),
    ("platypedia", "insect"),
    ("oekantha", "insect"),
    ("acheta", "insect"),
    ("teleogryllus", "insect"),
    ("conocephalus", "insect"),
    ("orchelimum", "insect"),
    ("scudderia", "insect"),
    ("microcentrum", "insect"),
    ("neoconocephalus", "insect"),
    ("cyphoderris", "insect"),
    ("decticus", "insect"),
    ("ephippiger", "insect"),
    ("ruspolia", "insect"),
    ("homoeogryllus", "insect"),
    ("anamixis", "insect"),
    # amphibians
    ("lithobates", "amphibian"),
    ("rana", "amphibian"),
    ("anaxyrus", "amphibian"),
    ("bufo", "amphibian"),
    ("pseudacris", "amphibian"),
    ("hyla", "amphibian"),
    ("dryophytes", "amphibian"),
    ("spea", "amphibian"),
    ("ascaphus", "amphibian"),
    ("taricha", "amphibian"),
    ("ambystoma", "amphibian"),
    ("dicamptodon", "amphibian"),
    # mammals
    ("sciurus", "mammal"),
    ("tamiasciurus", "mammal"),
    ("tamias", "mammal"),
    ("glaucomys", "mammal"),
    ("canis", "mammal"),
    ("vulpes", "mammal"),
    ("lynx", "mammal"),
    ("puma", "mammal"),
    ("procyon", "mammal"),
    ("mephitis", "mammal"),
    ("odocoileus", "mammal"),
    ("cervus", "mammal"),
    ("ursus", "mammal"),
    ("castor", "mammal"),
    ("lontra", "mammal"),
    ("lutra", "mammal"),
    ("homo sapiens", "human"),
)

_TAXA_WORDS: tuple[tuple[str, str], ...] = (
    ("frog", "amphibian"),
    ("toad", "amphibian"),
    ("treefrog", "amphibian"),
    ("bullfrog", "amphibian"),
    ("chorus frog", "amphibian"),
    ("cricket", "insect"),
    ("katydid", "insect"),
    ("grasshopper", "insect"),
    ("cicada", "insect"),
    ("insect", "insect"),
    ("katydid", "insect"),
    ("bush-cricket", "insect"),
    ("bush cricket", "insect"),
    ("dog", "mammal"),
    ("coyote", "mammal"),
    ("wolf", "mammal"),
    ("fox", "mammal"),
    ("squirrel", "mammal"),
    ("chipmunk", "mammal"),
    ("raccoon", "mammal"),
    ("deer", "mammal"),
    ("elk", "mammal"),
    ("bear", "mammal"),
    ("otter", "mammal"),
    ("seal", "mammal"),
    ("sea lion", "mammal"),
    ("human", "human"),
    ("speech", "human"),
    ("engine", "mechanical"),
    ("vehicle", "mechanical"),
    ("siren", "mechanical"),
)

_NORM = re.compile(r"[^a-z0-9]+")


def _norm(s: str) -> str:
    return _NORM.sub(" ", (s or "").strip().lower()).strip()


def is_pnw_bird(common: str = "", scientific: str = "") -> bool:
    """True when this named bird is plausible around Silverdale, WA."""
    c = _norm(common)
    sci = _norm(scientific)
    if c in _PNW_COMMON:
        return True
    if sci in _PNW_SCI:
        return True
    # apostrophe variants
    c2 = c.replace("’", "'")
    if c2 in _PNW_COMMON:
        return True
    if c.startswith("anna") and "humming" in c:
        return True
    if c.startswith("rufous") and "humming" in c:
        return True
    return False


def infer_taxa(common: str = "", scientific: str = "", kind: str = "") -> str:
    """
    Return a coarse taxa bucket:
      bird | insect | amphibian | mammal | human | mechanical | exotic | unknown
    """
    kind_l = (kind or "").lower().strip()
    if kind_l in {
        "insect",
        "amphibian",
        "mammal",
        "human",
        "mechanical",
        "exotic",
        "unknown",
        "wing_buzz",
    }:
        if kind_l == "other":
            pass
        elif kind_l not in {"bird", "birdnet_onnx", "perch_onnx"}:
            return kind_l

    blob = f"{common} {scientific}"
    low = _norm(blob)
    if not low:
        return "unknown"

    for prefix, taxa in _TAXA_SCI_PREFIX:
        if low.startswith(prefix) or f" {prefix} " in f" {low} ":
            return taxa
    for word, taxa in _TAXA_WORDS:
        if word in low:
            return taxa

    # Bare binomials that are not in the PNW map are often Perch iNat extras.
    # Do not call them birds just because they look Latin.
    if kind_l in {"birdnet_onnx", "perch_onnx", "bird", ""}:
        if is_pnw_bird(common, scientific):
            return "bird"
        # If it looks like a bird common name (has hummingbird/warbler/etc) but
        # is extra-limital, mark exotic rather than wildlife.
        birdy = any(
            w in low
            for w in (
                "hummingbird",
                "warbler",
                "sparrow",
                "finch",
                "owl",
                "hawk",
                "wren",
                "thrush",
                "nuthatch",
                "chickadee",
                "woodpecker",
                "jay",
                "crow",
                "raven",
                "robin",
                "goose",
                "duck",
                "heron",
                "eagle",
                "gull",
                "swallow",
                "vireo",
                "tanager",
                "towhee",
                "junco",
                "siskin",
                "flicker",
                "sapsucker",
                "kinglet",
                "solitaire",
                "bittern",
                "plover",
                "hornbill",
                "penguin",
                "tit",
                "buzzard",
                "bronzewing",
            )
        )
        if birdy and not is_pnw_bird(common, scientific):
            return "exotic"
        if kind_l in {"birdnet_onnx", "perch_onnx"} and not birdy:
            # Scientific-only Perch class with no bird token → unknown wildlife
            if " " in low and low[0].isalpha():
                return "unknown"
        if kind_l == "bird":
            return "bird" if is_pnw_bird(common, scientific) else "exotic"
    return kind_l or "unknown"


def annotate_hit(
    species: str,
    scientific: str = "",
    kind: str = "",
    *,
    in_range: bool | None = None,
) -> tuple[str, bool]:
    """
    Return (taxa, is_local_bird).

    is_local_bird is True only for PNW-plausible birds (optionally confirmed
    by the BirdNET range model).
    """
    taxa = infer_taxa(species, scientific, kind)
    listed = is_pnw_bird(species, scientific)
    # Allow-list is the hard gate. The range model may only *confirm* a listed
    # species (or demote one the meta-model says is absent this week). It must
    # never promote Collared Forest-Falcon / Hornbill / etc. to a day bird.
    if not listed and taxa in {"bird", "exotic", ""}:
        taxa = "exotic"
    if in_range is False and taxa == "bird":
        taxa = "exotic"
    local = taxa == "bird" and listed
    if in_range is True and listed and taxa in {"bird", "exotic"}:
        local = True
        taxa = "bird"
    if in_range is False:
        local = False
        if taxa == "bird":
            taxa = "exotic"
    return taxa, local


class BirdnetRangeGate:
    """
    BirdNET meta / range model: lat, lon, week → per-class presence scores.

    Input shape [batch, 3] = (lat, lon, week 1–48). Output is aligned with
    birdnet_labels.txt (6522 classes).
    """

    def __init__(
        self,
        models_dir: Path,
        *,
        lat: float,
        lon: float,
        thr: float = 0.03,
    ) -> None:
        self.lat = float(lat)
        self.lon = float(lon)
        self.thr = float(thr)
        self._sess = None
        self._input = "input"
        self._scores: np.ndarray | None = None
        self._week: int | None = None
        self._labels: list[tuple[str, str]] = []
        self._by_sci: dict[str, int] = {}
        self._by_common: dict[str, int] = {}
        self._ok = False
        self._load(Path(models_dir))

    @property
    def available(self) -> bool:
        return self._ok

    def _load(self, models_dir: Path) -> None:
        model = models_dir / "birdnet_data_model.onnx"
        labels = models_dir / "birdnet_labels.txt"
        if not model.is_file() or not labels.is_file():
            log.info("BirdNET range model not installed — allow-list only")
            return
        try:
            from birdwatch.onnx_runtime_local import make_session

            self._sess = make_session(model, threads=1)
            inp = self._sess.get_inputs()[0]
            self._input = inp.name
            for line in labels.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                if "_" in line:
                    sci, common = line.split("_", 1)
                    common = common.replace("_", " ").strip()
                    sci = sci.replace("_", " ").strip()
                else:
                    sci, common = line, ""
                idx = len(self._labels)
                self._labels.append((common, sci))
                if sci:
                    self._by_sci[_norm(sci)] = idx
                if common:
                    self._by_common[_norm(common)] = idx
            self._refresh()
            self._ok = True
            log.info(
                "BirdNET range gate ready lat=%.4f lon=%.4f week=%s labels=%d",
                self.lat,
                self.lon,
                self._week,
                len(self._labels),
            )
        except Exception:
            log.exception("BirdNET range model load failed")
            self._ok = False

    @staticmethod
    def _week_of(d: date | None = None) -> int:
        d = d or date.today()
        # BirdNET week index: 1–48 (4 weeks / month)
        week = min(int(d.strftime("%W")) or 1, 48)
        return week

    def _refresh(self) -> None:
        if self._sess is None:
            return
        week = self._week_of()
        if self._scores is not None and self._week == week:
            return
        feed = np.array([[self.lat, self.lon, float(week)]], dtype=np.float32)
        outs = self._sess.run(None, {self._input: feed})
        scores = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        if float(np.max(scores)) > 1.5 or float(np.min(scores)) < 0.0:
            scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -20, 20)))
        self._scores = scores
        self._week = week

    def score(self, common: str = "", scientific: str = "") -> float | None:
        if not self._ok or self._scores is None:
            return None
        self._refresh()
        idx = None
        sci = _norm(scientific)
        com = _norm(common)
        if sci and sci in self._by_sci:
            idx = self._by_sci[sci]
        elif com and com in self._by_common:
            idx = self._by_common[com]
        if idx is None or idx >= self._scores.size:
            return None
        return float(self._scores[int(idx)])

    def in_range(self, common: str = "", scientific: str = "") -> bool | None:
        """None = unknown class; True/False = range model vote."""
        s = self.score(common, scientific)
        if s is None:
            return None
        return bool(s >= self.thr)


@lru_cache(maxsize=1)
def get_range_gate(
    models_dir: str, lat: float, lon: float, thr: float = 0.03
) -> BirdnetRangeGate | None:
    try:
        g = BirdnetRangeGate(Path(models_dir), lat=lat, lon=lon, thr=thr)
        return g if g.available else None
    except Exception:
        log.exception("range gate init failed")
        return None


def band_rms(x: np.ndarray, sample_rate: int, lo_hz: float, hi_hz: float) -> float:
    """RMS of a brick-wall FFT band. ``x`` is float mono."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size < 16 or sample_rate <= 0:
        return 0.0
    x = x - float(np.mean(x))
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.size, 1.0 / float(sample_rate))
    spec[(freqs < float(lo_hz)) | (freqs >= float(hi_hz))] = 0
    y = np.fft.irfft(spec, n=x.size)
    return float(np.sqrt(np.mean(y * y)))


def best_channel_mono(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Pick the Kinect channel with the most 1.5–10 kHz energy (do not average)."""
    arr = np.asarray(samples)
    if arr.ndim == 1 or arr.shape[1] == 1:
        return arr.reshape(-1)
    best_i, best_s = 0, -1.0
    for c in range(arr.shape[1]):
        ch = arr[:, c].astype(np.float64)
        s = band_rms(ch, sample_rate, 1500.0, 10000.0)
        if s > best_s:
            best_s, best_i = s, c
    return arr[:, best_i]


def detect_wing_buzz(
    mono: np.ndarray, sample_rate: int
) -> tuple[bool, float, str]:
    """
    Hummingbird wingbeat is ~40–80 Hz amplitude modulation, not a whistle.

    Returns (detected, confidence, note). Do not send this to BirdNET as a species.
    """
    x = np.asarray(mono, dtype=np.float64).ravel()
    if sample_rate < 200 or x.size < int(sample_rate * 0.25):
        return False, 0.0, ""
    x = x - float(np.mean(x))
    env = np.abs(x)
    # Downsample envelope to ~400 Hz
    hop = max(1, int(sample_rate / 400.0))
    env = env[::hop]
    if env.size < 64:
        return False, 0.0, ""
    env = env - float(np.mean(env))
    env_sr = float(sample_rate) / hop
    spec = np.abs(np.fft.rfft(env * np.hanning(env.size)))
    freqs = np.fft.rfftfreq(env.size, 1.0 / env_sr)
    band = (freqs >= 35.0) & (freqs <= 90.0)
    if not np.any(band):
        return False, 0.0, ""
    peak_i = int(np.argmax(spec[band]))
    peak_f = float(freqs[band][peak_i])
    peak = float(spec[band][peak_i])
    other = (freqs >= 10.0) & (freqs <= 160.0) & ~band
    other_max = float(np.max(spec[other])) if np.any(other) else 1e-12
    ratio = peak / (other_max + 1e-12)
    # Need a distinct modulation peak
    if ratio >= 2.2 and peak_f >= 38.0:
        conf = float(min(0.95, 0.35 + 0.15 * (ratio - 2.2)))
        return True, conf, f"wing_buzz {peak_f:.0f}Hz ratio={ratio:.1f}"
    return False, 0.0, ""


def system_species_names() -> Iterable[str]:
    return (
        "sighting",
        "unknown",
        "unknown sound",
        "sounds",
        "blip",
        "night blip",
        "day sound",
        "motion",
        "manual",
        "animal",
        "bird",
    )
