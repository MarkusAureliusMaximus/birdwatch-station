"""
Canonical bird names for library folders and gallery grouping.

Problem: BirdNET/Perch sometimes return common names, sometimes binomials, so the
same bird appears as both ``Red-breasted Nuthatch`` and ``Sitta canadensis``.

Rules:
  1. Prefer English common name as the display / folder key when known.
  2. Always keep scientific name when available.
  3. System / non-bird labels pass through unchanged (caller decides shelving).
"""

from __future__ import annotations

import re
from functools import lru_cache

# Scientific (lowercase) → preferred English common name (PNW + frequent feeder)
# Expand over time; unknown binomials keep the binomial as the display name.
_SCI_TO_COMMON: dict[str, str] = {
    # Nuthatches / chickadees / jays
    "sitta canadensis": "Red-breasted Nuthatch",
    "sitta carolinensis": "White-breasted Nuthatch",
    "poecile atricapillus": "Black-capped Chickadee",
    "poecile rufescens": "Chestnut-backed Chickadee",
    "poecile gambeli": "Mountain Chickadee",
    "cyanocitta stelleri": "Steller's Jay",
    "cyanocitta cristata": "Blue Jay",
    "corvus brachyrhynchos": "American Crow",
    "corvus caurinus": "Northwestern Crow",
    "corvus corax": "Common Raven",
    "corvus ossifragus": "Fish Crow",
    # Finches / sparrows
    "haemorhous mexicanus": "House Finch",
    "haemorhous purpureus": "Purple Finch",
    "spinus pinus": "Pine Siskin",
    "spinus tristis": "American Goldfinch",
    "loxia curvirostra": "Red Crossbill",
    "passerculus sandwichensis": "Savannah Sparrow",
    "melospiza melodia": "Song Sparrow",
    "zonotrichia leucophrys": "White-crowned Sparrow",
    "junco hyemalis": "Dark-eyed Junco",
    # Woodpeckers
    "dryobates pubescens": "Downy Woodpecker",
    "dryobates villosus": "Hairy Woodpecker",
    "colaptes auratus": "Northern Flicker",
    "sphyrapicus ruber": "Red-breasted Sapsucker",
    # Hummingbirds
    "calypte anna": "Anna's Hummingbird",
    "selasphorus rufus": "Rufous Hummingbird",
    "selasphorus sasin": "Allen's Hummingbird",
    "archilochus colubris": "Ruby-throated Hummingbird",
    "basilinna leucotis": "White-eared Hummingbird",
    # Waterfowl / large
    "branta canadensis": "Canada Goose",
    "anas platyrhynchos": "Mallard",
    "ardea herodias": "Great Blue Heron",
    "ardea alba": "Great Egret",
    "botaurus lentiginosus": "American Bittern",
    "botaurus stellaris": "Eurasian Bittern",
    # Owls / night
    "bubo virginianus": "Great Horned Owl",
    "bubo bubo": "Eurasian Eagle-Owl",
    "strix varia": "Barred Owl",
    "megascops kennicottii": "Western Screech-Owl",
    "asio otus": "Long-eared Owl",
    "asio flammeus": "Short-eared Owl",
    "glaucidium gnoma": "Northern Pygmy-Owl",
    "aegolius acadicus": "Northern Saw-whet Owl",
    "tyto alba": "Barn Owl",
    # Thrushes / warblers common locally
    "turdus migratorius": "American Robin",
    "ixoreus naevius": "Varied Thrush",
    "catharus ustulatus": "Swainson's Thrush",
    "setophaga coronata": "Yellow-rumped Warbler",
    "regulus satrapa": "Golden-crowned Kinglet",
    "regulus calendula": "Ruby-crowned Kinglet",
    "troglodytes aedon": "House Wren",
    "troglodytes pacificus": "Pacific Wren",
    "thryomanes bewickii": "Bewick's Wren",
    "sialia mexicana": "Western Bluebird",
    "bombycilla cedrorum": "Cedar Waxwing",
    "sturnella neglecta": "Western Meadowlark",
    "agelaius phoeniceus": "Red-winged Blackbird",
    "euphagus cyanocephalus": "Brewer's Blackbird",
    "molothrus ater": "Brown-headed Cowbird",
    "sturnus vulgaris": "European Starling",
    "passer domesticus": "House Sparrow",
    "columba livia": "Rock Pigeon",
    "patagioenas fasciata": "Band-tailed Pigeon",
    "zenaida macroura": "Mourning Dove",
    "larus glaucescens": "Glaucous-winged Gull",
    "larus occidentalis": "Western Gull",
    "haliaeetus leucocephalus": "Bald Eagle",
    "buteo jamaicensis": "Red-tailed Hawk",
    "accipiter striatus": "Sharp-shinned Hawk",
    "accipiter cooperii": "Cooper's Hawk",
    "falco sparverius": "American Kestrel",
    "cathartes aura": "Turkey Vulture",
    "meleagris gallopavo": "Wild Turkey",
    "callipepla californica": "California Quail",
    # Old World names that show up as FP but still canonicalize for folders
    "parus major": "Great Tit",
    "erithacus rubecula": "European Robin",
    "chloris chloris": "European Greenfinch",
    "apus apus": "Common Swift",
    "corvus corone": "Carrion Crow",
    "larus michahellis": "Yellow-legged Gull",
    "tyrannus couchii": "Couch's Kingbird",
    "pulsatrix koeniswaldiana": "Tawny-browed Owl",
}

# Common aliases / spelling variants → preferred common
_COMMON_ALIASES: dict[str, str] = {
    "annas hummingbird": "Anna's Hummingbird",
    "anna's hummingbird": "Anna's Hummingbird",
    "stellar's jay": "Steller's Jay",
    "stellers jay": "Steller's Jay",
    "red breasted nuthatch": "Red-breasted Nuthatch",
    "black capped chickadee": "Black-capped Chickadee",
    "chestnut backed chickadee": "Chestnut-backed Chickadee",
    "northern flicker": "Northern Flicker",
    "house finch": "House Finch",
    "pine siskin": "Pine Siskin",
    "american crow": "American Crow",
    "great horned owl": "Great Horned Owl",
    "eurasian eagle owl": "Eurasian Eagle-Owl",
    "eurasian eagle-owl": "Eurasian Eagle-Owl",
    "canada goose": "Canada Goose",
    "song sparrow": "Song Sparrow",
    "dark eyed junco": "Dark-eyed Junco",
    "dark-eyed junco": "Dark-eyed Junco",
    "eurasian collared dove": "Eurasian Collared-Dove",
    "eurasian collared-dove": "Eurasian Collared-Dove",
    "collared dove": "Eurasian Collared-Dove",
    "american robin": "American Robin",
    "varied thrush": "Varied Thrush",
    "spotted towhee": "Spotted Towhee",
    "pipilo maculatus": "Spotted Towhee",
}

# Labels that are never "species" for bird library folders
_SYSTEM_TOKENS = (
    "spectral",
    "bird-like",
    "bird-call",
    "heuristic",
    "mechanical",
    "yamnet",
    "motion",
    "manual",
    "blip",
    "night_blip",
    "unknown",
    "rumble",
    "rejected",
    "sighting",
    "sounds",
    "wing buzz",
    "wing_buzz",
    "feeder sip",
    "high-pitch",
    "high pitch",
)

_BINOMIAL = re.compile(
    r"^[A-Z][a-z]+(?:\s+|_)[a-z]+(?:\s+[a-z]+)?$"  # Genus species [subsp]
)


def _norm(s: str) -> str:
    return re.sub(r"[\s_]+", " ", (s or "").strip().lower())


def _title_common(s: str) -> str:
    """Light title-case that keeps hyphens and apostrophes readable."""
    s = re.sub(r"[\s_]+", " ", (s or "").strip())
    if not s:
        return "unknown"
    # Preserve known canonical casing if already mapped
    n = _norm(s)
    if n in _COMMON_ALIASES:
        return _COMMON_ALIASES[n]
    # Don't mangle all-lowercase binomials here
    if _looks_binomial(s):
        return s.replace("_", " ")
    parts = []
    for w in s.replace("_", " ").split():
        if w.lower() in ("of", "the", "and", "a"):
            parts.append(w.lower())
        elif "'" in w:
            a, b = w.split("'", 1)
            parts.append(a[:1].upper() + a[1:].lower() + "'" + b.lower())
        else:
            parts.append(w[:1].upper() + w[1:].lower() if w else w)
    return " ".join(parts)


def _looks_binomial(s: str) -> bool:
    t = s.replace("_", " ").strip()
    if not t or " " not in t:
        return False
    # Two+ Latin-ish words, second lowercase or all lower after first
    return bool(_BINOMIAL.match(t)) or bool(
        re.match(r"^[A-Za-z]+ [a-z]+$", t)
    )


def is_system_label(name: str) -> bool:
    low = _norm(name)
    if not low or low in ("bird", "animal", "sounds", "sighting", "unknown sound"):
        return True
    return any(tok in low for tok in _SYSTEM_TOKENS)


def is_binomial(name: str) -> bool:
    return _looks_binomial(name)


@lru_cache(maxsize=4096)
def canonicalize_pair(species: str, scientific: str = "") -> tuple[str, str]:
    """
    Return (common_display, scientific).

    Folder keys should use ``common_display`` via ``folder_name()``.
    """
    sp = (species or "").replace("_", " ").strip()
    sci = (scientific or "").replace("_", " ").strip()

    # Prefer explicit scientific field
    sci_key = _norm(sci) if sci else ""
    sp_key = _norm(sp)

    # If "species" field is actually a binomial, treat as scientific
    if sp and _looks_binomial(sp) and not sci:
        sci = sp.replace("_", " ")
        sci_key = _norm(sci)
        common = _SCI_TO_COMMON.get(sci_key)
        if common:
            return common, sci
        # Title-case genus only for bare binomials
        parts = sci.split()
        if len(parts) >= 2:
            sci_fmt = parts[0][:1].upper() + parts[0][1:].lower() + " " + " ".join(
                p.lower() for p in parts[1:]
            )
        else:
            sci_fmt = sci
        return sci_fmt, sci_fmt

    # Map scientific → common
    if sci_key and sci_key in _SCI_TO_COMMON:
        return _SCI_TO_COMMON[sci_key], sci

    # Alias common names
    if sp_key in _COMMON_ALIASES:
        common = _COMMON_ALIASES[sp_key]
        return common, sci

    # Species text is binomial that matches map
    if sp_key in _SCI_TO_COMMON:
        return _SCI_TO_COMMON[sp_key], sci or sp

    # If scientific looks binomial and species is empty/generic
    if sci_key and _looks_binomial(sci):
        common = _SCI_TO_COMMON.get(sci_key)
        if common:
            return common, sci

    # Clean common display
    if sp:
        return _title_common(sp), sci
    if sci:
        return _title_common(sci), sci
    return "unknown", ""


def folder_name(common: str, *, max_len: int = 48) -> str:
    """Safe library folder segment from canonical common name."""
    s = re.sub(r"[^A-Za-z0-9._+\-]+", "_", (common or "unknown").strip())
    s = s.strip("._") or "unknown"
    return s[:max_len]


def library_bucket(
    species: str,
    scientific: str = "",
    *,
    kind: str = "",
    shelved: bool = False,
    label: str = "",
) -> tuple[str, str, str]:
    """
    Decide library placement.

    Returns (bucket, folder, common_name) where bucket is one of:
      birds | wildlife | hummingbirds | nonbirds | motion | review | skip
    """
    from birdwatch.bird_audio import _label_nonbird

    common, sci = canonicalize_pair(species or label, scientific)
    kind_l = (kind or "").lower()
    label_l = (label or species or "").lower()

    if kind_l == "exotic" or label_l.startswith("review_"):
        return "review", folder_name("exotic/" + (common or "exotic")), common

    if kind_l in ("insect", "amphibian", "mammal") or label_l.startswith(
        ("insect_", "amphibian_", "animal_")
    ):
        folder = folder_name(kind_l if kind_l in ("insect", "amphibian", "mammal") else "mammal")
        return "wildlife", folder, common

    if kind_l == "wing_buzz" or "wing_buzz" in label_l or "wing buzz" in label_l:
        return "hummingbirds", "wing_buzz", common

    if "sighting" in label_l or common.lower() == "sighting":
        return "hummingbirds", "unidentified", common

    if shelved or kind_l in ("human", "mechanical", "other"):
        nb, nbk = _label_nonbird(common, sci)
        folder = folder_name(nbk if nb else (kind_l or "nonbird"))
        return "nonbirds", folder, common

    nb, nbk = _label_nonbird(common, sci)
    if nb:
        if nbk in ("insect", "amphibian", "mammal"):
            return "wildlife", folder_name(nbk), common
        return "nonbirds", folder_name(nbk), common

    if "motion" in label_l or kind_l == "motion":
        return "motion", "motion", common

    if is_system_label(common) or (label and is_system_label(label)):
        return "review", folder_name(common if common != "unknown" else "uncertain"), common

    try:
        from birdwatch.pnw import is_pnw_bird

        if not is_pnw_bird(common, sci):
            return "review", folder_name("exotic/" + common), common
    except Exception:
        pass

    if "humming" in common.lower() or "humming" in label_l:
        return "hummingbirds", folder_name(common), common

    # Real-ish local bird name
    return "birds", folder_name(common), common
