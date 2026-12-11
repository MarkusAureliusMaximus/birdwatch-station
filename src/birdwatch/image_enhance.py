"""Shade / feeder lighting helpers — pure CPU OpenCV, local only."""

from __future__ import annotations

import cv2
import numpy as np


def enhance_shade(
    bgr: np.ndarray,
    *,
    clahe_clip: float = 2.4,
    clahe_grid: int = 8,
    gamma: float = 0.85,
    unsharp: float = 0.35,
) -> np.ndarray:
    """
    Lift shaded feeder scenes without blowing out bright sky.

    - CLAHE on L channel (local contrast in shade)
    - Mild gamma < 1 brightens midtones
    - Light unsharp for tiny hummingbird edges after crop upscale
    """
    if bgr is None or bgr.size == 0:
        return bgr
    img = bgr
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clahe_clip),
        tileGridSize=(int(clahe_grid), int(clahe_grid)),
    )
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    g = float(gamma)
    if abs(g - 1.0) > 0.02:
        inv = 1.0 / max(0.05, g)
        table = np.array(
            [((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8
        )
        out = cv2.LUT(out, table)

    u = float(unsharp)
    if u > 0.05:
        blur = cv2.GaussianBlur(out, (0, 0), 1.2)
        out = cv2.addWeighted(out, 1.0 + u, blur, -u, 0)

    return out


def enhance_feeder_hdr(bgr: np.ndarray) -> np.ndarray:
    """
    High dynamic-range feeder assist: bright sky / white wall washout with a
    small dark hummingbird silhouette.

    Compresses highlights, lifts mid-shadows, boosts local contrast and a bit
    of saturation so iridescent greens read better against glare.
    """
    if bgr is None or bgr.size == 0:
        return bgr
    img = bgr
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Strong local contrast (tiles small enough for feeder ports)
    clahe = cv2.createCLAHE(clipLimit=3.8, tileGridSize=(6, 6))
    l2 = clahe.apply(l)

    # Tone curve: lift lower midtones, roll off top highlights (washed BG)
    x = l2.astype(np.float32) / 255.0
    # Soft shoulder on bright end
    y = np.clip(1.22 * x - 0.28 * (x ** 2.2), 0.0, 1.0)
    # Gamma lift midtones (hummer body often sits here against glare)
    y = np.power(np.clip(y, 1e-6, 1.0), 0.74)
    l3 = (y * 255.0).astype(np.uint8)

    out = cv2.cvtColor(cv2.merge([l3, a, b]), cv2.COLOR_LAB2BGR)

    # Mild saturation for green/rufous plumage vs pale BG
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.18, 0, 255)
    # Slight value rebalance
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.02, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Edge unsharp — tiny birds are mostly silhouette/edge energy
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    out = cv2.addWeighted(out, 1.45, blur, -0.45, 0)
    return out


def outdoor_balance(
    bgr: np.ndarray,
    *,
    strength: float = 0.65,
) -> np.ndarray:
    """
    Fast software exposure / white-balance for Kinect v2 outdoor feeders.

    Kinect color AE often locks on bright lawn. We estimate WB/levels on a
    small downscale (cheap) then apply channel gains + soft stretch.
    """
    if bgr is None or bgr.size == 0:
        return bgr
    img = bgr
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    s = float(np.clip(strength, 0.0, 1.0))
    if s < 0.05:
        return img

    # Stats on tiny preview — O(50k) not O(2M)
    small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mid = (gray > 25) & (gray < 230)
    gains = [1.0, 1.0, 1.0]
    if int(np.count_nonzero(mid)) > 200:
        means = [float(np.mean(small[:, :, c][mid])) + 1e-3 for c in range(3)]
        target = float(np.mean(means))
        gains = [float(np.clip(target / m, 0.78, 1.32)) for m in means]
        gains = [1.0 + s * (g - 1.0) for g in gains]

    # Percentiles on small image for soft levels
    flat = small.reshape(-1, 3).astype(np.float32)
    lo = np.percentile(flat, 5, axis=0)
    hi = np.percentile(flat, 96, axis=0)
    span = np.maximum(hi - lo, 12.0)

    # Single float32 workspace (was two full-frame float32 copies → ~50MB alloc/frame
    # on 1080p, thrashing the host under MemoryHigh when vision+live both ran this).
    out = img.astype(np.float32, copy=True)
    for c in range(3):
        ch = out[:, :, c]
        ch *= gains[c]
        ch -= lo[c]
        ch *= 255.0 / span[c]
    blend = 0.75 * s
    if blend < 0.99:
        # in-place lerp: out = (1-blend)*img + blend*out
        out *= blend
        out += (1.0 - blend) * img.astype(np.float32, copy=False)
    return np.clip(out, 0, 255).astype(np.uint8)


def enhance_zoom_portrait(bgr: np.ndarray) -> np.ndarray:
    """
    High-quality still enhance for feeder zoom crops (sun or overcast).

    Tuned for close hummingbird / songbird portraits after auto-zoom:
    - Outdoor WB + levels (handles lawn-biased AE and gray days)
    - Stronger local contrast on crop (subject fills frame)
    - Gentle denoise + unsharp so feathers read cleanly
    - Slight saturation for iridescence without neon skin/feeder plastic
    """
    if bgr is None or bgr.size == 0:
        return bgr
    img = bgr
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    # Start from balanced exposure (works for bright and cloudy)
    try:
        img = outdoor_balance(img, strength=0.70)
    except Exception:
        pass

    st = shade_stats(img)
    # Cloudy / flat: lift more; harsh sun: protect highlights
    if st["p90"] >= 220 and st["dynamic_range"] >= 140:
        clip, gamma, us = 2.8, 0.88, 0.55
    elif st["mean"] < 85:
        clip, gamma, us = 3.4, 0.72, 0.50
    elif st["mean"] < 120:
        clip, gamma, us = 3.0, 0.80, 0.48
    else:
        clip, gamma, us = 2.4, 0.90, 0.42

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(6, 6))
    l2 = clahe.apply(l)
    # Mild denoise on L only (keep chroma sharp)
    l2 = cv2.bilateralFilter(l2, d=5, sigmaColor=18, sigmaSpace=18)
    inv = 1.0 / max(0.05, float(gamma))
    table = np.array(
        [((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8
    )
    l2 = cv2.LUT(l2, table)
    out = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    # Subtle vibrance: boost low-sat more than high-sat
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1]
    boost = 1.0 + 0.22 * (1.0 - sat / 255.0)
    hsv[:, :, 1] = np.clip(sat * boost, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Unsharp for feather edge detail
    blur = cv2.GaussianBlur(out, (0, 0), 1.1)
    out = cv2.addWeighted(out, 1.0 + us, blur, -us, 0)
    return out


def shade_stats(bgr: np.ndarray) -> dict[str, float]:
    """Quick scene stats for adaptive tuning."""
    if bgr is None or bgr.size == 0:
        return {"mean": 0.0, "p10": 0.0, "p90": 0.0, "dynamic_range": 0.0}
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    p10 = float(np.percentile(gray, 10))
    p90 = float(np.percentile(gray, 90))
    return {
        "mean": float(np.mean(gray)),
        "p10": p10,
        "p90": p90,
        "dynamic_range": p90 - p10,
    }


def lanczos_to_long_edge(bgr: np.ndarray, target: int) -> np.ndarray:
    """
    Upscale (Lanczos) or leave native. Never downscale — callers cap first.
    Tiny hummingbird crops (~80–200 px) need one high-quality upsample, not cubic.
    """
    if bgr is None or bgr.size == 0:
        return bgr
    h, w = bgr.shape[:2]
    m = max(h, w)
    tgt = int(max(32, target))
    if m >= tgt:
        return bgr
    scale = tgt / float(m)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    interp = getattr(cv2, "INTER_LANCZOS4", cv2.INTER_CUBIC)
    return cv2.resize(bgr, (nw, nh), interpolation=interp)


def enhance_hummingbird_portrait(
    bgr: np.ndarray,
    *,
    target_side: int = 960,
) -> np.ndarray:
    """
    Gallery portrait for a tiny feeder bird.

    Order matters: denoise the native crop *before* upscale, then Lanczos to
    target, then mild local contrast. Previous path cubic-upscaled a 360 px
    compact buffer to 640 and oversharpened — that is the mushy zoom stills.
    """
    if bgr is None or bgr.size == 0:
        return bgr
    img = bgr
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    try:
        img = outdoor_balance(img, strength=0.55)
    except Exception:
        pass

    # Light chroma-preserving denoise on the native crop (cheap at ~200 px)
    try:
        img = cv2.bilateralFilter(img, d=5, sigmaColor=22, sigmaSpace=5)
    except Exception:
        pass

    h, w = img.shape[:2]
    if max(h, w) > int(target_side):
        scale = int(target_side) / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        img = lanczos_to_long_edge(img, int(target_side))

    st = shade_stats(img)
    if st["p90"] >= 220 and st["dynamic_range"] >= 140:
        clip, gamma, us = 2.2, 0.90, 0.28
    elif st["mean"] < 85:
        clip, gamma, us = 2.8, 0.78, 0.32
    elif st["mean"] < 120:
        clip, gamma, us = 2.4, 0.84, 0.28
    else:
        clip, gamma, us = 2.0, 0.92, 0.22

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    inv = 1.0 / max(0.05, float(gamma))
    table = np.array(
        [((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8
    )
    l2 = cv2.LUT(l2, table)
    out = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1]
    boost = 1.0 + 0.16 * (1.0 - sat / 255.0)
    hsv[:, :, 1] = np.clip(sat * boost, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if us > 0.05:
        blur = cv2.GaussianBlur(out, (0, 0), 0.9)
        out = cv2.addWeighted(out, 1.0 + us, blur, -us, 0)
    return out


def enhance_closeup_portrait(bgr: np.ndarray, *, target_side: int = 1280) -> np.ndarray:
    """
    Color grade a native C922 crop.

    Kinect portraits need denoise + Lanczos + unsharp because the crop is tiny.
    The Logitech is already 1080p; that path makes feathers look grainy.
    Keep outdoor WB / mild vibrance and the original pixels.
    """
    if bgr is None or getattr(bgr, "size", 0) == 0:
        return bgr
    img = bgr
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    try:
        img = outdoor_balance(img, strength=0.36)
    except Exception:
        pass

    h, w = img.shape[:2]
    cap = int(max(640, target_side or 1280))
    if max(h, w) > cap:
        sc = cap / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(w * sc)), max(1, int(h * sc))),
            interpolation=cv2.INTER_AREA,
        )

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1]
    boost = 1.0 + 0.11 * (1.0 - sat / 255.0)
    hsv[:, :, 1] = np.clip(sat * boost, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def adaptive_enhance(bgr: np.ndarray) -> np.ndarray:
    """
    Pick enhance path from scene stats.

    Washed-out feeders (high p90 + wide dynamic range) use HDR path even when
    mean brightness looks "normal" — that case was missing before and is the
    main hummingbird miss mode outdoors.
    """
    st = shade_stats(bgr)
    mean = st["mean"]
    p90 = st["p90"]
    dr = st["dynamic_range"]

    # Bright lawn / sky washout (common at ~1 m feeder FOV)
    if p90 >= 190:
        return enhance_feeder_hdr(bgr)
    if mean >= 100 and p90 >= 185:
        return enhance_feeder_hdr(bgr)
    if p90 >= 200 and dr >= 120:
        return enhance_feeder_hdr(bgr)

    if mean < 55:
        return enhance_shade(bgr, clahe_clip=3.2, gamma=0.72, unsharp=0.45)
    if mean < 90:
        return enhance_shade(bgr, clahe_clip=2.6, gamma=0.82, unsharp=0.38)
    if mean < 130:
        if dr >= 140:
            return enhance_feeder_hdr(bgr)
        return enhance_shade(bgr, clahe_clip=2.4, gamma=0.85, unsharp=0.32)
    if dr >= 130 or p90 >= 180:
        return enhance_feeder_hdr(bgr)
    return enhance_shade(bgr, clahe_clip=1.8, gamma=0.92, unsharp=0.20)
