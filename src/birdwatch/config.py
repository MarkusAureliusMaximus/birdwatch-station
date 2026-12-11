"""Load station configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config.yaml"


class ExternalAudioCfg(BaseModel):
    """Front-panel / analog jack (ALC3234). Wider band than Kinect's 16 kHz ADC."""

    enabled: bool = False
    device: str = "plughw:0,0"
    sample_rate: int = 48000
    channels: int = 2
    # OptiPlex 3070 front pink jack is "Headphone Mic" (Headset Mic is the unused pin).
    input_source: str = "Headphone Mic"
    capture_pct: int = 55
    boost: int = 2  # 0–3 (~10 dB steps)
    duration_sec: float = 90.0
    # When true (legacy): analog owns events and Kinect only fills the ring.
    # When false: both mics trigger independently and we dedupe by time.
    events: bool = True
    exclusive: bool = False
    # Analog jack is hissier than Kinect — broadband floor (legacy / hiss guard)
    event_rms_min: float = 0.0024
    floor_mult: float = 5.5
    # Hummer/passerine chips: trigger on this band, not raw RMS
    band_lo_hz: float = 2000.0
    band_hi_hz: float = 10000.0
    band_rms_min: float = 0.00040
    band_floor_mult: float = 2.6


class AudioBufferCfg(BaseModel):
    duration_sec: float = 120.0
    sample_rate: int = 48000
    channels: int = 4
    dtype: str = "int32"
    device: str = "auto"
    external: ExternalAudioCfg = Field(default_factory=ExternalAudioCfg)


class VideoBufferCfg(BaseModel):
    duration_sec: float = 36.0
    target_fps: int = 24
    width: int = 1920
    height: int = 1080
    enable_depth: bool = False
    stream_mode: str = "both"
    depth_width: int = 512
    depth_height: int = 424


class BuffersCfg(BaseModel):
    audio: AudioBufferCfg = Field(default_factory=AudioBufferCfg)
    video: VideoBufferCfg = Field(default_factory=VideoBufferCfg)


class LightSenseCfg(BaseModel):
    """Auto IR↔RGB from scene brightness (not just wall clock)."""
    enabled: bool = True
    day_brightness: float = 40.0
    night_brightness: float = 18.0
    hold_sec: float = 40.0
    probe_interval_sec: float = 300.0
    probe_duration_sec: float = 2.5
    force_day_start: int = 10
    force_day_end: int = 16
    force_night_start: int = 21
    force_night_end: int = 5
    ema_alpha: float = 0.12
    max_brightness_age_sec: float = 180.0


class NightAudioCfg(BaseModel):
    enabled: bool = True
    start_hour: int = 20
    end_hour: int = 6
    # False = only event blips on disk (recommended). True = also write long night WAV chunks.
    continuous_archive: bool = False
    archive_chunk_minutes: int = 15
    event_rms_threshold: float = 0.006
    min_event_sec: float = 0.3
    max_event_sec: float = 30.0
    pre_roll_sec: float = 2.0
    post_roll_sec: float = 3.0
    save_spectrogram: bool = True
    spectrogram_n_fft: int = 4096
    spectrogram_hop: int = 256
    spec_fmin: float = 80.0
    spec_fmax: float = 24000.0
    spec_noise_percentile: float = 18.0
    spec_signal_percentile: float = 99.6
    spec_floor_margin_db: float = 5.0
    spec_highpass_hz: float = 80.0
    spectrogram_dpi: int = 200
    spec_dual_panel: bool = True
    spec_bird_fmin: float = 1200.0
    spec_bird_fmax: float = 14000.0
    light_sensing: LightSenseCfg = Field(default_factory=LightSenseCfg)


class AudioEventsCfg(BaseModel):
    enabled: bool = True
    day_birds_only: bool = True
    # birds = named BirdNET only. wildlife = birds + non-dog animals + unknown
    # (still hard-rejects dog / speech / cough / door).
    day_keep: str = "birds"
    day_rms_threshold: float = 0.005
    # BirdNET named-species threshold (day saves require this unless spectral allowed)
    bird_confidence: float = 0.30
    # If false (default): day never saves spectral-only "bird-call" — stops dog/door flood
    allow_spectral_day: bool = False
    # YAMNet environmental gate (dog/door/speech/engine)
    yamnet_enabled: bool = True
    yamnet_reject_thr: float = 0.22
    lat: float | None = None
    lon: float | None = None
    # Mux full video only when camera also saw a bird recently (saves disk/Wi‑Fi)
    sync_video: bool = True
    video_only_when_seen: bool = True
    seen_window_sec: float = 15.0
    # Auto-shelf non-birds (human/car/bell) out of main bird gallery
    shelf_nonbirds: bool = True
    # Drop extra-limital BirdNET/Perch names into review/exotic (Silverdale list)
    pnw_filter: bool = True
    range_thr: float = 0.03
    # Analog unknown (no ID) only kept if Kinect also triggered, or at night
    unknown_requires_both: bool = True


class AutoZoomCfg(BaseModel):
    enabled: bool = True
    margin: float = 0.55
    min_box_side: int = 28
    ema_alpha: float = 0.35
    # Outdoor: only zoom on YOLO "bird" during day (ignore motion/leaves)
    bird_only: bool = True
    min_confidence: float = 0.34
    # Max box area as fraction of frame (reject giant false boxes)
    max_box_frac: float = 0.18
    # Live HUD long-edge (Wi‑Fi). Export portraits use export_side from native crop.
    live_side: int = 640
    export_side: int = 960


class VisionClipCfg(BaseModel):
    pre_roll_sec: float = 3.0
    post_roll_sec: float = 6.0
    # While bird stays in frame, keep extending until this max visit length
    max_visit_sec: float = 24.0
    # Each re-sighting while armed pushes end by this many seconds
    extend_sec: float = 5.0
    # How many sharp zoom stills to keep per visit gallery
    zoom_gallery_count: int = 4
    save_stills: bool = True
    codec: str = "mp4v"
    zoom_jpeg_quality: int = 98
    still_jpeg_quality: int = 95
    # Full-res ring decode long-edge for hummingbird portraits (video stays thin)
    portrait_side: int = 1920
    portrait_frames: int = 4


class NightIrCfg(BaseModel):
    enabled: bool = True
    record_all_motion: bool = True
    motion_min_area: int = 400
    min_presence_sec: float = 0.8
    # Night zoom may follow compact motion; day does not
    zoom_on_motion: bool = True


class FeederZoneCfg(BaseModel):
    name: str = "feeder"
    # Normalized box [x, y, w, h] in 0–1 of full frame
    box: list[float] = Field(default_factory=lambda: [0.30, 0.25, 0.40, 0.50])


class FeederRoisCfg(BaseModel):
    """Close-range feeder ports: YOLO runs here, not on bright lawn."""

    enabled: bool = True
    zones: list[FeederZoneCfg] = Field(
        default_factory=lambda: [
            # Red hanging feeder + hover around ports (porch, not lawn)
            FeederZoneCfg(name="feeder_ports", box=[0.48, 0.04, 0.34, 0.66]),
            # Under-porch approach just left of the post
            FeederZoneCfg(name="feeder_approach", box=[0.40, 0.22, 0.16, 0.42]),
        ]
    )
    # Full-frame YOLO only every N detect ticks (yard birds outside ROIs)
    full_frame_every: int = 24
    min_input_side: int = 480
    draw_on_hud: bool = True


class CloseupCamCfg(BaseModel):
    """Logitech C9xx (or other UVC) feeder close-up camera."""

    enabled: bool = False
    device: str = "auto"
    # Match /dev/v4l/by-id names. C922 Pro Stream is 046d:0883.
    match: str = "Pro Stream|C922|C920|C930|046d:0883"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    fourcc: str = "MJPG"
    # Any degrees. 180 = hanging upside down; try 160/170/190/200 if slightly off.
    rotate: float = 180.0
    flip_h: bool = False
    flip_v: bool = False
    ring_sec: float = 16.0
    ring_fps: float = 12.0
    jpeg_quality: int = 88
    live_max_w: int = 960
    live_quality: int = 70
    # Continuous AF hunts porch boards and misses a sip. Lock the feeder plane.
    autofocus: bool = False
    focus_lock: bool = True
    # None = sweep the ROI on start (or reuse data/live/closeup_tune.json).
    focus_value: int | None = None
    # Normalized [x, y, w, h] of the sip / saucer / approach (y=0 is top).
    focus_roi: list[float] = Field(
        default_factory=lambda: [0.00, 0.18, 0.40, 0.42]
    )
    detect: bool = True
    detect_every_sec: float = 0.45
    detect_every_sec_hot: float = 0.14
    confidence: float = 0.20
    crop_margin: float = 0.70
    portrait_side: int = 1280
    hunt_on_bird: bool = True
    power_line_hz: int = 60
    sharpness: int | None = None
    attach_stills: bool = True
    stills_count: int = 3
    record_video: bool = True
    video_fps: float = 15.0
    video_max_sec: float = 12.0
    video_crf: int = 18


class DepthDetectCfg(BaseModel):
    """Kinect v2 depth hover gate at the feeder (porch shade, 0.8–1.5 m)."""

    enabled: bool = True
    # Day Color+Depth cannot use the OpenGL pipeline (segfault). CPU is ~6 fps.
    # false = keep 30 fps GL color by day; depth still runs at night (IR).
    day: bool = False
    min_mm: int = 700
    max_mm: int = 1600
    # Object must be this much closer than the static depth background
    closer_min_mm: int = 25
    closer_max_mm: int = 220
    min_area: int = 8
    max_area: int = 380
    # Depth is HUD / confirm only — never arms a clip by itself (false sips)
    arm: bool = False
    draw_on_hud: bool = True


class VisionCfg(BaseModel):
    enabled: bool = True
    detect_every_n_frames: int = 1
    model_path: str = "models/yolov8n.onnx"
    # Outdoor feeder: low enough for tiny washed-out hummers (ROI helps)
    confidence: float = 0.24
    motion_enabled: bool = True
    # Show motion boxes on HUD (yellow) but don't zoom/clip on them by day
    show_motion_boxes: bool = True
    motion_min_area: int = 280
    night_ir: NightIrCfg = Field(default_factory=NightIrCfg)
    auto_zoom: AutoZoomCfg = Field(default_factory=AutoZoomCfg)
    clip: VisionClipCfg = Field(default_factory=VisionClipCfg)
    feeder_rois: FeederRoisCfg = Field(default_factory=FeederRoisCfg)
    # CLAHE/gamma + HDR washout path for bright-BG feeders (local CPU)
    shade_enhance: bool = True
    # Keep YOLO frequent for fast hummingbirds (adaptive will not exceed 2)
    hummingbird_mode: bool = True
    max_inference_ms: int = 110
    # Motion/depth alone flooded empty-feeder sips. Keep HUD-only unless confirmed.
    arm_on_feeder_motion: bool = False
    # Seconds of YOLO bird before a visit arms
    min_presence_sec: float = 0.18
    # Per-feeder cooldown so a second sip is not dropped for 20–35 s
    zone_cooldown_sec: float = 5.0
    # ROI bird boxes at this conf still count as presence (clip gate is higher)
    roi_presence_conf: float = 0.16
    depth: DepthDetectCfg = Field(default_factory=DepthDetectCfg)
    closeup: CloseupCamCfg = Field(default_factory=CloseupCamCfg)


class ReviewCfg(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8787
    page_size: int = 12
    # Snapshot poll interval when not using MJPEG (ms) — idle glance pace
    live_snapshot_ms: int = 800
    # Continuous MJPEG is opt-in (Wi‑Fi heavy); default is JPEG snapshots
    prefer_mjpeg: bool = False
    mjpeg_fps: float = 4.0
    # Optional shared secret for future external access / reverse-proxy links.
    # Empty = open on LAN (default). When set, non-LAN clients must pass token.
    access_token: str = ""
    # When access_token is set, private/LAN IPs still work without token.
    lan_open: bool = True
    # Optional public base URL for share links, e.g. https://birds.example.com
    # (leave empty until you put the station behind a reverse proxy / tunnel)
    public_base_url: str = ""


class PathsCfg(BaseModel):
    data_root: str = "data"
    recordings: str = "data/recordings"
    clips: str = "data/clips"
    detections: str = "data/detections"
    logs: str = "logs"
    models: str = "models"


class StationCfg(BaseModel):
    name: str = "birdwatch"
    timezone: str = "UTC"


class LoggingCfg(BaseModel):
    level: str = "INFO"
    file: str = "logs/birdwatch.log"


class Settings(BaseModel):
    station: StationCfg = Field(default_factory=StationCfg)
    paths: PathsCfg = Field(default_factory=PathsCfg)
    buffers: BuffersCfg = Field(default_factory=BuffersCfg)
    night_audio: NightAudioCfg = Field(default_factory=NightAudioCfg)
    audio_events: AudioEventsCfg = Field(default_factory=AudioEventsCfg)
    vision: VisionCfg = Field(default_factory=VisionCfg)
    review: ReviewCfg = Field(default_factory=ReviewCfg)
    logging: LoggingCfg = Field(default_factory=LoggingCfg)

    root: Path = ROOT

    def abs(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    def ensure_dirs(self) -> None:
        for key in (
            self.paths.recordings,
            self.paths.clips,
            self.paths.detections,
            self.paths.logs,
            self.paths.models,
            f"{self.paths.clips}/audio",
            f"{self.paths.clips}/video",
            f"{self.paths.clips}/stills",
            f"{self.paths.detections}/audio",
            f"{self.paths.detections}/video",
            f"{self.paths.detections}/av",
            f"{self.paths.recordings}/night",
            "data/training",
            "data/live",
            "data/library/spectrograms",
        ):
            self.abs(key).mkdir(parents=True, exist_ok=True)


def load_settings(path: Path | None = None) -> Settings:
    cfg_path = path or DEFAULT_CONFIG
    data: dict[str, Any] = {}
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    return Settings(**data)
