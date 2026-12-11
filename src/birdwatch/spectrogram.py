"""High-resolution spectrogram snapshots for wildlife review."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_spectrogram(
    mono: np.ndarray,
    sample_rate: int,
    out_path: Path,
    n_fft: int = 4096,
    hop: int = 256,
    *,
    fmin: float = 80.0,
    fmax: float | None = None,
    noise_percentile: float = 18.0,
    signal_percentile: float = 99.6,
    floor_margin_db: float = 5.0,
    highpass_hz: float = 80.0,
    title: str | None = None,
    dpi: int = 200,
    dual_panel: bool = True,
    bird_fmin: float = 1200.0,
    bird_fmax: float = 14000.0,
) -> None:
    """
    Render a detailed spectrogram PNG.

    dual_panel=True (default): waveform + full Nyquist + bird-band zoom
    so chips, buzz, and harmonics are readable at full scale.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from scipy import signal

    mono = np.asarray(mono, dtype=np.float64).ravel()
    n_fft = int(n_fft)
    hop = int(hop)
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))

    mono = mono - np.mean(mono)
    if highpass_hz and highpass_hz > 0 and sample_rate > 2 * highpass_hz:
        mono = _highpass(mono, sample_rate, highpass_hz)

    peak = float(np.max(np.abs(mono)) + 1e-12)
    mono = mono / peak

    f, t, sxx = signal.spectrogram(
        mono,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=max(0, n_fft - hop),
        scaling="density",
        mode="magnitude",
    )

    nyq = float(sample_rate) / 2.0 - 1.0
    f_hi = float(fmax) if fmax is not None else nyq
    f_hi = min(max(f_hi, fmin + 100.0), nyq)

    sxx_db = 10.0 * np.log10(sxx**2 + 1e-20)
    noise_floor = np.percentile(sxx_db, noise_percentile, axis=1, keepdims=True)
    sxx_rel = np.maximum(sxx_db - noise_floor - floor_margin_db, 0.0)
    # Plot-size cap: STFT can be 2k×1k; pcolormesh twice would stall the station.
    max_t, max_f = 720, 520
    if sxx_rel.shape[1] > max_t:
        idx = np.linspace(0, sxx_rel.shape[1] - 1, max_t).astype(np.int32)
        sxx_rel = sxx_rel[:, idx]
        t = t[idx]
    if sxx_rel.shape[0] > max_f:
        idx = np.linspace(0, sxx_rel.shape[0] - 1, max_f).astype(np.int32)
        sxx_rel = sxx_rel[idx, :]
        f = f[idx]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dur = float(t[-1]) if len(t) else 1.0
    fig_w = max(8.0, min(18.0, 4.2 + dur * 1.15))
    wave_t = np.linspace(0.0, dur, num=mono.size, endpoint=False)

    def _slice(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        mask = (f >= lo) & (f <= hi)
        if not np.any(mask):
            return f, sxx_rel
        return f[mask], sxx_rel[mask, :]

    def _vlim(arr: np.ndarray) -> tuple[float, float]:
        if arr.size:
            vmax = float(np.percentile(arr, signal_percentile))
            vmax = max(vmax, 8.0)
            vmax = min(vmax, 55.0)
            return 0.0, vmax
        return 0.0, 40.0

    def _draw_spec(ax, f_plot, sxx_plot, lo: float, hi: float, ylabel: str) -> None:
        vmin, vmax = _vlim(sxx_plot)
        mesh = ax.pcolormesh(
            t,
            f_plot,
            sxx_plot,
            shading="nearest",
            cmap="turbo",
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
        ax.set_ylabel(ylabel, color="#c5d4c8", fontsize=9)
        ax.set_ylim(lo, hi)
        ax.tick_params(colors="#8fa396", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#2a3b30")
        ax.set_facecolor("#050805")
        guides = (
            (1000, "1k"),
            (4000, "4k"),
            (8000, "8k Kinect"),
            (12000, "12k"),
            (16000, "16k"),
            (20000, "20k"),
            (24000, "24k Nyquist"),
        )
        for hz, lab in guides:
            if lo < hz <= hi + 50:
                y = min(hz, hi * 0.98)
                ax.axhline(y, color="#ffffff", alpha=0.12, linewidth=0.6)
                ax.text(
                    float(t[0]) if len(t) else 0.0,
                    y,
                    f" {lab}",
                    color="#6a7a6e",
                    fontsize=7,
                    va="bottom",
                )
        return mesh

    hdr = title or (
        f"Spectrogram · {sample_rate / 1000:.0f} kHz · "
        f"{fmin:.0f}–{f_hi:.0f} Hz · n_fft={n_fft}"
    )

    use_dual = bool(dual_panel) and f_hi > 9000
    b_lo = max(float(bird_fmin), fmin)
    b_hi = min(float(bird_fmax), f_hi)
    if b_hi <= b_lo + 400:
        use_dual = False

    if use_dual:
        fig_h = 9.6
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#0e1410")
        gs = GridSpec(
            3,
            1,
            height_ratios=[0.9, 2.35, 2.7],
            hspace=0.22,
            figure=fig,
        )
        ax_w = fig.add_subplot(gs[0])
        ax_full = fig.add_subplot(gs[1], sharex=ax_w)
        ax_bird = fig.add_subplot(gs[2], sharex=ax_w)

        ax_w.set_facecolor("#050805")
        step = max(1, mono.size // 4000)
        ax_w.plot(wave_t[::step], mono[::step], color="#7dffb3", linewidth=0.5, alpha=0.9)
        ax_w.set_xlim(0.0, dur)
        ax_w.set_ylabel("amp", color="#c5d4c8", fontsize=8)
        ax_w.tick_params(colors="#8fa396", labelsize=7)
        ax_w.set_yticks([])
        for spine in ax_w.spines.values():
            spine.set_color("#2a3b30")
        ax_w.set_title(hdr, color="#e7f0e8", fontsize=10, pad=8)

        f_full, s_full = _slice(fmin, f_hi)
        mesh = _draw_spec(ax_full, f_full, s_full, fmin, f_hi, "Hz · full")
        f_b, s_b = _slice(b_lo, b_hi)
        _draw_spec(ax_bird, f_b, s_b, b_lo, b_hi, "Hz · bird band")
        ax_bird.set_xlabel("s", color="#c5d4c8", fontsize=10)
        cbar = fig.colorbar(mesh, ax=[ax_full, ax_bird], fraction=0.025, pad=0.02)
        cbar.set_label("dB above noise", color="#c5d4c8", fontsize=8)
        cbar.ax.tick_params(colors="#8fa396", labelsize=7)
    else:
        fig_h = 6.2 if f_hi > 16000 else (5.2 if f_hi > 12000 else 4.0)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#0e1410")
        f_plot, s_plot = _slice(fmin, f_hi)
        mesh = _draw_spec(ax, f_plot, s_plot, fmin, f_hi, "Hz")
        ax.set_xlabel("s", color="#c5d4c8", fontsize=10)
        ax.set_title(hdr, color="#e7f0e8", fontsize=10, pad=8)
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("dB above noise", color="#c5d4c8", fontsize=8)
        cbar.ax.tick_params(colors="#8fa396", labelsize=7)
        fig.tight_layout()

    try:
        fig.savefig(
            out_path,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            edgecolor="none",
            dpi=dpi,
        )
    finally:
        plt.close(fig)
        plt.close("all")
        del sxx, sxx_db, sxx_rel, mono
        import gc

        gc.collect()


def save_spectrogram_from_wav(
    wav_path: Path,
    out_path: Path | None = None,
    **kwargs,
) -> Path | None:
    """Load a WAV and write a dual-panel spectrogram next to it (or out_path)."""
    try:
        import soundfile as sf
    except Exception:
        return None
    wav_path = Path(wav_path)
    if not wav_path.is_file():
        return None
    data, sr = sf.read(str(wav_path), always_2d=True)
    mono = data.astype(np.float64).mean(axis=1)
    dest = Path(out_path) if out_path is not None else wav_path.with_name(
        wav_path.stem + "_spec.png"
    )
    save_spectrogram(mono, int(sr), dest, **kwargs)
    return dest if dest.is_file() else None


def _highpass(x: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    from scipy import signal

    wn = cutoff / (0.5 * sr)
    wn = min(max(wn, 1e-4), 0.99)
    sos = signal.butter(2, wn, btype="highpass", output="sos")
    try:
        return signal.sosfiltfilt(sos, x)
    except Exception:
        return signal.sosfilt(sos, x)
