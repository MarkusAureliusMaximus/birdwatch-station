(() => {
  const mixMeterWrap = document.getElementById("mixMeterWrap");
  const chMeters = document.getElementById("chMeters");
  const metaRow = document.getElementById("metaRow");
  const srBadge = document.getElementById("srBadge");
  const liveDot = document.getElementById("liveDot");
  const listenToggle = document.getElementById("listenToggle");
  const gain = document.getElementById("gain");
  const gainVal = document.getElementById("gainVal");
  const mixWater = document.getElementById("mixWaterfall");
  const waveCanvas = document.getElementById("waveCanvas");
  const specCanvas = document.getElementById("specCanvas");

  const COLORS = ["#3dcf7a", "#6aa8ff", "#f0b429", "#e85d4c"];
  let mixMeterEl = null;
  let chEls = [];
  let audioCtx = null;
  let nextTime = 0;
  let ws = null;
  let lastOk = false;
  let pending = null;
  let rafId = 0;
  // Incremental waterfall buffer (oldest → newest)
  let wfBuf = [];
  const WF_MAX = 96;

  function ensureUI(n) {
    if (!mixMeterEl) {
      mixMeterWrap.innerHTML = "";
      const m = document.createElement("div");
      m.className = "meter mix";
      m.innerHTML = `
        <div class="label"><strong>Mix (all mics)</strong><span class="db">— dB</span></div>
        <div class="bar-track tall">
          <div class="bar-rms" style="background:linear-gradient(90deg,#145a32,#3dcf7a)"></div>
          <div class="bar-peak"></div>
        </div>
        <div class="peak-hz">peak — Hz · thr —</div>`;
      mixMeterWrap.appendChild(m);
      mixMeterEl = m;
    }
    if (chEls.length === n) return;
    chMeters.innerHTML = "";
    chEls = [];
    for (let i = 0; i < n; i++) {
      const el = document.createElement("div");
      el.className = "ch-meter";
      el.innerHTML = `
        <span class="ch-lab" style="color:${COLORS[i]}">Ch ${i}</span>
        <div class="bar-track">
          <div class="bar-rms" style="background:${COLORS[i]}"></div>
        </div>
        <span class="ch-db">—</span>`;
      chMeters.appendChild(el);
      chEls.push(el);
    }
  }

  // Magma-like colormap similar to saved spectrograms (quiet=black, hot=yellow)
  function heat(v) {
    const x = Math.max(0, Math.min(1, v));
    // Approximate inferno/magma used in clip spectrograms
    const r = Math.floor(255 * Math.min(1, Math.pow(x, 0.55) * 1.15));
    const g = Math.floor(255 * Math.max(0, Math.min(1, (x - 0.2) * 1.5)));
    const b = Math.floor(255 * Math.max(0, Math.min(1, 0.9 - x * 1.1 + (x < 0.25 ? x * 2 : 0))));
    const p = Math.floor(20 + 60 * Math.min(1, x * 3));
    return [Math.max(r, p >> 2), g, Math.max(b, p >> 1)];
  }

  function sizeCanvas(canvas, fallbackH) {
    const ctx = canvas.getContext("2d", { alpha: false });
    const dpr = Math.min(1.5, window.devicePixelRatio || 1);
    const cssW = canvas.clientWidth || 900;
    const cssH = canvas.clientHeight || fallbackH;
    const w = Math.max(280, Math.floor(cssW * dpr));
    const h = Math.max(80, Math.floor(cssH * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { ctx, w, h, dpr };
  }

  function drawWaveform(samples) {
    const { ctx, w, h, dpr } = sizeCanvas(waveCanvas, 120);
    ctx.fillStyle = "#0a0e0c";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(80,110,90,0.35)";
    ctx.lineWidth = dpr;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    if (!samples || !samples.length) {
      ctx.fillStyle = "#5a6a60";
      ctx.font = `${12 * dpr}px sans-serif`;
      ctx.fillText("waiting…", 12 * dpr, 20 * dpr);
      return;
    }
    // Filled waveform like DAW meters
    ctx.beginPath();
    for (let i = 0; i < samples.length; i++) {
      const x = (i / (samples.length - 1 || 1)) * w;
      const y = h / 2 - samples[i] * (h * 0.42);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = samples.length - 1; i >= 0; i--) {
      const x = (i / (samples.length - 1 || 1)) * w;
      const y = h / 2 + samples[i] * (h * 0.42);
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(61,207,122,0.25)";
    ctx.fill();
    ctx.strokeStyle = "#3dcf7a";
    ctx.lineWidth = 1.25 * dpr;
    ctx.stroke();
  }

  function drawSpectrum(bins, fMin, fMax, peakHz) {
    const { ctx, w, h, dpr } = sizeCanvas(specCanvas, 150);
    ctx.fillStyle = "#0a0e0c";
    ctx.fillRect(0, 0, w, h);
    if (!bins || !bins.length) return;
    const n = bins.length;
    const barW = Math.max(1, w / n);
    for (let i = 0; i < n; i++) {
      const v = bins[i] || 0;
      const bh = v * (h - 18 * dpr);
      const [R, G, B] = heat(v);
      ctx.fillStyle = `rgb(${R},${G},${B})`;
      ctx.fillRect(i * barW, h - 16 * dpr - bh, Math.ceil(barW) + 0.5, bh);
    }
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    ctx.fillRect(0, h - 16 * dpr, w, 16 * dpr);
    ctx.fillStyle = "#b8c8bc";
    ctx.font = `${11 * dpr}px sans-serif`;
    const f0 = fMin || 80, f1 = fMax || 24000;
    [f0, 8000, 16000, f1]
      .filter((f, i, a) => f >= f0 && f <= f1 && a.indexOf(f) === i)
      .forEach((f) => {
        const x = ((f - f0) / (f1 - f0)) * w;
        const lab = f >= 1000 ? (f / 1000).toFixed(0) + "k" : String(Math.round(f));
        ctx.fillText(lab, Math.min(w - 28 * dpr, Math.max(2, x - 6 * dpr)), h - 4 * dpr);
      });
    if (peakHz && peakHz > f0 && peakHz < f1) {
      const px = ((peakHz - f0) / (f1 - f0)) * w;
      ctx.strokeStyle = "rgba(255,255,255,0.55)";
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h - 16 * dpr);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  function drawWaterfall(rows, fMin, fMax, peakHz) {
    if (!mixWater) return;
    const { ctx, w, h, dpr } = sizeCanvas(mixWater, 400);
    ctx.fillStyle = "#050805";
    ctx.fillRect(0, 0, w, h);
    if (!rows || !rows.length) {
      ctx.fillStyle = "#5a6a60";
      ctx.font = `${13 * dpr}px sans-serif`;
      ctx.fillText("waiting for waterfall…", 14 * dpr, 28 * dpr);
      return;
    }
    const nRows = rows.length;
    const nBins = rows[0].length || 1;
    // Use ImageData once per paint — still cheap with 72×96
    const img = ctx.createImageData(w, h);
    const data = img.data;
    for (let y = 0; y < h; y++) {
      const ri = Math.min(nRows - 1, Math.floor((y / h) * nRows));
      const row = rows[ri];
      for (let x = 0; x < w; x++) {
        const bi = Math.min(nBins - 1, Math.floor((x / w) * nBins));
        const [R, G, B] = heat(row[bi] || 0);
        const o = (y * w + x) * 4;
        data[o] = R;
        data[o + 1] = G;
        data[o + 2] = B;
        data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    const axisH = Math.floor(18 * dpr);
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    ctx.fillRect(0, h - axisH, w, axisH);
    ctx.fillStyle = "#c5d4c8";
    ctx.font = `${11 * dpr}px sans-serif`;
    const f0 = fMin || 80, f1 = fMax || 24000;
    [f0, 1000, 4000, 8000, 12000, 16000, 20000, 24000, f1]
      .filter((f, i, a) => f >= f0 && f <= f1 && a.indexOf(f) === i)
      .forEach((f) => {
        const x = ((f - f0) / (f1 - f0)) * w;
        const label = f >= 1000 ? (f / 1000).toFixed(0) + "k" : String(Math.round(f));
        ctx.fillText(label, Math.min(w - 28 * dpr, Math.max(2, x - 6 * dpr)), h - 4 * dpr);
      });
    if (peakHz && peakHz > f0 && peakHz < f1) {
      const px = ((peakHz - f0) / (f1 - f0)) * w;
      ctx.strokeStyle = "rgba(255,255,255,0.55)";
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h - axisH);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  function applySpectrum(data) {
    pending = data;
    if (!rafId) rafId = requestAnimationFrame(paint);
  }

  function paint() {
    rafId = 0;
    const data = pending;
    if (!data) return;

    lastOk = !!data.ok;
    liveDot.classList.toggle("on", !!data.ok);
    liveDot.classList.toggle("stale", !data.ok);
    const n = data.channels || data.levels?.length || 4;
    ensureUI(n);
    const liveTag = data.ok ? "LIVE" : data.stale ? "STALE" : "WAIT";
    srBadge.textContent =
      `${data.sample_rate || "—"} Hz · ${data.mic || "mix"} · ${liveTag}` +
      (data.backend ? ` · ${data.backend}` : "") +
      (data.mix_spectrum?.f_max ? ` · 0–${Math.round(data.mix_spectrum.f_max/1000)}k` : "");

    const lvl =
      data.mix_level_rel != null ? data.mix_level_rel :
      data.mix_level != null ? data.mix_level : 0;
    if (mixMeterEl) {
      const pct = Math.min(100, Math.max(data.ok ? 2 : 1, lvl * 100));
      mixMeterEl.querySelector(".bar-rms").style.width = pct + "%";
      mixMeterEl.querySelector(".bar-peak").style.left = `calc(${pct}% - 2px)`;
      mixMeterEl.querySelector(".db").textContent = `${(data.mix_db ?? -99).toFixed(1)} dB`;
      const thr = data.event_threshold != null ? Number(data.event_threshold).toExponential(2) : "—";
      mixMeterEl.querySelector(".peak-hz").textContent =
        `peak ${data.peak_hz != null ? Math.round(data.peak_hz) : "—"} Hz · thr ${thr}` +
        (data.events_night != null ? ` · night blips ${data.events_night}` : "");
    }

    (data.levels || []).forEach((lv, i) => {
      const el = chEls[i];
      if (!el) return;
      const l = lv.level_rel != null ? lv.level_rel : (lv.level ?? 0);
      el.querySelector(".bar-rms").style.width = Math.min(100, Math.max(1, l * 100)) + "%";
      el.querySelector(".ch-db").textContent = `${(lv.db ?? -99).toFixed(0)}`;
    });

    drawWaveform(data.waveform);

    const ms = data.mix_spectrum;
    if (ms) drawSpectrum(ms.bins, ms.f_min, ms.f_max, data.peak_hz);

    // Prefer incremental row; fall back to full rows
    if (data.wf_row && data.wf_row.length) {
      wfBuf.push(data.wf_row);
      if (wfBuf.length > WF_MAX) wfBuf = wfBuf.slice(-WF_MAX);
    } else if (data.mix_waterfall?.rows?.length) {
      wfBuf = data.mix_waterfall.rows.slice(-WF_MAX);
    }
    const fMin = data.mix_waterfall?.f_min ?? data.mix_spectrum?.f_min ?? 80;
    const fMax = data.mix_waterfall?.f_max ?? data.mix_spectrum?.f_max ?? 24000;
    drawWaterfall(wfBuf, fMin, fMax, data.peak_hz);

    metaRow.textContent =
      `buffer ${data.filled_sec?.toFixed?.(1) ?? "—"}s · mix ${(data.mix_db ?? -99).toFixed(1)} dB` +
      (data.peak_hz ? ` · peak ~${Math.round(data.peak_hz)} Hz` : "") +
      (data.noise_floor != null ? ` · floor ${Number(data.noise_floor).toExponential(2)}` : "") +
      (data.event_threshold != null ? ` · thr ${Number(data.event_threshold).toExponential(2)}` : "") +
      (data.events_night != null ? ` · night ${data.events_night}` : "") +
      ` · gain ${data.listen_gain ?? "—"}` +
      (data.note ? ` · ${data.note}` : "");
  }

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/audio`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => { if (lastOk) liveDot.classList.add("on"); sendListen(); };
    ws.onclose = () => { liveDot.classList.remove("on"); setTimeout(connect, 1500); };
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "spectrum" || msg.levels || msg.mix_waterfall || msg.waveform) {
            applySpectrum(msg);
          }
        } catch (e) { /* ignore */ }
      } else if (ev.data instanceof ArrayBuffer) {
        playPcm(ev.data);
      }
    };
  }

  function ensureAudioCtx(sr) {
    if (!audioCtx) {
      // Let browser pick rate; we'll resample if needed via AudioBuffer
      try {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: sr });
      } catch (e) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      }
      nextTime = audioCtx.currentTime;
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }
    return audioCtx;
  }

  function sendListen() {
    if (!ws || ws.readyState !== 1) return;
    // User gesture unlocks AudioContext (required by browsers)
    if (listenToggle.checked) ensureAudioCtx(24000);
    ws.send(JSON.stringify({
      listen: !!listenToggle.checked,
      channel: -1,
      gain: parseFloat(gain.value),
      agc: true,
    }));
  }

  function playPcm(buf) {
    if (!listenToggle.checked) return;
    const u8 = new Uint8Array(buf);
    if (u8.length < 8) return;
    if (u8[0] !== 0x50 || u8[1] !== 0x43 || u8[2] !== 0x4d || u8[3] !== 0x30) return;
    const sr = new DataView(buf).getUint32(4, true);
    const samples = new Int16Array(buf, 8);
    if (!samples.length) return;
    const ctx = ensureAudioCtx(sr);
    const f32 = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) f32[i] = samples[i] / 32768;
    // Extra client-side gain for quiet outdoor (browser volume is often low)
    const clientGain = 1.8;
    for (let i = 0; i < f32.length; i++) {
      let v = f32[i] * clientGain;
      // soft clip
      f32[i] = Math.tanh(v);
    }
    let ab;
    try {
      ab = ctx.createBuffer(1, f32.length, sr);
      ab.copyToChannel(f32, 0);
    } catch (e) {
      // Fallback if sample rate rejected
      ab = ctx.createBuffer(1, f32.length, ctx.sampleRate);
      ab.copyToChannel(f32, 0);
    }
    const src = ctx.createBufferSource();
    src.buffer = ab;
    const g = ctx.createGain();
    g.gain.value = 1.0;
    src.connect(g);
    g.connect(ctx.destination);
    const t = Math.max(nextTime, ctx.currentTime + 0.015);
    try {
      src.start(t);
      nextTime = t + ab.duration * 0.95; // slight overlap avoid gaps
    } catch (e) { /* ignore */ }
  }

  listenToggle.onchange = () => {
    if (listenToggle.checked) {
      ensureAudioCtx(24000);
      // Some browsers need resume on the click path
      if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
    }
    sendListen();
  };
  gain.oninput = () => {
    gainVal.textContent = parseFloat(gain.value).toFixed(1) + "×";
    sendListen();
  };
  // Higher default for outdoor Kinect over LAN
  gain.min = "1";
  gain.max = "16";
  gain.value = "8";
  gainVal.textContent = "8×";

  // Light poll fallback (~5 Hz) — WS is primary; poll fills gaps on flaky Wi‑Fi
  async function poll() {
    try {
      const r = await fetch("/api/audio/spectrum?light=1&t=" + Date.now(), {
        cache: "no-store",
      });
      if (!r.ok) return;
      applySpectrum(await r.json());
    } catch (e) { /* ignore */ }
  }
  setInterval(poll, 200);
  poll();
  connect();
})();
