(() => {
  const dayPick = document.getElementById("dayPick");
  const dayBadge = document.getElementById("dayBadge");
  const spBody = document.getElementById("spBody");
  const hourBars = document.getElementById("hourBars");
  const topList = document.getElementById("topList");

  function todayISO() {
    const d = new Date();
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${day}`;
  }

  function shiftDay(iso, delta) {
    const d = new Date(iso + "T12:00:00");
    d.setDate(d.getDate() + delta);
    return d.toISOString().slice(0, 10);
  }

  function streamPath(rel) {
    if (!rel) return null;
    let p = rel.replace(/^data\//, "");
    return "/api/file?path=" + encodeURIComponent(p);
  }

  function fmtTime(iso) {
    if (!iso) return "—";
    return String(iso).replace("T", " ").slice(11, 19) || iso.slice(0, 16);
  }

  let lastSpecies = [];

  function renderSpeciesTable(species, filter) {
    const q = (filter || "").trim().toLowerCase();
    const rows = q
      ? species.filter((s) => String(s.species || "").toLowerCase().includes(q))
      : species;
    if (!rows.length) {
      spBody.innerHTML = `<tr><td colspan="7" class="empty">${
        species.length
          ? "No species match filter."
          : "No species logged for this day yet. Station is listening."
      }</td></tr>`;
      return;
    }
    spBody.innerHTML = rows
      .map((s, i) => {
        const name = s.species || "—";
        const named = !/bird-like|spectral|motion|manual|heuristic/i.test(name);
        const maxc = Number(s.max_confidence ?? s.max_conf ?? 0);
        const avgc = Number(s.avg_confidence ?? s.avg_conf ?? maxc);
        const day = dayPick.value || todayISO();
        const href = `/?day=${encodeURIComponent(day)}&q=${encodeURIComponent(name)}`;
        return `<tr>
          <td class="rank">${i + 1}</td>
          <td class="sp"><a href="${href}">${name}</a>${named ? "" : " <small style='color:var(--muted)'>(other)</small>"}</td>
          <td><strong>${s.count}</strong></td>
          <td>${(maxc * 100).toFixed(0)}%</td>
          <td>${(avgc * 100).toFixed(0)}%</td>
          <td>${fmtTime(s.first_seen)}</td>
          <td>${fmtTime(s.last_seen)}</td>
        </tr>`;
      })
      .join("");
  }

  function render(data) {
    dayBadge.textContent = data.date || "—";
    dayPick.value = data.date || todayISO();

    const t = data.totals || {};
    const m = data.media || {};
    document.getElementById("tEvents").textContent = t.events ?? "0";
    document.getElementById("tSpecies").textContent =
      t.species_named ?? t.species ?? data.species?.length ?? "0";
    const seenN = t.seen ?? m.seen ?? "—";
    const heardN = t.heard ?? m.audio_only ?? t.audio ?? "—";
    document.getElementById("tSeen").textContent = seenN;
    document.getElementById("tHeard").textContent = heardN;
    document.getElementById("tVideo").textContent = t.video ?? m.with_video ?? "0";
    document.getElementById("tAv").textContent = t.av ?? m.av_both ?? "0";
    document.getElementById("tDayNight").textContent =
      `${t.day ?? m.day ?? 0} · ${t.night ?? m.night ?? 0}`;
    const peak = data.peak_hour;
    document.getElementById("tPeak").textContent = peak
      ? `${String(peak.hour).padStart(2, "0")}:00 (${peak.count})`
      : "—";
    // Deep-links into paged clips for this day
    const day = data.date || dayPick.value || todayISO();
    const ls = document.getElementById("linkSeen");
    const lh = document.getElementById("linkHeard");
    if (ls) ls.href = `/?day=${encodeURIComponent(day)}&kind=seen`;
    if (lh) lh.href = `/?day=${encodeURIComponent(day)}&kind=heard`;

    lastSpecies = data.species || [];
    const filt = document.getElementById("spSearch")?.value || "";
    renderSpeciesTable(lastSpecies, filt);

    const hourly = data.hourly || [];
    const maxH = Math.max(1, ...hourly.map((h) => h.count || 0));
    hourBars.innerHTML = hourly
      .map((h) => {
        const pct = Math.max(2, ((h.count || 0) / maxH) * 100);
        const top = (data.hourly_top_species || []).find((x) => x.hour === h.hour);
        const tip = top?.top?.length
          ? top.top.map(([n, c]) => `${n}×${c}`).join(", ")
          : `${h.count} events`;
        return `<div class="bar-col" title="${String(h.hour).padStart(2, "0")}:00 — ${tip}">
          <div class="bar ${h.count > maxH * 0.6 ? "hot" : ""}" style="height:${pct}%"></div>
          <span class="hlab">${h.hour}</span>
        </div>`;
      })
      .join("");

    const tops = data.top_events || [];
    if (!tops.length) {
      topList.innerHTML = `<p class="empty">No detections yet today.</p>`;
    } else {
      topList.innerHTML = tops
        .slice(0, 25)
        .map((e) => {
          const conf =
            e.confidence != null && e.confidence > 0
              ? `${(Number(e.confidence) * 100).toFixed(0)}%`
              : "—";
          const links = [];
          const mux = streamPath(e.av_mux);
          const wav = streamPath(e.wav);
          const vid = streamPath(e.video);
          if (mux) links.push(`<a href="${mux}" target="_blank" rel="noopener">▶ A/V</a>`);
          if (vid && !mux) links.push(`<a href="${vid}" target="_blank" rel="noopener">▶ Video</a>`);
          if (wav) links.push(`<a href="${wav}" target="_blank" rel="noopener">♪ Audio</a>`);
          const role =
            mux || (vid && wav) ? "A/V" : vid ? "Video" : wav ? "Audio" : "—";
          return `<div class="top-item">
            <span>${fmtTime(e.created)}</span>
            <strong title="${e.label || ""}">${e.label || e.type || "event"}</strong>
            <span class="sp">${e.species || "—"} · ${conf} · ${role}</span>
            <span class="top-links">${links.join(" · ") || "—"}</span>
          </div>`;
        })
        .join("");
    }
  }

  async function load(day) {
    const q = day ? `?day=${encodeURIComponent(day)}` : "";
    try {
      const r = await fetch("/api/stats/day" + q, { cache: "no-store" });
      if (!r.ok) throw new Error("bad status");
      render(await r.json());
    } catch (e) {
      spBody.innerHTML = `<tr><td colspan="7" class="empty">Could not load stats — is the station up?</td></tr>`;
    }
  }

  async function loadCatalog() {
    try {
      const [ov, tr] = await Promise.all([
        fetch("/api/catalog/overview", { cache: "no-store" }).then((r) => r.json()),
        fetch("/api/catalog/trend?days=14", { cache: "no-store" }).then((r) => r.json()),
      ]);
      document.getElementById("cTotal").textContent = ov.total_events ?? "0";
      document.getElementById("cSpecies").textContent = ov.named_species ?? "0";
      document.getElementById("cDays").textContent = ov.days_covered ?? "0";
      document.getElementById("cToday").textContent = ov.today_events ?? "0";
      document.getElementById("catMeta").textContent =
        `${ov.db_path || "catalog.db"} · ${ov.library_root || "data/library"}`;

      const items = tr.items || [];
      const maxE = Math.max(1, ...items.map((x) => x.events || 0));
      const bars = document.getElementById("trendBars");
      if (bars) {
        bars.innerHTML = items
          .map((x) => {
            const h = Math.max(4, ((x.events || 0) / maxE) * 100);
            return `<div class="tbar" style="height:${h}%" title="${x.day}: ${x.events} events, ${x.species || 0} species"></div>`;
          })
          .join("");
      }
      const chips = document.getElementById("topSpecies");
      if (chips) {
        const top = (ov.top_species || []).slice(0, 12);
        chips.innerHTML = top.length
          ? top
              .map((s) => {
                const href = `/?q=${encodeURIComponent(s.name || "")}`;
                return `<a class="chip-sp" href="${href}">${s.name}<b>×${s.total_count}</b></a>`;
              })
              .join("")
          : `<span class="hint">No named species yet</span>`;
      }
    } catch (e) {
      /* catalog optional on older restarts */
    }
  }

  dayPick.value = todayISO();
  document.getElementById("btnToday").onclick = () => load(todayISO());
  document.getElementById("btnRefresh").onclick = () => {
    load(dayPick.value || todayISO());
    loadCatalog();
  };
  document.getElementById("btnPrev").onclick = () => {
    const d = shiftDay(dayPick.value || todayISO(), -1);
    load(d);
  };
  document.getElementById("btnNext").onclick = () => {
    const d = shiftDay(dayPick.value || todayISO(), 1);
    load(d);
  };
  dayPick.onchange = () => load(dayPick.value);
  const spSearch = document.getElementById("spSearch");
  if (spSearch) {
    spSearch.addEventListener("input", () =>
      renderSpeciesTable(lastSpecies, spSearch.value)
    );
  }

  load(todayISO());
  loadCatalog();
  setInterval(() => {
    load(dayPick.value || todayISO());
    loadCatalog();
  }, 20000);
})();
