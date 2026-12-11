/* Capture Archive — browse all events, correct tags, export training sets */

const state = {
  offset: 0,
  limit: 48,
  total: 0,
  species: null,
  q: "",
  day: "",
  kind: "",
  onlyVideo: false,
  onlyNight: false,
  selected: null,
  care: null,
  groups: [],
};

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 3200);
}

async function loadStats() {
  const r = await fetch("/api/stats");
  const d = await r.json();
  document.getElementById("stEvents").textContent = `${d.total_events || 0} events`;
  document.getElementById("stSpecies").textContent = `${d.named_species || 0} species`;
  const t = d.training || {};
  document.getElementById("stTrain").textContent =
    `train ✓${t.care || 0} ✗${t.ignore || 0} ?${t.unlabeled || 0}`;
}

async function loadDays() {
  const r = await fetch("/api/days");
  const d = await r.json();
  const sel = document.getElementById("daySel");
  const cur = sel.value;
  sel.innerHTML = `<option value="">All days</option>` +
    (d.items || []).map((x) =>
      `<option value="${x.day}">${x.day} (${x.c})</option>`
    ).join("");
  if (cur) sel.value = cur;
}

async function loadSpecies() {
  const r = await fetch("/api/species?limit=500");
  const d = await r.json();
  state.groups = d.items || [];
  renderSpecies();
}

function renderSpecies() {
  const filt = (document.getElementById("speciesFilter").value || "").toLowerCase();
  const box = document.getElementById("speciesList");
  let items = state.groups;
  if (filt) items = items.filter((g) => (g.name || "").toLowerCase().includes(filt));
  box.innerHTML =
    `<div class="species-item ${!state.species ? "active" : ""}" data-name="">
      <span>All captures</span><span class="cnt">${state.total || "…"}</span>
    </div>` +
    items.map((g) => {
      const name = g.name || "unknown";
      const active = state.species === name ? "active" : "";
      return `<div class="species-item ${active}" data-name="${escapeAttr(name)}">
        <span title="${escapeAttr(name)}">${escapeHtml(name)}</span>
        <span class="cnt">${g.count}</span>
      </div>`;
    }).join("");
  box.querySelectorAll(".species-item").forEach((el) => {
    el.onclick = () => {
      state.species = el.dataset.name || null;
      state.offset = 0;
      renderSpecies();
      loadEvents();
    };
  });
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}
function escapeAttr(s) {
  return String(s).replace(/"/g, "&quot;");
}

async function loadEvents() {
  const params = new URLSearchParams();
  params.set("limit", String(state.limit));
  params.set("offset", String(state.offset));
  if (state.species) params.set("species", state.species);
  if (state.q) params.set("q", state.q);
  if (state.day) params.set("day", state.day);
  if (state.kind) params.set("kind", state.kind);
  if (state.onlyVideo) params.set("has_video", "true");
  if (state.onlyNight) params.set("night", "true");

  const r = await fetch("/api/events?" + params.toString());
  const d = await r.json();
  state.total = d.total || 0;
  const grid = document.getElementById("grid");
  const items = d.items || [];
  document.getElementById("capCount").textContent = `(${state.total})`;
  document.getElementById("pageInfo").textContent =
    `page ${Math.floor(state.offset / state.limit) + 1} · ${items.length} shown`;

  if (!items.length) {
    grid.innerHTML = `<p class="empty">No captures match.</p>`;
    return;
  }
  grid.innerHTML = items.map((it) => cardHtml(it)).join("");
  grid.querySelectorAll(".acard").forEach((el) => {
    el.onclick = () => selectEvent(el.dataset.uid);
  });
  renderSpecies();
}

function cardHtml(it) {
  const title = it.corrected_species || it.species || it.label || "—";
  const when = (it.created || "").replace("T", " ").slice(5, 16);
  let thumb = "";
  if (it.closeup_url) thumb = `<img src="${it.closeup_url}" loading="lazy" alt="" />`;
  else if (it.zoom_url) thumb = `<img src="${it.zoom_url}" loading="lazy" alt="" />`;
  else if (it.still_url) thumb = `<img src="${it.still_url}" loading="lazy" alt="" />`;
  else if (it.spectrogram_url)
    thumb = `<img src="${it.spectrogram_url}" loading="lazy" alt="spec" />`;
  else thumb = `<div class="ph">${it.type || "clip"}</div>`;
  let care = "";
  if (it.care === true) care = `<span class="badge-care yes">care</span>`;
  else if (it.care === false) care = `<span class="badge-care no">ignore</span>`;
  const active = state.selected && state.selected.uid === it.uid ? "active" : "";
  return `<article class="acard ${active}" data-uid="${escapeAttr(it.uid)}">
    <div class="thumb">${thumb}</div>
    <div class="meta">
      <strong title="${escapeAttr(title)}">${escapeHtml(title)}</strong>
      <span>${when}${it.night ? " · night" : ""}</span>
      ${care}
    </div>
  </article>`;
}

async function selectEvent(uid) {
  const r = await fetch("/api/event/" + encodeURIComponent(uid));
  if (!r.ok) { toast("Event not found"); return; }
  const it = await r.json();
  state.selected = it;
  state.care = it.care ?? null;

  document.getElementById("detailEmpty").classList.add("hidden");
  document.getElementById("detail").classList.remove("hidden");
  document.getElementById("dTitle").textContent =
    `${it.species || it.label || uid} · ${(it.created || "").replace("T", " ")}`;
  document.getElementById("dSpecies").value = it.corrected_species || it.species || "";
  document.getElementById("dSci").value = it.scientific || "";
  document.getElementById("dKind").value = it.corrected_kind || it.kind || "bird";
  document.getElementById("dTags").value = (it.tags || []).join(", ");
  document.getElementById("dNotes").value = it.notes || "";
  document.querySelectorAll(".care").forEach((b) => {
    b.classList.toggle("on", String(state.care) === b.dataset.care);
  });

  const prev = document.getElementById("dPreview");
  let html = "";
  if (it.closeup_av_url || it.closeup_video_url) {
    html += `<video controls playsinline preload="metadata" src="${it.closeup_av_url || it.closeup_video_url}"></video>`;
  }
  if (it.av_mux_url || it.video_url) {
    html += `<video controls playsinline preload="metadata" src="${it.av_mux_url || it.video_url}"></video>`;
  }
  if (it.mp3_url || it.wav_web_url || it.wav_url) {
    html += `<audio controls preload="metadata" src="${it.mp3_url || it.wav_web_url || it.wav_url}"></audio>`;
  }
  if (it.spectrogram_url) {
    html += `<img src="${it.spectrogram_url}" alt="spectrogram" />`;
  }
  if (it.closeup_url) {
    html += `<img src="${it.closeup_url}" alt="close-up" />`;
  }
  if (it.zoom_url) {
    html += `<img src="${it.zoom_url}" alt="zoom" />`;
  }
  if (it.still_url) {
    html += `<img src="${it.still_url}" alt="still" />`;
  }
  prev.innerHTML = html || `<p class="empty">No media files on disk for this row.</p>`;
  document.getElementById("dMeta").textContent = JSON.stringify(
    {
      uid: it.uid,
      label: it.label,
      kind: it.kind,
      confidence: it.confidence,
      night: it.night,
      wav: it.wav,
      video: it.video,
      bird_hits: it.bird_hits,
      annotation: it.annotation,
    },
    null,
    2
  );
  // highlight card
  document.querySelectorAll(".acard").forEach((el) => {
    el.classList.toggle("active", el.dataset.uid === uid);
  });
}

async function saveTag() {
  if (!state.selected) return;
  const tags = (document.getElementById("dTags").value || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const body = {
    uid: state.selected.uid,
    species: document.getElementById("dSpecies").value || null,
    scientific: document.getElementById("dSci").value || null,
    kind: document.getElementById("dKind").value || null,
    tags,
    notes: document.getElementById("dNotes").value || null,
    care: state.care,
  };
  const r = await fetch("/api/tag", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const d = await r.json();
  if (d.ok) {
    toast("Saved correction + training tag");
    loadStats();
    loadEvents();
    if (state.selected) selectEvent(state.selected.uid);
  } else toast("Save failed");
}

function wire() {
  document.getElementById("btnRefresh").onclick = () => {
    loadStats(); loadDays(); loadSpecies(); loadEvents();
  };
  document.getElementById("btnPrev").onclick = () => {
    state.offset = Math.max(0, state.offset - state.limit);
    loadEvents();
  };
  document.getElementById("btnNext").onclick = () => {
    if (state.offset + state.limit < state.total) {
      state.offset += state.limit;
      loadEvents();
    }
  };
  document.getElementById("speciesFilter").oninput = renderSpecies;
  let qTimer;
  document.getElementById("q").oninput = (e) => {
    clearTimeout(qTimer);
    qTimer = setTimeout(() => {
      state.q = e.target.value.trim();
      state.offset = 0;
      loadEvents();
    }, 280);
  };
  document.getElementById("daySel").onchange = (e) => {
    state.day = e.target.value; state.offset = 0; loadEvents();
  };
  document.getElementById("kindSel").onchange = (e) => {
    state.kind = e.target.value; state.offset = 0; loadEvents();
  };
  document.getElementById("onlyVideo").onchange = (e) => {
    state.onlyVideo = e.target.checked; state.offset = 0; loadEvents();
  };
  document.getElementById("onlyNight").onchange = (e) => {
    state.onlyNight = e.target.checked; state.offset = 0; loadEvents();
  };
  document.querySelectorAll(".care").forEach((b) => {
    b.onclick = () => {
      state.care = b.dataset.care === "true";
      document.querySelectorAll(".care").forEach((x) =>
        x.classList.toggle("on", x === b)
      );
    };
  });
  document.getElementById("btnSave").onclick = saveTag;
  document.getElementById("btnClearCare").onclick = async () => {
    if (!state.selected) return;
    state.care = null;
    document.querySelectorAll(".care").forEach((x) => x.classList.remove("on"));
    const body = {
      uid: state.selected.uid,
      species: document.getElementById("dSpecies").value || null,
      kind: document.getElementById("dKind").value || null,
      care: null,
      notes: "__clear_care__",
      tags: (document.getElementById("dTags").value || "")
        .split(",").map((s) => s.trim()).filter(Boolean),
    };
    const r = await fetch("/api/tag", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (r.ok) toast("Care flag cleared");
    else toast("Clear failed");
  };
  document.getElementById("btnExport").onclick = async () => {
    const r = await fetch("/api/training/export");
    const d = await r.json();
    toast(`Exported → ${d.export_path || "training/exports"}`);
    loadStats();
  };
  document.getElementById("btnTrain").onclick = async () => {
    const r = await fetch("/api/training/run-local", { method: "POST" });
    const d = await r.json();
    if (d.ok) {
      toast(`Dataset ready: +${d.counts.positive} / −${d.counts.negative} → ${d.manifest}`);
    } else toast("Dataset build failed");
  };
}

wire();
loadStats();
loadDays();
loadSpecies();
loadEvents();
(function liveDashLink() {
  const a = document.getElementById("liveDashLink");
  if (!a) return;
  const host = location.hostname || "127.0.0.1";
  a.href = `http://${host}:8787/`;
})();
