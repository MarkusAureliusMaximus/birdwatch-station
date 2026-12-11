(() => {
  const PAGE = 18;
  let offset = 0;
  let total = 0;
  let species = "";
  let day = "";
  let q = "";
  let timer = 0;

  const $ = (id) => document.getElementById(id);

  function mediaUrl(item, key) {
    const rel = item[key];
    if (!rel) return "";
    if (String(rel).startsWith("http") || String(rel).startsWith("/")) return rel;
    const p = String(rel).replace(/^data\//, "");
    return `/api/file?path=${encodeURIComponent(p)}`;
  }

  function esc(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function ymd(d) {
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${dd}`;
  }

  async function load() {
    const params = new URLSearchParams({
      limit: String(PAGE),
      offset: String(offset),
    });
    if (species) params.set("species", species);
    if (day) params.set("day", day);
    if (q) params.set("q", q);
    const r = await fetch("/api/catalog/spectrograms?" + params.toString(), {
      cache: "no-store",
    });
    if (!r.ok) return;
    const data = await r.json();
    total = data.total || 0;
    $("countBadge").textContent = `${total} spectrograms`;
    const pages = Math.max(1, data.pages || 1);
    const page = data.page || 1;
    $("pageLabel").textContent = `Page ${page} / ${pages}`;
    $("pageNum").textContent = String(page);
    $("btnPagePrev").disabled = page <= 1;
    $("btnPageNext").disabled = !data.has_more;

    const list = $("speciesList");
    const keep = list.querySelector('[data-species=""]');
    list.querySelectorAll(".spec-sp:not([data-species=''])").forEach((n) => n.remove());
    for (const row of data.species || []) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "spec-sp" + (row.name === species ? " active" : "");
      b.dataset.species = row.name;
      b.innerHTML = `${esc(row.name)} <span class="n">${row.count}</span>`;
      b.addEventListener("click", () => {
        species = row.name === species ? "" : row.name;
        offset = 0;
        list.querySelectorAll(".spec-sp").forEach((el) => {
          el.classList.toggle("active", el.dataset.species === species);
        });
        load();
      });
      list.appendChild(b);
    }
    keep.classList.toggle("active", !species);

    const grid = $("specGrid");
    grid.innerHTML = "";
    if (!(data.items || []).length) {
      grid.innerHTML = `<p class="empty">No spectrograms for this filter.</p>`;
      return;
    }
    for (const it of data.items) {
      const el = document.createElement("article");
      el.className = "spec-card";
      const src = mediaUrl(it, "spectrogram");
      el.innerHTML = `
        <img src="${src}" alt="spectrogram" loading="lazy" decoding="async" />
        <div class="meta">
          <strong>${esc(it.species || it.label || "capture")}</strong>
          <span>${esc((it.created || "").replace("T", " "))}</span>
        </div>`;
      el.addEventListener("click", () => openViewer(it, src));
      grid.appendChild(el);
    }
  }

  function openViewer(it, src) {
    const dlg = $("specViewer");
    $("specTitle").textContent = `${it.species || it.label || "Spectrogram"} · ${(it.created || "").replace("T", " ")}`;
    const audio = mediaUrl(it, "mp3") || mediaUrl(it, "wav_web") || mediaUrl(it, "wav");
    const actions = [];
    if (src) actions.push(`<a href="${src}" target="_blank" rel="noopener">Full size</a>`);
    if (audio) actions.push(`<a href="${audio}" target="_blank" rel="noopener">Audio</a>`);
    $("specActions").innerHTML = actions.join(" ");
    $("specBody").innerHTML = `
      <img src="${src}" alt="full spectrogram" />
      ${audio ? `<audio controls preload="metadata" src="${audio}"></audio>` : ""}
      <p class="player-hint">Waveform · full 80 Hz–24 kHz · bird band 1.2–14 kHz</p>
    `;
    dlg.showModal();
  }

  $("btnPagePrev").addEventListener("click", () => {
    offset = Math.max(0, offset - PAGE);
    load();
  });
  $("btnPageNext").addEventListener("click", () => {
    offset += PAGE;
    load();
  });
  $("specQ").addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      q = $("specQ").value.trim();
      offset = 0;
      load();
    }, 250);
  });
  document.querySelector('[data-species=""]').addEventListener("click", () => {
    species = "";
    offset = 0;
    load();
  });

  const pick = $("dayPick");
  $("btnToday").addEventListener("click", () => {
    day = ymd(new Date());
    pick.value = day;
    offset = 0;
    load();
  });
  $("btnAllDays").addEventListener("click", () => {
    day = "";
    pick.value = "";
    offset = 0;
    load();
  });
  $("btnPrev").addEventListener("click", () => {
    if (!pick.value) pick.value = ymd(new Date());
    const d = new Date(pick.value + "T12:00:00");
    d.setDate(d.getDate() - 1);
    day = ymd(d);
    pick.value = day;
    offset = 0;
    load();
  });
  $("btnNext").addEventListener("click", () => {
    if (!pick.value) pick.value = ymd(new Date());
    const d = new Date(pick.value + "T12:00:00");
    d.setDate(d.getDate() + 1);
    day = ymd(d);
    pick.value = day;
    offset = 0;
    load();
  });
  pick.addEventListener("change", () => {
    day = pick.value || "";
    offset = 0;
    load();
  });

  load();
})();
