let queue = [];
let filter = "";
let current = null;
let careVal = null;

const $ = (id) => document.getElementById(id);

function todayISO() {
  const d = new Date();
  return (
    d.getFullYear() +
    "-" +
    String(d.getMonth() + 1).padStart(2, "0") +
    "-" +
    String(d.getDate()).padStart(2, "0")
  );
}

function itemKey(item) {
  return (
    item.training_key ||
    item.av_mux ||
    item.video ||
    item.wav ||
    item.still ||
    item.created ||
    ""
  );
}

async function load() {
  const day = todayISO();
  const r = await fetch(
    `/api/gallery?limit=80&slim=0&source=catalog&day=${encodeURIComponent(day)}`,
    { cache: "no-store" }
  );
  const data = await r.json();
  queue = data.items || [];
  let anns = {};
  try {
    const trList = await fetch("/api/training", { cache: "no-store" });
    if (trList.ok) {
      const listed = await trList.json();
      for (const row of listed.items || []) {
        if (row.key) anns[row.key] = row;
      }
    }
  } catch (e) { /* ignore */ }
  for (const it of queue) {
    const k = itemKey(it);
    if (k && anns[k]) it.training = anns[k];
  }
  const tr = await fetch("/api/training/export");
  const exp = await tr.json();
  $("counts").querySelector('[data-k="care"]').textContent = `care ${exp.counts.care}`;
  $("counts").querySelector('[data-k="ignore"]').textContent = `ignore ${exp.counts.ignore}`;
  $("counts").querySelector('[data-k="unlabeled"]').textContent = `unlabeled ${exp.counts.unlabeled}`;
  renderQueue();
}

function mediaUrl(item, key) {
  return item[key + "_stream"] || item[key + "_url"] || null;
}

function renderQueue() {
  const el = $("queue");
  el.innerHTML = "";
  let items = queue;
  if (filter === "audio") items = items.filter((i) => i.wav);
  if (filter === "video") items = items.filter((i) => i.video || i.av_mux);
  if (filter === "night") items = items.filter((i) => i.night || i.stream === "ir");
  if (!items.length) {
    el.innerHTML = `<p class="empty">No items in this filter.</p>`;
    return;
  }
  for (const item of items) {
    const key = itemKey(item);
    const div = document.createElement("div");
    div.className = "qitem" + (current && current.key === key ? " active" : "");
    const thumb =
      mediaUrl(item, "still") ||
      mediaUrl(item, "spectrogram") ||
      mediaUrl(item, "zoom") ||
      "";
    const t = item.training || {};
    let badge = "";
    if (t.care === true) badge = `<span class="badge-mini care">care</span>`;
    if (t.care === false) badge = `<span class="badge-mini ignore">ignore</span>`;
    div.innerHTML = `
      <div>${thumb ? `<img src="${thumb}" alt="" />` : `<div class="ph">media</div>`}</div>
      <div class="qi-meta">
        <strong>${item.label || item.type || "clip"}</strong>
        <span>${(item.created || "").replace("T", " ")}</span>
        <span>${item.trigger || item.type || ""} · ${(item.duration_sec || 0).toFixed?.(1) || "—"}s</span>
        ${badge}
      </div>`;
    div.onclick = () => select(item, key);
    el.appendChild(div);
  }
}

function select(item, key) {
  current = { item, key };
  careVal = item.training?.care ?? null;
  $("emptyWork").classList.add("hidden");
  $("work").classList.remove("hidden");
  const prev = $("preview");
  let html = "";
  if (mediaUrl(item, "av_mux") || mediaUrl(item, "video")) {
    html += `<video controls src="${mediaUrl(item, "av_mux") || mediaUrl(item, "video")}"></video>`;
  }
  if (mediaUrl(item, "still")) html += `<img src="${mediaUrl(item, "still")}" alt="" />`;
  if (mediaUrl(item, "spectrogram")) html += `<img src="${mediaUrl(item, "spectrogram")}" alt="spec" />`;
  if (mediaUrl(item, "wav")) html += `<audio controls src="${mediaUrl(item, "wav")}"></audio>`;
  prev.innerHTML = html || "<p class='empty'>No media preview</p>";
  $("species").value = item.training?.species || item.bird_hits?.[0]?.species || "";
  $("tags").value = (item.training?.tags || []).join(", ");
  $("notes").value = item.training?.notes || "";
  $("metaDump").textContent = JSON.stringify(item, null, 2);
  document.querySelectorAll(".care").forEach((b) => {
    b.classList.toggle("selected", String(b.dataset.care) === String(careVal));
  });
  renderQueue();
}

document.querySelectorAll(".chip").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".chip").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    filter = btn.dataset.q || "";
    renderQueue();
  };
});
document.querySelectorAll(".care").forEach((btn) => {
  btn.onclick = () => {
    careVal = btn.dataset.care === "true";
    document.querySelectorAll(".care").forEach((b) => b.classList.remove("selected"));
    btn.classList.add("selected");
  };
});

$("btnSave").onclick = async () => {
  if (!current) return;
  const tags = $("tags").value.split(",").map((s) => s.trim()).filter(Boolean);
  const body = {
    key: current.key,
    care: careVal,
    tags,
    notes: $("notes").value,
    species: $("species").value,
    kind: current.item.kind || "bird",
    media: {
      wav: current.item.wav,
      video: current.item.video,
      still: current.item.still,
      spectrogram: current.item.spectrogram,
      av_mux: current.item.av_mux,
      label: current.item.label,
      created: current.item.created,
    },
  };
  const r = await fetch("/api/training/tag", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    alert("Save failed");
    return;
  }
  // advance
  const idx = queue.findIndex((i) => itemKey(i) === current.key);
  await load();
  if (idx >= 0 && idx + 1 < queue.length) {
    const next = queue[idx + 1];
    select(next, itemKey(next));
  }
};

$("btnSkip").onclick = () => {
  if (!current) return;
  const idx = queue.findIndex((i) => itemKey(i) === current.key);
  if (idx >= 0 && idx + 1 < queue.length) {
    const next = queue[idx + 1];
    select(next, itemKey(next));
  }
};

$("btnRefresh").onclick = load;
$("btnExport").onclick = async () => {
  const r = await fetch("/api/training/export");
  const data = await r.json();
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "birdwatch_training_export.json";
  a.click();
};

load();
