//! Main egui application: browse, review, tag, train.

use crate::catalog::{discover_zooms, Catalog, Event, Filter, SpeciesRow};
use crate::media::{
    best_audio, best_video, file_size, human_bytes, open_external, open_video_player, ImageCache,
    SharedAudio,
};
use crate::training::{Annotation, TrainingStore};
use eframe::egui;
use std::path::PathBuf;

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Events,
    Species,
    Training,
    Sql,
    About,
}

pub struct ReviewLabApp {
    root: PathBuf,
    catalog: Catalog,
    training: TrainingStore,
    filter: Filter,
    events: Vec<Event>,
    species: Vec<SpeciesRow>,
    selected: Option<i64>,
    tab: Tab,
    status: String,
    images: ImageCache,
    audio: SharedAudio,
    // training edit buffers
    edit_species: String,
    edit_scientific: String,
    edit_kind: String,
    edit_notes: String,
    edit_tags: String,
    edit_care: Option<bool>,
    // SQL lab
    sql: String,
    sql_cols: Vec<String>,
    sql_rows: Vec<Vec<String>>,
    // UI
    show_spectrogram: bool,
    show_zoom_gallery: bool,
    days: Vec<(String, i64)>,
    types: Vec<(String, i64)>,
    event_count: i64,
}

impl ReviewLabApp {
    pub fn new(root: PathBuf, cc: &eframe::CreationContext<'_>) -> anyhow::Result<Self> {
        // Dark-ish theme
        let mut style = (*cc.egui_ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(6.0, 4.0);
        cc.egui_ctx.set_style(style);

        let catalog = Catalog::open(&root)?;
        let training = TrainingStore::open(&root)?;
        let event_count = catalog.count_events().unwrap_or(0);
        let days = catalog.list_days().unwrap_or_default();
        let types = catalog.list_types().unwrap_or_default();
        let species = catalog.list_species().unwrap_or_default();
        let filter = Filter::default();
        let events = catalog.query_events(&filter).unwrap_or_default();
        let selected = events.first().map(|e| e.id);

        let audio = std::sync::Arc::new(std::sync::Mutex::new(crate::media::AudioPlayer::try_new().ok()));

        Ok(Self {
            root,
            catalog,
            training,
            filter,
            events,
            species,
            selected,
            tab: Tab::Events,
            status: format!("Loaded {event_count} events from catalog"),
            images: ImageCache::default(),
            audio,
            edit_species: String::new(),
            edit_scientific: String::new(),
            edit_kind: String::new(),
            edit_notes: String::new(),
            edit_tags: String::new(),
            edit_care: None,
            sql: "SELECT day, species, COUNT(*) n FROM events GROUP BY day, species ORDER BY day DESC, n DESC LIMIT 50".into(),
            sql_cols: Vec::new(),
            sql_rows: Vec::new(),
            show_spectrogram: true,
            show_zoom_gallery: true,
            days,
            types,
            event_count,
        })
    }

    fn refresh_list(&mut self) {
        match self.catalog.query_events(&self.filter) {
            Ok(ev) => {
                self.status = format!("{} events match filters", ev.len());
                if let Some(id) = self.selected {
                    if !ev.iter().any(|e| e.id == id) {
                        self.selected = ev.first().map(|e| e.id);
                    }
                } else {
                    self.selected = ev.first().map(|e| e.id);
                }
                self.events = ev;
                self.load_edit_from_selection();
            }
            Err(e) => self.status = format!("Query failed: {e:#}"),
        }
    }

    fn selected_event(&self) -> Option<&Event> {
        let id = self.selected?;
        self.events.iter().find(|e| e.id == id)
    }

    fn load_edit_from_selection(&mut self) {
        let Some(ev) = self.selected_event().cloned() else {
            return;
        };
        let key = Catalog::training_key(&ev);
        let ann = self.training.get(&key).cloned();
        self.edit_species = ann
            .as_ref()
            .map(|a| a.species.clone())
            .filter(|s| !s.is_empty())
            .or(ev.species.clone())
            .unwrap_or_default();
        self.edit_scientific = ann
            .as_ref()
            .map(|a| a.kind.clone()) // no scientific field forced
            .filter(|_| false)
            .or(ev.scientific.clone())
            .unwrap_or_default();
        self.edit_scientific = ev.scientific.clone().unwrap_or_default();
        self.edit_kind = ann
            .as_ref()
            .map(|a| a.kind.clone())
            .filter(|s| !s.is_empty())
            .or(ev.kind.clone())
            .unwrap_or_else(|| "bird".into());
        self.edit_notes = ann.as_ref().map(|a| a.notes.clone()).unwrap_or_default();
        self.edit_tags = ann
            .as_ref()
            .map(|a| a.tags.join(", "))
            .unwrap_or_default();
        self.edit_care = ann.as_ref().and_then(|a| a.care);
    }

    fn save_training(&mut self) {
        let Some(ev) = self.selected_event().cloned() else {
            self.status = "No event selected".into();
            return;
        };
        let key = Catalog::training_key(&ev);
        let tags: Vec<String> = self
            .edit_tags
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let mut media = std::collections::BTreeMap::new();
        for (k, v) in [
            ("wav", &ev.wav),
            ("video", &ev.video),
            ("still", &ev.still),
            ("spectrogram", &ev.spectrogram),
            ("av_mux", &ev.av_mux),
            ("mp3", &ev.mp3),
        ] {
            if let Some(p) = v {
                media.insert(k.to_string(), serde_json::Value::String(p.clone()));
            }
        }
        if let Some(c) = &ev.created {
            media.insert("created".into(), serde_json::Value::String(c.clone()));
        }
        if let Some(l) = &ev.label {
            media.insert("label".into(), serde_json::Value::String(l.clone()));
        }
        let ann = Annotation {
            key: key.clone(),
            media,
            tags,
            care: self.edit_care,
            notes: self.edit_notes.clone(),
            species: self.edit_species.clone(),
            kind: self.edit_kind.clone(),
            created: None,
            updated: None,
        };
        match self.training.upsert(ann) {
            Ok(()) => {
                // also update catalog species fields
                let _ = self.catalog.update_species_label(
                    ev.id,
                    &self.edit_species,
                    &self.edit_scientific,
                    &self.edit_kind,
                );
                self.status = format!("Saved training annotation for {key}");
                self.refresh_list();
            }
            Err(e) => self.status = format!("Save failed: {e:#}"),
        }
    }

    fn play_audio(&mut self) {
        let Some(ev) = self.selected_event() else {
            return;
        };
        let Some(path) = best_audio(&self.root, &ev.mp3, &ev.wav_web, &ev.wav) else {
            self.status = "No audio file on disk".into();
            return;
        };
        let mut guard = match self.audio.lock() {
            Ok(g) => g,
            Err(e) => {
                self.status = format!("Audio lock poisoned: {e}");
                return;
            }
        };
        // Recreate player if missing (first play or after hard error)
        if guard.is_none() {
            *guard = crate::media::AudioPlayer::try_new().ok();
        }
        if let Some(player) = guard.as_mut() {
            match player.play(&path) {
                Ok(()) => {
                    self.status = format!(
                        "▶ Playing {} ({})",
                        path.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
                        human_bytes(file_size(&path).unwrap_or(0))
                    );
                }
                Err(e) => {
                    self.status = format!(
                        "Audio play failed: {e:#} — try “Open audio ext” (system player)"
                    );
                }
            }
        } else {
            self.status = "Audio device unavailable — use Open audio ext".into();
        }
    }

    fn stop_audio(&mut self) {
        if let Ok(mut g) = self.audio.lock() {
            if let Some(p) = g.as_mut() {
                p.stop();
            }
        }
        self.status = "Audio stopped".into();
    }

    fn open_audio_external(&mut self) {
        let Some(ev) = self.selected_event() else {
            return;
        };
        let Some(path) = best_audio(&self.root, &ev.mp3, &ev.wav_web, &ev.wav) else {
            self.status = "No audio file on disk".into();
            return;
        };
        self.stop_audio();
        match open_external(&path) {
            Ok(()) => self.status = format!("Opened in system player: {}", path.display()),
            Err(e) => self.status = format!("Open audio failed: {e:#}"),
        }
    }

    fn open_video(&mut self) {
        let Some(ev) = self.selected_event() else {
            return;
        };
        let Some(path) = best_video(&self.root, &ev.av_mux, &ev.video) else {
            self.status = "No video file on disk".into();
            return;
        };
        match open_video_player(&path) {
            Ok(()) => self.status = format!("Opened video {}", path.display()),
            Err(e) => self.status = format!("Open video failed: {e:#}"),
        }
    }
}

impl eframe::App for ReviewLabApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Birdwatch Review Lab");
                ui.separator();
                ui.selectable_value(&mut self.tab, Tab::Events, "Events");
                ui.selectable_value(&mut self.tab, Tab::Species, "Species");
                ui.selectable_value(&mut self.tab, Tab::Training, "Training");
                ui.selectable_value(&mut self.tab, Tab::Sql, "SQL");
                ui.selectable_value(&mut self.tab, Tab::About, "About");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Reload").clicked() {
                        self.images.clear();
                        self.species = self.catalog.list_species().unwrap_or_default();
                        self.days = self.catalog.list_days().unwrap_or_default();
                        self.types = self.catalog.list_types().unwrap_or_default();
                        self.event_count = self.catalog.count_events().unwrap_or(0);
                        self.refresh_list();
                    }
                    ui.label(format!("{} events · {}", self.event_count, self.root.display()));
                });
            });
            ui.label(&self.status);
        });

        match self.tab {
            Tab::Events => self.ui_events(ctx),
            Tab::Species => self.ui_species(ctx),
            Tab::Training => self.ui_training(ctx),
            Tab::Sql => self.ui_sql(ctx),
            Tab::About => self.ui_about(ctx),
        }
    }
}

impl ReviewLabApp {
    fn ui_events(&mut self, ctx: &egui::Context) {
        // Compact left rail — fits short RDP windows
        egui::SidePanel::left("filters")
            .default_width(220.0)
            .width_range(180.0..=320.0)
            .resizable(true)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("left_filters")
                    .show(ui, |ui| {
                        ui.heading("Filters");
                        ui.horizontal(|ui| {
                            ui.label("Search");
                            if ui
                                .text_edit_singleline(&mut self.filter.text)
                                .lost_focus()
                                && ui.input(|i| i.key_pressed(egui::Key::Enter))
                            {
                                self.refresh_list();
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("Species");
                            ui.text_edit_singleline(&mut self.filter.species);
                        });
                        ui.horizontal(|ui| {
                            ui.label("Day");
                            egui::ComboBox::from_id_salt("day")
                                .selected_text(if self.filter.day.is_empty() {
                                    "any".into()
                                } else {
                                    self.filter.day.clone()
                                })
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(self.filter.day.is_empty(), "any")
                                        .clicked()
                                    {
                                        self.filter.day.clear();
                                    }
                                    for (d, n) in &self.days {
                                        if ui
                                            .selectable_label(
                                                self.filter.day == *d,
                                                format!("{d} ({n})"),
                                            )
                                            .clicked()
                                        {
                                            self.filter.day = d.clone();
                                        }
                                    }
                                });
                        });
                        ui.horizontal(|ui| {
                            ui.label("Type");
                            egui::ComboBox::from_id_salt("type")
                                .selected_text(if self.filter.type_.is_empty() {
                                    "any".into()
                                } else {
                                    self.filter.type_.clone()
                                })
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(self.filter.type_.is_empty(), "any")
                                        .clicked()
                                    {
                                        self.filter.type_.clear();
                                    }
                                    for (t, n) in &self.types {
                                        if ui
                                            .selectable_label(
                                                self.filter.type_ == *t,
                                                format!("{t} ({n})"),
                                            )
                                            .clicked()
                                        {
                                            self.filter.type_ = t.clone();
                                        }
                                    }
                                });
                        });
                        ui.checkbox(&mut self.filter.night_only, "Night only");
                        ui.checkbox(&mut self.filter.day_only, "Day only");
                        ui.checkbox(&mut self.filter.has_video, "Has video");
                        ui.checkbox(&mut self.filter.has_audio, "Has audio");
                        ui.horizontal(|ui| {
                            ui.label("Limit");
                            ui.add(egui::DragValue::new(&mut self.filter.limit).range(20..=2000));
                        });
                        if ui.button("Apply filters").clicked() {
                            self.refresh_list();
                        }
                        ui.separator();
                        ui.heading(format!("Events ({})", self.events.len()));
                    });
                // Event list fills remaining height
                egui::ScrollArea::vertical()
                    .id_salt("event_list")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for ev in &self.events {
                            let selected = self.selected == Some(ev.id);
                            let label = format!(
                                "{} · {} · {}",
                                ev.created
                                    .as_deref()
                                    .unwrap_or("?")
                                    .replace('T', " ")
                                    .chars()
                                    .take(16)
                                    .collect::<String>(),
                                ev.species
                                    .as_deref()
                                    .or(ev.label.as_deref())
                                    .unwrap_or("?"),
                                ev.type_.as_deref().unwrap_or("?")
                            );
                            let mut rich = egui::RichText::new(label).small();
                            if ev.night {
                                rich = rich.color(egui::Color32::from_rgb(140, 180, 255));
                            }
                            let key = Catalog::training_key(ev);
                            if self.training.get(&key).and_then(|a| a.care) == Some(true) {
                                rich = rich.strong();
                            }
                            if ui.selectable_label(selected, rich).clicked() {
                                self.selected = Some(ev.id);
                            }
                        }
                    });
            });

        static LAST: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
        let cur = self.selected.unwrap_or(-1);
        if LAST.swap(cur, std::sync::atomic::Ordering::Relaxed) != cur {
            self.load_edit_from_selection();
            self.images.clear();
            self.stop_audio();
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            // Critical for RDP / short windows: everything scrolls
            egui::ScrollArea::vertical()
                .id_salt("detail_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let Some(ev) = self.selected_event().cloned() else {
                        ui.label("Select an event from the list.");
                        return;
                    };
                    // Fit previews to window width
                    let avail_w = ui.available_width().max(200.0);
                    let preview_w = (avail_w * 0.48).clamp(160.0, 360.0);

                    ui.horizontal_wrapped(|ui| {
                        ui.heading(
                            ev.species
                                .as_deref()
                                .or(ev.label.as_deref())
                                .unwrap_or("Event"),
                        );
                        if ev.night {
                            ui.colored_label(egui::Color32::LIGHT_BLUE, "NIGHT");
                        }
                        ui.label(ev.type_.as_deref().unwrap_or(""));
                        ui.label(ev.created.as_deref().unwrap_or(""));
                    });
                    ui.label(format!(
                        "day {} · conf {:.2} · dur {:.1}s · {}",
                        ev.day,
                        ev.confidence.unwrap_or(0.0),
                        ev.duration_sec.unwrap_or(0.0),
                        ev.trigger.as_deref().unwrap_or("—")
                    ));
                    if let Some(hits) = &ev.bird_hits_json {
                        if hits != "[]" {
                            ui.collapsing("Bird hits JSON", |ui| {
                                ui.monospace(hits);
                            });
                        }
                    }

                    ui.horizontal_wrapped(|ui| {
                        if ui.button("▶ Play audio").clicked() {
                            self.play_audio();
                        }
                        if ui.button("■ Stop").clicked() {
                            self.stop_audio();
                        }
                        if ui
                            .button("🔊 Open audio ext")
                            .on_hover_text("System player (best under Remote Desktop)")
                            .clicked()
                        {
                            self.open_audio_external();
                        }
                        if ui.button("🎬 Open video").clicked() {
                            self.open_video();
                        }
                        if ui.button("📂 Still folder").clicked() {
                            if let Some(p) = self.catalog.resolve_media(&ev.still) {
                                if let Some(parent) = p.parent() {
                                    let _ = open_external(parent);
                                }
                            }
                        }
                    });

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.show_spectrogram, "Spectrogram");
                        ui.checkbox(&mut self.show_zoom_gallery, "Zoom gallery");
                    });

                    ui.horizontal_top(|ui| {
                        if let Some(p) = self.catalog.resolve_media(&ev.still) {
                            if let Some(tex) = self.images.get_or_load(ctx, &p, 480) {
                                let size = tex.size_vec2();
                                let scale = preview_w / size.x.max(1.0);
                                ui.vertical(|ui| {
                                    ui.label(format!(
                                        "Still {}",
                                        file_size(&p).map(human_bytes).unwrap_or_default()
                                    ));
                                    ui.image((tex.id(), size * scale));
                                });
                            }
                        } else {
                            ui.label("No still");
                        }

                        if self.show_spectrogram {
                            if let Some(p) = self.catalog.resolve_media(&ev.spectrogram) {
                                if let Some(tex) = self.images.get_or_load(ctx, &p, 480) {
                                    let size = tex.size_vec2();
                                    let scale = preview_w / size.x.max(1.0);
                                    ui.vertical(|ui| {
                                        ui.label("Spectrogram");
                                        ui.image((tex.id(), size * scale));
                                    });
                                }
                            }
                        }
                    });

                    if self.show_zoom_gallery {
                        let zooms = discover_zooms(&self.root, &ev.still, &ev.video);
                        // Cap textures: only first 8 in UI
                        let zooms: Vec<_> = zooms.into_iter().take(8).collect();
                        if !zooms.is_empty() {
                            ui.separator();
                            ui.label(format!("Zoom gallery (showing {})", zooms.len()));
                            egui::ScrollArea::horizontal().show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    for z in &zooms {
                                        if let Some(tex) = self.images.get_or_load(ctx, z, 280) {
                                            let size = tex.size_vec2();
                                            let scale = 120.0 / size.y.max(1.0);
                                            if ui
                                                .add(egui::ImageButton::new((
                                                    tex.id(),
                                                    size * scale,
                                                )))
                                                .on_hover_text(z.display().to_string())
                                                .clicked()
                                            {
                                                let _ = open_external(z);
                                            }
                                        }
                                    }
                                });
                            });
                        }
                    }

                    ui.separator();
                    ui.collapsing("Paths on disk", |ui| {
                        for (name, rel) in [
                            ("video", &ev.video),
                            ("av_mux", &ev.av_mux),
                            ("wav", &ev.wav),
                            ("mp3", &ev.mp3),
                            ("wav_web", &ev.wav_web),
                            ("still", &ev.still),
                            ("spectrogram", &ev.spectrogram),
                            ("lib_species", &ev.lib_species_dir),
                        ] {
                            if let Some(r) = rel {
                                let p = self.root.join(r);
                                let ok = if p.is_file() || p.is_dir() {
                                    "✓"
                                } else {
                                    "✗"
                                };
                                ui.monospace(format!("{ok} {name}: {r}"));
                            }
                        }
                    });

                    ui.separator();
                    ui.heading("Tag / train");
                    ui.horizontal(|ui| {
                        ui.label("Species");
                        ui.text_edit_singleline(&mut self.edit_species);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Scientific");
                        ui.text_edit_singleline(&mut self.edit_scientific);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Kind");
                        ui.text_edit_singleline(&mut self.edit_kind);
                        ui.label("Tags");
                        ui.text_edit_singleline(&mut self.edit_tags);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Care:");
                        if ui
                            .selectable_label(self.edit_care == Some(true), "✓ Care")
                            .clicked()
                        {
                            self.edit_care = Some(true);
                        }
                        if ui
                            .selectable_label(self.edit_care == Some(false), "✗ Ignore")
                            .clicked()
                        {
                            self.edit_care = Some(false);
                        }
                        if ui
                            .selectable_label(self.edit_care.is_none(), "— Unset")
                            .clicked()
                        {
                            self.edit_care = None;
                        }
                    });
                    ui.label("Notes");
                    ui.add(
                        egui::TextEdit::multiline(&mut self.edit_notes)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY),
                    );
                    ui.horizontal(|ui| {
                        if ui.button("💾 Save annotation").clicked() {
                            self.save_training();
                        }
                        let key = Catalog::training_key(&ev);
                        if ui.button("Delete annotation").clicked() {
                            let _ = self.training.delete(&key);
                            self.status = "Annotation deleted".into();
                            self.load_edit_from_selection();
                        }
                    });
                    ui.small(format!("key: {}", Catalog::training_key(&ev)));
                    // bottom padding so last controls aren't flush with window edge
                    ui.add_space(24.0);
                });
        });
    }

    fn ui_species(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading(format!("Species ({} rows)", self.species.len()));
            ui.label("Click a species to filter the Events tab.");
            egui::ScrollArea::vertical().show(ui, |ui| {
                egui::Grid::new("sp").striped(true).show(ui, |ui| {
                    ui.strong("Name");
                    ui.strong("Scientific");
                    ui.strong("Count");
                    ui.strong("Max conf");
                    ui.strong("Last seen");
                    ui.end_row();
                    let mut pick: Option<String> = None;
                    for sp in &self.species {
                        if ui.button(&sp.name).clicked() {
                            pick = Some(sp.name.clone());
                        }
                        ui.label(sp.scientific.as_deref().unwrap_or(""));
                        ui.label(sp.total_count.to_string());
                        ui.label(format!("{:.2}", sp.max_confidence.unwrap_or(0.0)));
                        ui.label(sp.last_seen.as_deref().unwrap_or(""));
                        ui.end_row();
                    }
                    if let Some(name) = pick {
                        self.filter.species = name;
                        self.tab = Tab::Events;
                        self.refresh_list();
                    }
                });
            });
        });
    }

    fn ui_training(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            let (care, ignore, unlab) = self.training.counts();
            ui.heading("Training set");
            ui.label(format!(
                "care={care}  ignore={ignore}  unlabeled={unlab}  ·  {}",
                self.training.path().display()
            ));
            if ui.button("Export JSON split (care/ignore/unlabeled) to clipboard").clicked() {
                let v = self.training.export_split();
                let text = serde_json::to_string_pretty(&v).unwrap_or_default();
                ui.ctx().copy_text(text);
                self.status = "Training export copied to clipboard".into();
            }
            if ui.button("Write export to data/training/export_split.json").clicked() {
                let v = self.training.export_split();
                let path = self.root.join("data/training/export_split.json");
                if let Ok(t) = serde_json::to_string_pretty(&v) {
                    if std::fs::write(&path, t).is_ok() {
                        self.status = format!("Wrote {}", path.display());
                    }
                }
            }
            ui.separator();
            let items: Vec<Annotation> = self.training.list().into_iter().cloned().collect();
            egui::ScrollArea::vertical().show(ui, |ui| {
                for a in items {
                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            ui.strong(&a.key);
                            match a.care {
                                Some(true) => ui.colored_label(egui::Color32::LIGHT_GREEN, "CARE"),
                                Some(false) => ui.colored_label(egui::Color32::LIGHT_RED, "IGNORE"),
                                None => ui.label("unset"),
                            };
                        });
                        ui.label(format!(
                            "species={} kind={} tags={:?}",
                            a.species, a.kind, a.tags
                        ));
                        if !a.notes.is_empty() {
                            ui.label(&a.notes);
                        }
                    });
                }
            });
        });
    }

    fn ui_sql(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("SQL lab (read-only SELECT)");
            ui.label("Direct access to catalog.db — organization & training queries.");
            ui.add(
                egui::TextEdit::multiline(&mut self.sql)
                    .desired_rows(6)
                    .font(egui::TextStyle::Monospace),
            );
            if ui.button("Run").clicked() {
                match self.catalog.raw_sql_preview(&self.sql, 200) {
                    Ok((cols, rows)) => {
                        self.sql_cols = cols;
                        self.sql_rows = rows;
                        self.status = format!("{} rows", self.sql_rows.len());
                    }
                    Err(e) => {
                        self.status = format!("SQL error: {e:#}");
                        self.sql_cols.clear();
                        self.sql_rows.clear();
                    }
                }
            }
            ui.separator();
            egui::ScrollArea::both().show(ui, |ui| {
                egui::Grid::new("sqlgrid").striped(true).show(ui, |ui| {
                    for c in &self.sql_cols {
                        ui.strong(c);
                    }
                    if !self.sql_cols.is_empty() {
                        ui.end_row();
                    }
                    for row in &self.sql_rows {
                        for cell in row {
                            ui.label(cell);
                        }
                        ui.end_row();
                    }
                });
            });
        });
    }

    fn ui_about(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Birdwatch Review Lab");
            ui.label("Local-only desktop app — no web server, no sockets for media.");
            ui.label(format!("Station root: {}", self.root.display()));
            ui.label(format!("Catalog: {}", self.root.join("data/catalog.db").display()));
            ui.label(format!(
                "Training: {}",
                self.training.path().display()
            ));
            ui.separator();
            ui.label("Features:");
            ui.label("• Browse all catalog events (video, audio, A/V, stills, spectrograms)");
            ui.label("• Filter by day / type / species / night / media");
            ui.label("• Play audio in-app (rodio); open video in mpv/ffplay/vlc");
            ui.label("• Zoom gallery discovery from stills on disk");
            ui.label("• Tag, care/ignore, species correction → training JSON + catalog");
            ui.label("• Species totals from SQLite; read-only SQL lab");
            ui.separator();
            ui.label("Keyboard: use filters + list; Save annotation after edits.");
        });
    }
}
