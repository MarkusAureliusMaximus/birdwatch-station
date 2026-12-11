//! SQLite catalog access for Birdwatch `data/catalog.db`.

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Event {
    pub id: i64,
    pub uid: String,
    pub created: Option<String>,
    pub day: String,
    pub hour: Option<i64>,
    pub type_: Option<String>,
    pub label: Option<String>,
    pub trigger: Option<String>,
    pub night: bool,
    pub duration_sec: Option<f64>,
    pub peak_rms: Option<f64>,
    pub confidence: Option<f64>,
    pub species: Option<String>,
    pub scientific: Option<String>,
    pub kind: Option<String>,
    pub bird_hits_json: Option<String>,
    pub wav: Option<String>,
    pub wav_web: Option<String>,
    pub mp3: Option<String>,
    pub video: Option<String>,
    pub av_mux: Option<String>,
    pub spectrogram: Option<String>,
    pub still: Option<String>,
    pub lib_species_dir: Option<String>,
    pub lib_date_dir: Option<String>,
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SpeciesRow {
    pub name: String,
    pub scientific: Option<String>,
    pub first_seen: Option<String>,
    pub last_seen: Option<String>,
    pub total_count: i64,
    pub max_confidence: Option<f64>,
    pub is_spectral: bool,
}

#[derive(Debug, Clone)]
pub struct Filter {
    pub text: String,
    pub species: String,
    pub day: String,
    pub type_: String,
    pub night_only: bool,
    pub day_only: bool,
    pub has_video: bool,
    pub has_audio: bool,
    pub unlabeled_only: bool,
    pub limit: i64,
}

impl Default for Filter {
    fn default() -> Self {
        Self {
            text: String::new(),
            species: String::new(),
            day: String::new(),
            type_: String::new(),
            night_only: false,
            day_only: false,
            has_video: false,
            has_audio: false,
            unlabeled_only: false,
            limit: 500,
        }
    }
}

pub struct Catalog {
    pub root: PathBuf,
    conn: Connection,
}

impl Catalog {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let db = root.join("data/catalog.db");
        let conn = Connection::open(&db)
            .with_context(|| format!("open catalog {}", db.display()))?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;")?;
        Ok(Self { root, conn })
    }

    pub fn abs(&self, rel: &str) -> PathBuf {
        let rel = rel.trim_start_matches('/');
        if Path::new(rel).is_absolute() {
            PathBuf::from(rel)
        } else {
            self.root.join(rel)
        }
    }

    pub fn resolve_media(&self, rel: &Option<String>) -> Option<PathBuf> {
        let r = rel.as_ref()?;
        if r.is_empty() {
            return None;
        }
        let p = self.abs(r);
        if p.is_file() {
            Some(p)
        } else {
            None
        }
    }

    /// Training-compatible media key (matches Python TrainingStore.key_for).
    pub fn training_key(ev: &Event) -> String {
        ev.av_mux
            .clone()
            .or_else(|| ev.video.clone())
            .or_else(|| ev.wav.clone())
            .or_else(|| ev.still.clone())
            .or_else(|| ev.created.clone())
            .unwrap_or_else(|| format!("id:{}", ev.id))
    }

    pub fn count_events(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT COUNT(*) FROM events", [], |r| r.get(0))?)
    }

    pub fn list_days(&self) -> Result<Vec<(String, i64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT day, COUNT(*) n FROM events GROUP BY day ORDER BY day DESC",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
        Ok(rows.filter_map(|x| x.ok()).collect())
    }

    pub fn list_types(&self) -> Result<Vec<(String, i64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT COALESCE(type,'(null)'), COUNT(*) n FROM events GROUP BY type ORDER BY n DESC",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
        Ok(rows.filter_map(|x| x.ok()).collect())
    }

    pub fn list_species(&self) -> Result<Vec<SpeciesRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT name, scientific, first_seen, last_seen, total_count, max_confidence, is_spectral
             FROM species ORDER BY total_count DESC, name ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(SpeciesRow {
                name: r.get(0)?,
                scientific: r.get(1)?,
                first_seen: r.get(2)?,
                last_seen: r.get(3)?,
                total_count: r.get(4)?,
                max_confidence: r.get(5)?,
                is_spectral: r.get::<_, i64>(6).unwrap_or(0) != 0,
            })
        })?;
        Ok(rows.filter_map(|x| x.ok()).collect())
    }

    pub fn query_events(&self, f: &Filter) -> Result<Vec<Event>> {
        let mut sql = String::from(
            "SELECT id, uid, created, day, hour, type, label, trigger, night,
                    duration_sec, peak_rms, confidence, species, scientific, kind,
                    bird_hits_json, wav, wav_web, mp3, video, av_mux, spectrogram,
                    still, lib_species_dir, lib_date_dir, updated_at
             FROM events WHERE 1=1",
        );
        let mut binds: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();

        if f.night_only {
            sql.push_str(" AND night=1");
        }
        if f.day_only {
            sql.push_str(" AND night=0");
        }
        if f.has_video {
            sql.push_str(" AND (video IS NOT NULL OR av_mux IS NOT NULL)");
        }
        if f.has_audio {
            sql.push_str(" AND (wav IS NOT NULL OR mp3 IS NOT NULL OR wav_web IS NOT NULL)");
        }
        if !f.day.is_empty() {
            sql.push_str(" AND day=?");
            binds.push(Box::new(f.day.clone()));
        }
        if !f.type_.is_empty() {
            sql.push_str(" AND type=?");
            binds.push(Box::new(f.type_.clone()));
        }
        if !f.species.is_empty() {
            sql.push_str(" AND (species LIKE ? OR label LIKE ? OR scientific LIKE ?)");
            let pat = format!("%{}%", f.species);
            binds.push(Box::new(pat.clone()));
            binds.push(Box::new(pat.clone()));
            binds.push(Box::new(pat));
        }
        if !f.text.is_empty() {
            sql.push_str(
                " AND (label LIKE ? OR species LIKE ? OR trigger LIKE ? OR uid LIKE ?
                       OR wav LIKE ? OR video LIKE ? OR bird_hits_json LIKE ?)",
            );
            let pat = format!("%{}%", f.text);
            for _ in 0..7 {
                binds.push(Box::new(pat.clone()));
            }
        }

        sql.push_str(" ORDER BY created DESC, id DESC LIMIT ?");
        binds.push(Box::new(f.limit.max(10)));

        let mut stmt = self.conn.prepare(&sql)?;
        let params: Vec<&dyn rusqlite::types::ToSql> =
            binds.iter().map(|b| b.as_ref()).collect();
        let rows = stmt.query_map(params.as_slice(), map_event)?;
        Ok(rows.filter_map(|x| x.ok()).collect())
    }

    pub fn get_event(&self, id: i64) -> Result<Option<Event>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, uid, created, day, hour, type, label, trigger, night,
                    duration_sec, peak_rms, confidence, species, scientific, kind,
                    bird_hits_json, wav, wav_web, mp3, video, av_mux, spectrogram,
                    still, lib_species_dir, lib_date_dir, updated_at
             FROM events WHERE id=?",
        )?;
        let row = stmt
            .query_row(params![id], map_event)
            .optional()?;
        Ok(row)
    }

    pub fn update_species_label(
        &self,
        id: i64,
        species: &str,
        scientific: &str,
        kind: &str,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE events SET species=?, scientific=?, kind=?, label=?, updated_at=datetime('now')
             WHERE id=?",
            params![species, scientific, kind, species, id],
        )?;
        Ok(())
    }

    pub fn raw_sql_preview(&self, sql: &str, limit: i64) -> Result<(Vec<String>, Vec<Vec<String>>)> {
        let sql = sql.trim().trim_end_matches(';');
        let lower = sql.to_lowercase();
        if !(lower.starts_with("select") || lower.starts_with("with") || lower.starts_with("pragma")) {
            anyhow::bail!("only SELECT / WITH / PRAGMA allowed");
        }
        if lower.contains(";") {
            anyhow::bail!("single statement only");
        }
        let wrapped = format!("SELECT * FROM ({sql}) LIMIT {limit}");
        let mut stmt = self.conn.prepare(&wrapped)?;
        let cols: Vec<String> = stmt
            .column_names()
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut rows_out = Vec::new();
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let mut v = Vec::new();
            for i in 0..cols.len() {
                let cell: Result<String, _> = row.get::<_, String>(i).or_else(|_| {
                    row.get::<_, i64>(i)
                        .map(|n| n.to_string())
                        .or_else(|_| {
                            row.get::<_, f64>(i).map(|n| format!("{n:.4}")).or_else(|_| {
                                row.get::<_, Option<Vec<u8>>>(i).map(|b| match b {
                                    Some(bytes) => format!("<blob {}B>", bytes.len()),
                                    None => "NULL".into(),
                                })
                            })
                        })
                });
                v.push(cell.unwrap_or_else(|_| "?".into()));
            }
            rows_out.push(v);
        }
        Ok((cols, rows_out))
    }
}

fn map_event(r: &rusqlite::Row<'_>) -> rusqlite::Result<Event> {
    Ok(Event {
        id: r.get(0)?,
        uid: r.get(1)?,
        created: r.get(2)?,
        day: r.get(3)?,
        hour: r.get(4)?,
        type_: r.get(5)?,
        label: r.get(6)?,
        trigger: r.get(7)?,
        night: r.get::<_, i64>(8).unwrap_or(0) != 0,
        duration_sec: r.get(9)?,
        peak_rms: r.get(10)?,
        confidence: r.get(11)?,
        species: r.get(12)?,
        scientific: r.get(13)?,
        kind: r.get(14)?,
        bird_hits_json: r.get(15)?,
        wav: r.get(16)?,
        wav_web: r.get(17)?,
        mp3: r.get(18)?,
        video: r.get(19)?,
        av_mux: r.get(20)?,
        spectrogram: r.get(21)?,
        still: r.get(22)?,
        lib_species_dir: r.get(23)?,
        lib_date_dir: r.get(24)?,
        updated_at: r.get(25)?,
    })
}

/// Discover zoom stills next to a still/video path (filesystem, not DB).
pub fn discover_zooms(root: &Path, still: &Option<String>, video: &Option<String>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stems = Vec::new();
    for rel in [still, video].into_iter().flatten() {
        let p = root.join(rel);
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            // bird_20260807_165552 or bird_20260807_165552.mp4 stem
            let base = stem.trim_end_matches("_av").trim_end_matches("_zoom");
            stems.push(base.to_string());
        }
    }
    let still_dir = root.join("data/clips/stills");
    if !still_dir.is_dir() {
        return out;
    }
    for base in stems {
        let hero = still_dir.join(format!("{base}_zoom.jpg"));
        if hero.is_file() {
            out.push(hero);
        }
        // gallery frames _zoom_01.jpg ...
        if let Ok(rd) = std::fs::read_dir(&still_dir) {
            let prefix = format!("{base}_zoom_");
            let mut extras: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with(&prefix) && n.ends_with(".jpg"))
                        .unwrap_or(false)
                })
                .collect();
            extras.sort();
            out.extend(extras);
        }
    }
    out.sort();
    out.dedup();
    out
}
