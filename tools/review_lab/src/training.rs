//! Local training annotations (`data/training/annotations.json`).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Annotation {
    pub key: String,
    #[serde(default)]
    pub media: BTreeMap<String, Value>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub care: Option<bool>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub species: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub created: Option<String>,
    #[serde(default)]
    pub updated: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoreFile {
    version: u32,
    items: BTreeMap<String, Annotation>,
}

pub struct TrainingStore {
    path: PathBuf,
    data: StoreFile,
}

impl TrainingStore {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let path = root.as_ref().join("data/training/annotations.json");
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let data = if path.is_file() {
            let text = fs::read_to_string(&path)
                .with_context(|| format!("read {}", path.display()))?;
            serde_json::from_str(&text).unwrap_or_else(|_| StoreFile {
                version: 1,
                items: BTreeMap::new(),
            })
        } else {
            StoreFile {
                version: 1,
                items: BTreeMap::new(),
            }
        };
        Ok(Self { path, data })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn get(&self, key: &str) -> Option<&Annotation> {
        self.data.items.get(key)
    }

    pub fn list(&self) -> Vec<&Annotation> {
        self.data.items.values().collect()
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let mut care = 0;
        let mut ignore = 0;
        let mut unlabeled = 0;
        for a in self.data.items.values() {
            match a.care {
                Some(true) => care += 1,
                Some(false) => ignore += 1,
                None => unlabeled += 1,
            }
        }
        (care, ignore, unlabeled)
    }

    pub fn upsert(&mut self, mut ann: Annotation) -> Result<()> {
        let now = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string();
        if ann.created.is_none() {
            ann.created = Some(now.clone());
        }
        ann.updated = Some(now);
        ann.tags.sort();
        ann.tags.dedup();
        let key = ann.key.clone();
        self.data.items.insert(key, ann);
        self.save()
    }

    pub fn delete(&mut self, key: &str) -> Result<bool> {
        let gone = self.data.items.remove(key).is_some();
        if gone {
            self.save()?;
        }
        Ok(gone)
    }

    pub fn export_split(&self) -> serde_json::Value {
        let mut care = Vec::new();
        let mut ignore = Vec::new();
        let mut unlabeled = Vec::new();
        for a in self.data.items.values() {
            match a.care {
                Some(true) => care.push(a),
                Some(false) => ignore.push(a),
                None => unlabeled.push(a),
            }
        }
        serde_json::json!({
            "care": care,
            "ignore": ignore,
            "unlabeled": unlabeled,
            "counts": {
                "care": care.len(),
                "ignore": ignore.len(),
                "unlabeled": unlabeled.len(),
            }
        })
    }

    fn save(&self) -> Result<()> {
        let tmp = self.path.with_extension("tmp");
        let text = serde_json::to_string_pretty(&self.data)?;
        fs::write(&tmp, text)?;
        fs::rename(&tmp, &self.path)?;
        Ok(())
    }
}
