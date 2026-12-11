//! Image loading + external media open + in-app audio (RDP-safe).

use anyhow::{Context, Result};
use egui::{ColorImage, TextureHandle, TextureOptions};
use rodio::{Decoder, OutputStream, OutputStreamHandle, Sink};
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

/// Cap GPU textures kept in RAM (RDP + many zooms otherwise piles up).
const MAX_TEXTURES: usize = 12;

pub struct ImageCache {
    textures: HashMap<PathBuf, TextureHandle>,
    order: Vec<PathBuf>,
}

impl Default for ImageCache {
    fn default() -> Self {
        Self {
            textures: HashMap::new(),
            order: Vec::new(),
        }
    }
}

impl ImageCache {
    pub fn get_or_load(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
        max_side: u32,
    ) -> Option<TextureHandle> {
        if let Some(t) = self.textures.get(path) {
            // refresh LRU order
            if let Some(i) = self.order.iter().position(|p| p == path) {
                let p = self.order.remove(i);
                self.order.push(p);
            }
            return Some(t.clone());
        }
        let img = load_image(path, max_side).ok()?;
        let id = format!("img:{}", path.display());
        let tex = ctx.load_texture(id, img, TextureOptions::LINEAR);
        self.textures.insert(path.to_path_buf(), tex.clone());
        self.order.push(path.to_path_buf());
        while self.order.len() > MAX_TEXTURES {
            if let Some(old) = self.order.first().cloned() {
                self.order.remove(0);
                self.textures.remove(&old);
            } else {
                break;
            }
        }
        Some(tex)
    }

    pub fn clear(&mut self) {
        self.textures.clear();
        self.order.clear();
    }

    pub fn len(&self) -> usize {
        self.textures.len()
    }
}

pub fn load_image(path: &Path, max_side: u32) -> Result<ColorImage> {
    let dyn_img = image::open(path)
        .with_context(|| format!("open image {}", path.display()))?
        .into_rgba8();
    let (w, h) = dyn_img.dimensions();
    let (nw, nh) = if w.max(h) > max_side {
        let scale = max_side as f32 / w.max(h) as f32;
        (
            ((w as f32) * scale).round().max(1.0) as u32,
            ((h as f32) * scale).round().max(1.0) as u32,
        )
    } else {
        (w, h)
    };
    let rgba = if nw != w || nh != h {
        image::imageops::resize(&dyn_img, nw, nh, image::imageops::FilterType::Triangle)
    } else {
        dyn_img
    };
    let size = [rgba.width() as usize, rgba.height() as usize];
    Ok(ColorImage::from_rgba_unmultiplied(size, rgba.as_raw()))
}

pub fn open_external(path: &Path) -> Result<()> {
    open::that(path).with_context(|| format!("open {}", path.display()))
}

pub fn open_video_player(path: &Path) -> Result<()> {
    for bin in ["mpv", "ffplay", "vlc", "totem"] {
        if which(bin) {
            let mut cmd = Command::new(bin);
            if bin == "ffplay" {
                cmd.args(["-autoexit", "-loglevel", "quiet"]);
            }
            if bin == "mpv" {
                cmd.args(["--force-window=yes", "--keep-open=no"]);
            }
            cmd.arg(path);
            let _ = cmd.spawn().with_context(|| format!("spawn {bin}"))?;
            return Ok(());
        }
    }
    open_external(path)
}

fn which(bin: &str) -> bool {
    Command::new("which")
        .arg(bin)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// In-app player. Recreates the ALSA/Pulse stream on every play — required for
/// reliability under GNOME Remote Desktop / PipeWire (stop() kills the device
/// and subsequent Sink::try_new on the old handle yields silence).
pub struct AudioPlayer {
    stream: Option<OutputStream>,
    handle: Option<OutputStreamHandle>,
    sink: Option<Sink>,
    pub current: Option<PathBuf>,
    pub last_error: Option<String>,
}

impl AudioPlayer {
    pub fn try_new() -> Result<Self> {
        // Defer opening the device until first play (lighter idle + RDP-friendly)
        Ok(Self {
            stream: None,
            handle: None,
            sink: None,
            current: None,
            last_error: None,
        })
    }

    fn open_device(&mut self) -> Result<()> {
        // Drop any previous stream first so Pulse frees the sink
        self.sink = None;
        self.handle = None;
        self.stream = None;

        let (stream, handle) =
            OutputStream::try_default().context("open default audio output (PipeWire/Pulse)")?;
        self.stream = Some(stream);
        self.handle = Some(handle);
        Ok(())
    }

    pub fn play(&mut self, path: &Path) -> Result<()> {
        self.last_error = None;
        // Always rebuild device — RDP remote audio often invalidates after stop
        self.stop_soft();
        if let Err(e) = self.open_device() {
            self.last_error = Some(e.to_string());
            return Err(e);
        }
        let handle = self
            .handle
            .as_ref()
            .context("audio handle missing after open")?;

        let file = File::open(path).with_context(|| format!("open audio {}", path.display()))?;
        let reader = BufReader::new(file);
        let source = Decoder::new(reader).context("decode audio (need wav/mp3)")?;
        let sink = Sink::try_new(handle).context("create audio sink")?;
        sink.append(source);
        sink.set_volume(1.0);
        sink.play();
        self.current = Some(path.to_path_buf());
        self.sink = Some(sink);
        Ok(())
    }

    /// Stop playback but keep process light (release device).
    pub fn stop(&mut self) {
        self.stop_soft();
        // Fully release the sound card so RDP can reclaim it
        self.handle = None;
        self.stream = None;
        self.current = None;
        self.last_error = None;
    }

    fn stop_soft(&mut self) {
        if let Some(s) = self.sink.take() {
            s.stop();
            drop(s);
        }
        self.current = None;
    }

    pub fn is_playing(&self) -> bool {
        self.sink
            .as_ref()
            .map(|s| !s.empty() && !s.is_paused())
            .unwrap_or(false)
    }
}

/// Prefer smaller web files for preview listening (less decode CPU).
pub fn best_audio(
    root: &Path,
    mp3: &Option<String>,
    wav_web: &Option<String>,
    wav: &Option<String>,
) -> Option<PathBuf> {
    for rel in [mp3, wav_web, wav].into_iter().flatten() {
        let p = root.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn best_video(root: &Path, av_mux: &Option<String>, video: &Option<String>) -> Option<PathBuf> {
    for rel in [av_mux, video].into_iter().flatten() {
        let p = root.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn human_bytes(n: u64) -> String {
    const U: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < U.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} {}", U[i])
    } else {
        format!("{v:.1} {}", U[i])
    }
}

pub fn file_size(path: &Path) -> Option<u64> {
    path.metadata().ok().map(|m| m.len())
}

pub type SharedAudio = Arc<std::sync::Mutex<Option<AudioPlayer>>>;
