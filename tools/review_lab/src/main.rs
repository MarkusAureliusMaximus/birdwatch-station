//! Birdwatch Review Lab — local desktop app for captures, tagging, training.
//!
//! No HTTP server. Reads/writes:
//!   data/catalog.db
//!   data/training/annotations.json
//!   data/clips/** (media files)
//!
//! Run:
//!   cargo run --release -- --root /home/minicomp/birdwatch

mod app;
mod catalog;
mod media;
mod training;

use anyhow::{bail, Context, Result};
use app::ReviewLabApp;
use std::env;
use std::path::PathBuf;

fn default_root() -> PathBuf {
    // Prefer env, then walk up from cwd, then common install path
    if let Ok(r) = env::var("BIRDWATCH_ROOT") {
        return PathBuf::from(r);
    }
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for cand in [
        cwd.clone(),
        cwd.join(".."),
        cwd.join("../.."),
        PathBuf::from("/home/minicomp/birdwatch"),
    ] {
        if cand.join("data/catalog.db").is_file() {
            return cand
                .canonicalize()
                .unwrap_or(cand);
        }
    }
    PathBuf::from("/home/minicomp/birdwatch")
}

fn parse_args() -> Result<PathBuf> {
    let mut args = env::args().skip(1);
    let mut root = default_root();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--root" | "-r" => {
                root = PathBuf::from(args.next().context("--root needs path")?);
            }
            "--help" | "-h" => {
                println!(
                    "birdwatch-review-lab — local capture review & training lab\n\
                     \n\
                     Usage:\n\
                       birdwatch-review-lab [--root PATH]\n\
                     \n\
                     Env:\n\
                       BIRDWATCH_ROOT  station root (contains data/catalog.db)\n\
                     \n\
                     Default root: {}",
                    default_root().display()
                );
                std::process::exit(0);
            }
            other => bail!("unknown arg: {other}"),
        }
    }
    if !root.join("data/catalog.db").is_file() {
        bail!(
            "catalog not found at {}/data/catalog.db — pass --root",
            root.display()
        );
    }
    Ok(root.canonicalize().unwrap_or(root))
}

fn main() -> eframe::Result<()> {
    let root = match parse_args() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e:#}");
            std::process::exit(1);
        }
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            // Fit common RDP / laptop sizes; content scrolls if shorter
            .with_inner_size([1100.0, 700.0])
            .with_min_inner_size([720.0, 480.0])
            .with_title("Birdwatch Review Lab"),
        ..Default::default()
    };

    eframe::run_native(
        "Birdwatch Review Lab",
        options,
        Box::new(move |cc| {
            match ReviewLabApp::new(root.clone(), cc) {
                Ok(app) => Ok(Box::new(app)),
                Err(e) => {
                    eprintln!("failed to start: {e:#}");
                    // still show empty window message via panic path
                    panic!("failed to start review lab: {e:#}");
                }
            }
        }),
    )
}
