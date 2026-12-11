# Local sound & species ID models

**Everything runs offline on this station.** Model weights are downloaded once into
`models/`; inference uses ONNX Runtime **CPUExecutionProvider only** (never Azure or
any cloud endpoint). No audio leaves the machine for identification.

## Installed models (real-time + post-capture)

| Model | File(s) | Role | Runtime |
|-------|---------|------|---------|
| **YOLOv8n** | `yolov8n.onnx` | Visual bird boxes (seen vs heard) | ONNX CPU |
| **YAMNet** | `yamnet.tflite` + class map | Human / car / bell / dog / engine gate + **non-bird shelf** | TFLite CPU |
| **BirdNET GLOBAL 6K v2.4** | `birdnet.onnx` + `birdnet_labels.txt` | Species ID (3 s @ 48 kHz) | ONNX CPU |
| **BirdNET meta (range)** | `birdnet_data_model.onnx` | Lat/lon week filter (Silverdale) + PNW allow-list | ONNX CPU |
| **Google Perch v2** | `perch_v2.onnx` + `perch_labels.csv` | Multi-taxa ID (5 s @ 32 kHz) | ONNX CPU |
| **birdnetlib Analyzer** | package cache | Existing TF BirdNET path | TensorFlow CPU |
| **spectral_v2** | code | Heuristic fallback (night / reject path) | CPU |

## Seen vs heard (saves video bandwidth)

| Signal | Video? | Dashboard |
|--------|--------|-----------|
| YOLO bird on camera (within `seen_window_sec`, default 15 s) | Yes | **Seen** chip |
| Audio bird ID only (no recent camera bird) | **No** — audio + spectrogram only | **Heard** chip |
| Vision presence / night IR motion clip | Always | **Seen** |

Config (`audio_events`):

```yaml
video_only_when_seen: true
seen_window_sec: 15
sync_video: true
```

## Non-bird shelf (dashboard stays birds-only)

When `shelf_nonbirds: true`, human speech, cars/engines, bells/chimes, dogs, tools,
etc. are flagged and **symlinked** under:

```
data/shelf/nonbirds/<YYYY-MM-DD>/<reason>/
```

Original files remain under `data/clips/` and `data/library/`. The main bird gallery
hides shelved items; open the **Non-birds** chip to review them.

**Classifier for shelf (no extra download required):**

1. **YAMNet** (already in `models/yamnet.tflite`) — AudioSet labels: Speech, Vehicle,
   Engine, Siren, Alarm, Dog, Bell, Music, …
2. **Label lexicon** in `bird_audio._label_nonbird` — maps BirdNET/Perch false tags
   (Human vocal, Engine, Chime, Cough, …)
3. Event meta keywords (`human`, `engine`, `transport`, `dog`, `speech`, …)

### Optional models you *can* download for deeper offline review

These are **not required** for the live station. Use them if you want a batch
review pass later (script-friendly, still CPU / local only):

| Model | Why download | How |
|-------|----------------|-----|
| **YAMNet** (already installed) | Best general non-bird shelf for human/car/bell | `scripts/download_models.py` |
| **PANNs / CNN14** (AudioSet) | Stronger multi-label scene tags for cars, speech, bells | Manual ONNX/PyTorch weights → future hook |
| **OpenL3** or **VGGish** | Embedding similarity for clustering “odd” clips | Manual |
| **Whisper tiny/base (GGML/ONNX)** | Detect *spoken language* in clips (privacy: keep local) | Optional offline download only if you want speech timestamps |
| **BEATs / AST** | Research-grade AudioSet classifiers | Manual |

**Recommendation for this station:** stick with **YAMNet + BirdNET + Perch** for
automation. They already cover humans, vehicles, bells, dogs, and machinery well
enough to keep the bird dashboard clean. Add Whisper only if you need
“is there talking?” timestamps in the shelf.

## Offline guarantee

- `birdwatch.onnx_runtime_local.make_session()` **only** allows `CPUExecutionProvider`.
- The onnxruntime wheel may *list* `AzureExecutionProvider` as available; we never select it.
- Download script (`scripts/download_models.py`) is the only intentional network step
  (fetching weights into `models/`). After that, station can run air-gapped.

## Day identification policy

1. YAMNet hard-rejects dog / door / bang  
2. BirdNET (lib + ONNX) and Perch scores merged  
3. **PNW allow-list + range model** — extra-limital names go to `review/exotic/`  
4. Perch insects / frogs / mammals go to `library/wildlife/` (not birds)  
5. Keep only **named local species ≥ `bird_confidence`** (default 0.38)  
6. Spectral-only labels are **not** saved by day  
7. Analog + Kinect both trigger (chip band on analog); unknowns need both mics  
8. Non-bird survivors → shelf (hidden from bird feed)

Silverdale feeder coordinates:

```yaml
audio_events:
  lat: 47.66
  lon: -122.68
  bird_confidence: 0.38
  shelf_nonbirds: true
  video_only_when_seen: true
```

## Install / re-download

```bash
cd ~/birdwatch
.venv/bin/python scripts/download_models.py
systemctl --user restart birdwatch
# or: scripts/start_birdwatch.sh
```

Check status: `bird_backend` should include `birdnet_onnx` and/or `perch_onnx`.

## Sources (weights only — no runtime phone-home)

- BirdNET ONNX: https://huggingface.co/justinchuby/BirdNET-onnx  
- Perch ONNX: https://huggingface.co/justinchuby/Perch-onnx  
- Perch labels: https://huggingface.co/cgeorgiaw/Perch  
- YAMNet: Google AudioSet storage  

## Not used for real-time ID

- Cloud chat LLMs / vision APIs  
- Any remote ONNX EP (Azure, etc.)  
