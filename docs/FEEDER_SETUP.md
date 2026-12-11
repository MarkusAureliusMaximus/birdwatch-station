# Feeder setup — hummingbird station (no lawn backdrop)

There is **one hanging red feeder** on the porch (right of frame). The lawn is
bright and there is no backdrop board — so detection is **port-ROI only**.

## Aim the camera

1. Keep the red bottle + saucer + hover space in the **feeder_ports** box.
2. Distance **0.8–1.5 m** is ideal for Kinect + YOLO.
3. A dark board behind the ports still helps (optional). Software now ignores
   the lawn even without one.

## ROI boxes

Orange HUD outlines are the only regions YOLO and feeder-motion run on.

```yaml
vision:
  feeder_rois:
    enabled: true
    full_frame_every: 24
    zones:
      - name: feeder_ports
        box: [0.48, 0.04, 0.34, 0.66]   # bottle + saucer + hover
      - name: feeder_approach
        box: [0.40, 0.22, 0.16, 0.42]   # under-porch approach left of post
```

- **x,y** = top-left (**y=0 is the top**)
- **w,h** = fraction of the full image
- Tighten if leaves/false motion increase; widen if hummers hover outside

Then:

```bash
systemctl --user restart birdwatch
```

## Detection path

1. YOLO on feeder crops (HDR enhance per crop), every 1–2 frames.
2. Full-frame YOLO every 24th tick (yard flyovers only).
3. Port-local MOG2 + frame-diff can arm a **feeder_sip** if YOLO misses a
   0.1 s hover (lawn motion cannot arm).
4. **Day clips arm only on a YOLO bird box** (not motion/depth). The red
   bottle + printed bird graphic was triggering empty `feeder_sip` clips.
5. A still is snapped at arm time so memory-pressure exports still show the bird.
6. **Kinect depth** is HUD-only by day (`depth.day: false`, `depth.arm: false`)
   so color stays 30 fps. Night IR still publishes depth. Set `day: true` only
   to experiment — that drops color to ~6 fps on the CPU pipeline.

## Checklist when a hummer is missed

1. Is the bird **inside an orange box**?
2. Status: `presence` true during hover?
3. `live N/s` ≥ 8 and `det/1` or `det/2`? `infer_ms` under ~110?
4. If they hover left of the post, widen `feeder_approach`.
