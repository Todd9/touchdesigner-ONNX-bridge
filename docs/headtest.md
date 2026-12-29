# Head distance test (bench)

Tool for comparing head/face models for webcam distance (Z) side by side.
It's how the bridge's head tracker was chosen; use it to try changes before
they go into the bridge. It opens the camera itself, so run it **instead of**
the bridge, not alongside it.

The test runs several head and face models side by side on a live camera or a
recorded clip. Each one's apparent head size becomes a distance in metres,
and the tool shows how much each estimate jitters. Every frame goes to a
live preview, to TouchDesigner over OSC, and to a CSV file for offline
analysis.

| Series | Model | What it measures |
|---|---|---|
| `yolo_n`, `yolo_m` | YOLOv8 head detector (nano/medium), trained on SCUT-HEAD | Head box, which works even with the face turned away |
| `scrfd`, `scrfd10g` | InsightFace SCRFD 0.5GF / 10GF | Face box + 5 keypoints (eyes, nose, mouth corners) |
| `tddfa` | 3DDFA_V2 (MobileNet-V1) | Scale of a fitted 3D face model, plus yaw/pitch/roll |
| `…_crop` | same models | Runs on a full-resolution crop around the head instead of the whole frame, so the head covers many more of the model's input pixels |
| `fused` | none (0 ms) | Geometric mean of other series' distances (`--fuse`, default `scrfd,scrfd_crop,tddfa`). Their noise is mostly independent, so averaging cuts it |
| `fused_med` | none | Running median of `fused` over 5 frames (`--median`). Removes one-frame spikes and adds 2 frames of delay; nothing heavier, so filtering stays in TouchDesigner |

Default: `yolo_n,scrfd,scrfd_crop,tddfa,fused,fused_med`. `yolo_n_crop` is still
available, but it tested worse than plain YOLO.

`tddfa` tracks its own crop from frame to frame, starting from `scrfd_crop`'s
box. `tddfa_box` instead crops from the SCRFD box every frame, which is how
3DDFA_V2's own demo works.

**Tracking:** YOLO's head box is chosen by the face detector. When SCRFD sees
a face, YOLO uses the tightest head box containing that face, so a chair back
or shelf clutter that looks like a head is ignored. When no face is visible
(the person turned away), YOLO keeps following the box it had. Turn this off
with `--yolo-anchor none`. The SCRFD series follow the face they already
have, and switch to a face at least 1.5× larger. Crop mode:
- the crop stays put until the head nears its edge or changes size a lot
  (a crop that followed the box every frame made YOLO flip between two box
  sizes)
- the whole frame is checked every 15 frames for a closer person
- a sudden size jump in the crop falls back to a full-frame pass

`fused` only starts once its sources are on a common scale (after the
automatic alignment, or after `C`).

## Install

Same as the bridge: see the [README](../README.md#install), including the
one-time model export.

## Run

```bat
python -m onnx_bridge.headtest --list-cameras
python -m onnx_bridge.headtest --camera "YoloCam S3" --mode 1920x1080@60
python -m onnx_bridge.headtest --source D:\clips\corridor_marks.mov
python -m onnx_bridge.headtest --series yolo_m_crop,scrfd10g_crop,tddfa --source clip.mov
```

With `--source`, every frame of the file is processed, as fast as the models
allow. On a live camera, frames that arrive while the models are still busy
are skipped. For a fair comparison, record in TouchDesigner (ProRes or
high-bitrate H.264, not HAP) and analyse the recording.

The preview shows the camera with each series' box (thin rectangles are the
crop regions), a live table, and a scrolling plot of distance per series.

| Key | Action |
|---|---|
| `N` / `C` / `F` | Record a calibration point while standing at the near / mid / far distance (`--calib-near 0.9`, `--calib-distance 1.5`, `--calib-far 2.4` m). Saved for later runs |
| `X` | Clear the calibration |
| `[` / `]` | Tilt −/+ 0.5° (start value `--tilt`, default 15) |
| `space` | Pause |
| `1`–`8` | Show/hide a series |
| `R` | Reset tracking and the plot |
| `Q` / `Esc` | Quit (prints a whole-run summary) |

### Calibration and what "distance" means

A face's size in the image depends on its **depth along the camera's axis**.
That's the `z` the tool reports. With the camera level, depth is exactly the
horizontal distance from the lens plane (the wall) to the face, whatever the
person's height. So:

1. **Calibrate with the camera level.** Stand with your face at the near mark
   and press `N`, then at the far mark and press `F`, measuring along the floor
   from the wall to your face. `C` (mid) adds a third point if you like.
2. Each series fits **size = K / z + b**. The `b` term is the part of a box that
   doesn't scale with distance (padding, hair), which is why single-point
   calibration made the models disagree by a few percent at other distances.
   With one point, b = 0. If the points don't fit (recorded without moving, or
   the wrong target), the tool logs a warning and falls back to one point.
3. **Mount the camera at its real angle** and set `--tilt` (degrees down) and
   `--cam-height` (lens height above the floor, metres). The calibration
   doesn't change. Wall coordinates come from depth + pixel position + tilt:
   - x (OSC `x`, CSV `wall_x`): metres to the camera's right
   - y (OSC `y`, CSV `wall_height`): head height above the floor
   - z (OSC `z`, CSV `wall_out`): horizontal distance out from the wall, which is what the
     frustum and the door trigger want

   They also use the focal length from `--hfov` (horizontal field of view,
   default 78°), so set that to the camera's real value. A wrong tilt shows up
   as the height (y) changing when you walk toward the wall; adjust with `[`/`]`
   until it doesn't.

**Table columns:** `noise` is frame-to-frame jitter in cm (a robust estimate
that ignores slow real movement). `rel` is noise as a percentage of distance,
which is the fairest single number for comparing series. `spk` counts jumps
larger than 6× the noise (the occasional big jumps a OneEuro filter lets
through). `det%` is the detection rate, and `ms` is model time.

## Analyse a run

```bat
python tools\analyze_headtest.py headtest_runs\20261214_101500_corridor_marks.csv
```

The analyzer compares **every** size metric in the CSV, not just the one
shown live: box width, height and √(w·h), SCRFD eye distance (`iod`), the
spread of the 5 keypoints (`kps`), and 3DDFA scale. For each one it reports:

- **jit%**: frame-to-frame jitter as a % of distance.
- **own%**: the part of the jitter that is the model's own noise, as opposed
  to real head movement, which every model sees. It's found by comparing
  models with each other: movement cancels in the difference between two
  models and their noise doesn't. This is the part averaging can reduce.
- **drift%**: slow error. It's how far the metric wanders from the consensus
  of all series over half a second or more, e.g. because of head pose, hair
  or a cap. Filters can't remove it.
- **What if we averaged them?**: the same numbers for averages of 2 and 3
  series, computed from the recording you already have. Use it to choose
  `--fuse`.
- **Still segments**: their spread, and each segment's mean distance, to check
  against tape marks.

It writes `_summary.txt` and `_plot.png` next to the CSV.

## OSC to TouchDesigner

The tool sends to `127.0.0.1:7402` (`--osc host:port`, `--no-osc`). Each value
has its own address, so an **OSC In CHOP** on port 7402 gets one channel per
value:

| Address | Value |
|---|---|
| `/headtest/<series>/valid` | 1 when detected this frame |
| `/headtest/<series>/x`, `/y`, `/z` | wall coordinates, metres (along the wall, height above the floor, out from the wall), as in the bridge |
| `/headtest/<series>/z_camera_axis` | depth along the camera axis, metres |
| `/headtest/<series>/u`, `/v` | head centre, 0–1 (v = 0 at the bottom) |
| `/headtest/<series>/size` | size metric, pixels |
| `/headtest/tddfa/yaw`, `/pitch`, `/roll` | degrees |
| `/headtest/fused_med/z` etc. | the averaged, de-spiked result: the one to drive things with |

That lets you test filters (Lag, Filter, your OneEuro) on each series inside TD.

