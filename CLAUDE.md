# CLAUDE.md: working notes for this repo

Handoff notes for anyone (human or AI) continuing development. The README is for users.

## What this is

A general "camera → ONNX models → TouchDesigner" bridge, the sibling of
`touchdesigner-rvm-bridge` (RVM matting → Spout). So far it contains only the
**head distance test** (`onnx_bridge/headtest`), which compares models for
estimating head Z from one webcam.

The test was built for a mirror installation: the camera sits in a wall behind
a peephole about 7 ft up, tilted down about 15°. Viewers stand 30"–9 ft away,
and projected doors open when someone is in range, and the 3D background uses
a head-coupled (dynamic frustum) camera. The earlier version used MediaPipe's
face box for Z. It worked, but the Z jitter (with occasional high-amplitude
jumps) survived a confidence-weighted average plus a OneEuro filter.

Working hypotheses being tested:
- The face detector runs on a tiny input (MediaPipe's is 192 px), so the head
  covers few model pixels at a distance → the `_crop` series.
- Looking down at close range shortens faces vertically, so horizontal
  metrics (`w`, `iod`) should beat `h`.
- OneEuro passes spikes because it reads a jump as fast motion → `spk` column.

## Layout

| Path | Role |
|---|---|
| `onnx_bridge/cameras.py`, `capture.py` | Copied unchanged from the RVM bridge (stable camera IDs, capture thread) |
| `onnx_bridge/config.py` | Trimmed: `CameraRef`, `CameraConfig`, model dir (`%LOCALAPPDATA%\onnx_bridge\models`) |
| `onnx_bridge/runtime.py` | `make_session` (CUDA → CPU, `preload_dlls`) |
| `onnx_bridge/models.py` | SCRFD download from InsightFace release zips; exported-model lookup |
| `headtest/detectors.py` | `YoloHead`, `Scrfd`, `Tddfa` (+ letterbox, NMS, 3DDFA crop/pose maths). All take an optional ROI |
| `headtest/series.py` | Series = model + full/crop + size metrics; target picking; 3DDFA self-tracking crop |
| `headtest/stats.py` | Calibration (Z = K / size), robust frame-to-frame noise, spikes |
| `headtest/app.py` | Loop (file: every frame; camera: newest frame), preview, OSC, CSV |
| `tools/export_models.py` | One-time PyTorch → ONNX (YOLO via ultralytics, 3DDFA via a vendored MobileNet-V1) |
| `tools/analyze_headtest.py` | Still-segment stats for every metric in a CSV + plot |

## Details worth knowing

- **YOLO export:** ultralytics, opset 17, static 640, output `[1, 5, 8400]`
  (cx, cy, w, h, score), single class "head". `ULTRALYTICS_SAFE_LOAD=1` makes
  ultralytics load the `.pt` with `weights_only=True` and an allow-list. The
  checkpoint pickles were scanned with `pickletools` before conversion and
  reference only torch/ultralytics classes.
- **SCRFD:** `det_500m` / `det_10g` have dynamic input, 9 outputs (score, bbox,
  kps × strides 8/16/32, 2 anchors), and are fed padded top-left with
  (x − 127.5)/128 RGB, matching InsightFace.
- **3DDFA_V2:** input is a BGR 120×120 crop, (x − 127.5)/128. The output is
  62 params × std + mean. The first 12 form a 3×4 affine camera matrix, and the
  scale is the mean norm of its first two rows. The BFM mesh is in µm, so
  `scale_px × 150000` is "pixel width of 15 cm of face". BFM bases (landmarks)
  aren't used, to avoid shipping the BFM-derived file.
- **Crop mode:** a square of side max(3 × box, 320 px), letterboxed to the model
  input. It is *held still* (`_stable_roi`) until the box nears its edge (15%
  margin) or the wanted size changes by more than about 33%. Re-centring every
  frame closed a feedback loop (box → crop → box), and YOLO flipped ±7% on
  alternate frames. Every 15 frames a full-frame pass looks for a bigger head,
  but only to re-target; the measurement still comes from the crop, because
  mixing input scales made a step every 15 frames. An area jump of more than
  1.8× in a frame, or no detection, falls back to full frame for that frame.
- **Target:** YOLO series are anchored to a face series (`--yolo-anchor auto`,
  meaning the first SCRFD series). With a face this frame, `pick_target`
  returns the tightest head box containing the face's centre, or nothing; if
  the tracked box doesn't contain the face, it re-searches the full frame.
  Without a face, it keeps the IoU-matched box and never switches on size.
  History: plain IoU tracking locked onto shelf clutter after a one-frame miss.
  The next fix (switch to any box ≥1.5× bigger) then picked a chair back,
  which was bigger than the head. Unanchored series (SCRFD, or YOLO with
  `--yolo-anchor none`) still use the 1.5× switch. `HeadTest.order` runs
  series after the ones they depend on (anchor, 3DDFA source, fused sources);
  the display order stays as given.
- **Calibration (`stats.Calibration`):** per series, size = K/z + b, fitted by
  least squares in (1/z, size) from labelled points (`near`/`mid`/`far`, keys
  N/C/F). One point gives b = 0. The sanity check (K > 0, |b| < 40% of the
  smallest size, size ratio ≥ 1.2) falls back to one point and warns. The JSON
  stores the raw points, and the fit is redone on load; old `{"k": …}` files
  still load. z is depth along the optical axis (= horizontal distance when
  the camera is level), the reason being that the user calibrates level and
  then mounts tilted.
- **Wall coordinates (`stats.wall_coords`):** pinhole (principal point =
  image centre, f from `--hfov`) → camera xyz → rotate by `--tilt` (down) →
  `(wall_x, wall_height = cam_height + up, wall_out)`. Computed for every
  series, sent over OSC and logged to the CSV. Tilt can be changed live with
  `[`/`]`. Not done yet: lens distortion, and a measured focal length.
- **`fused_med` (`MedianSeries`):** running median of `fused` z (and x/y) over
  `--median` frames (default 5). A gap empties the window. The user wants no
  heavier filtering here; they filter in TouchDesigner. `_derived()` covers
  fused + median for calibration, alignment and status.
- **Fused:** geometric mean of the sources' calibrated z (`FusedSeries`). Its
  size is 1/z, so K stays 1, and it's skipped by calibration and alignment. It
  reports invalid until the sources share a scale (`HeadTest._fusable`). The
  CSV starts with `# fused = average of a,b` so the analyzer knows which series
  share noise with it.
- **Analyzer "own" noise:** three-cornered hat on frame-to-frame log-distance
  changes, solved by least squares over pairs of each series' primary metric.
  Other metrics are estimated against unrelated primaries. Frames where a track
  is >15% off the consensus are left out (they count as spikes).
- **Uncalibrated alignment:** after ~20 valid samples per series, uncalibrated
  K values are scaled so the series' medians agree (`HeadTest._align`). The CSV
  `z` before that moment uses the guessed K. The analyzer re-derives distance
  from the raw sizes anyway.
- Everything runs on the main thread in sequence. That's fine for a test. A real
  bridge would want a model thread like the RVM bridge's (see its CLAUDE.md
  "Second AI model").

## First live results (user's room, ~0.6–3 m, YoloCam S3 at 1080p30)

Before the target fix, YOLO kept locking onto clutter. From the cleanest run:
- Jitter is about 0.7–0.9%/frame for every model, and nearly all of it is
  each model's own noise; real head motion is a small part. So averaging
  helps: averages of 2–3 series measured about 0.45–0.5% own noise, against
  0.65–0.9% for single models.
- Slow drift (pose, cap, hair) is larger than the jitter: SCRFD box width is
  about 1.3%, 3DDFA 2%, YOLO head box 3.6–4.7%. SCRFD box width is the best
  single metric, and eye distance / keypoints did *not* beat it.
- YOLO head is best kept for presence and the turned-away case, not as the
  Z source.
- The user runs the camera at 30 fps on purpose (wider FOV).

## Second live run (1.4–3.1 m, after the face anchor)

Full-frame SCRFD was the best single model: 0.40% own noise, 0.9% drift.
The SCRFD crop didn't beat it (640 px input is already enough out to 3 m),
but averaging SCRFD + SCRFD crop + 3DDFA reached 0.26% own noise.
`yolo_n_crop` was worse than `yolo_n` (0.81% vs 0.64%), so it was dropped from
the defaults. The models disagreed by a few % depending on distance (YOLO
reads 5–10% close at 2–3 m), which is what two-point calibration addresses.

## Verified so far (Linux, CPU only)

Exports, all decoders (checked visually on 3DDFA_V2's `emma.jpg`), CSV and
analyzer (on 3DDFA_V2's `214.avi`), preview rendering, and 28 pytest tests.
The first version also ran on the user's Windows/CUDA machine with a live
camera, and so did the fused series, stable crop and 1.5× switch (which is
how the chair problem showed up). The face anchor has only been tested here,
on `214.avi`.

## Next ideas (from the design discussion)

- Optical-flow (KLT) scale on the head crop, combined with the detector scale
  through a complementary filter (flow for fast changes, detector for absolute).
- Fallback Z from YOLO's head width while the face is lost, scaled by a
  ratio learned while both were visible.
- Filtering beyond the 5-frame median stays in TouchDesigner (user's choice).
- Feed RVM's matte in (head width from the matte, or masking the input).
