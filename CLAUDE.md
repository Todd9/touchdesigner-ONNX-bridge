# CLAUDE.md: working notes for this repo

Handoff notes for anyone (human or AI) continuing development. The README is
for users. This file covers how the code fits together, why it's built that
way, and what has been learned on real hardware.

## What this is

A Python app that captures a webcam and runs ONNX models on it for
TouchDesigner, on Windows + NVIDIA (v1), GPL-3.0:

- **RVM matting** → RGBA over Spout (plus an optional virtual webcam). This
  part was moved unchanged from `touchdesigner-rvm-bridge` (Dec 2026), which
  stays published as a matting-only app; don't add features there.
- **Head tracking** → head position in metres over OSC on its own port, for
  the user's mirror installation (below).
- **Head distance test** (`onnx_bridge/headtest`, docs/headtest.md): the bench
  the head tracker was chosen with. It opens the camera itself, so it runs
  instead of the bridge.

A TouchDesigner component (`td/`) starts and controls the bridge over OSC.

Maintainer setup: Windows, RTX 3090 Ti, YoloCam S3 (Elgato Facecam also
available), TouchDesigner 2025, repo at
`R:\Projects\TouchDesigner Toys\touchdesigner-ONNX-bridge`. Python is launched
as `py` (plain `python` hits the Microsoft Store shortcut). The user runs the
camera at 1080p30 on purpose (wider FOV on the YoloCam).

**The installation:** a "mirror" wall. The camera sits behind a peephole about
7 ft up, tilted down about 15° (not measured yet). Viewers stand 30"–9 ft
away. Projected doors open when someone is in range, and the 3D background
uses a head-coupled (dynamic frustum) camera driven by head position. The
earlier version used MediaPipe's face box for Z: it worked, but the jitter
(with occasional big jumps) survived a confidence-weighted average plus a
OneEuro filter. The user filters in TouchDesigner and wants **no heavy
filtering in the bridge** (only the 5-frame median).

## Layout

| Path | Role |
|---|---|
| `onnx_bridge/__main__.py` | Bridge CLI (`python -m onnx_bridge`), merges flags into the config |
| `onnx_bridge/config.py` | Dataclass config incl. `HeadConfig`, JSON load/save (unknown keys ignored) |
| `onnx_bridge/cameras.py` | Camera enumeration, stable IDs, `match_device`, property names |
| `onnx_bridge/capture.py` | `CaptureThread`: owns the camera, reconnects, newest-frame slot |
| `onnx_bridge/matting.py` | ONNX graph wrapping + `RVMEngine` (IO binding, recurrent state) |
| `onnx_bridge/models.py` | RVM + SCRFD downloads to `%LOCALAPPDATA%\onnx_bridge\models`; exported-model lookup |
| `onnx_bridge/runtime.py` | `make_session` for the head models (CUDA → CPU, `preload_dlls`) |
| `onnx_bridge/outputs.py` | `SpoutOutput`, `VirtualCamOutput`, `make_rgba` CPU fallback |
| `onnx_bridge/bridge.py` | `Bridge` (OSC, RVM loop, stats), `OutputWorker`, `HeadWorker` threads |
| `onnx_bridge/head/detectors.py` | `YoloHead`, `Scrfd`, `Tddfa` (+ letterbox, NMS, 3DDFA crop/pose maths). All take an optional ROI |
| `onnx_bridge/head/series.py` | Series = model + full/crop + size metrics; target picking; fused/median; `dependency_order` |
| `onnx_bridge/head/stats.py` | Calibration (size = K/z + b, plus the `geometry` record), bench wall coordinates, noise statistics |
| `onnx_bridge/head/geometry.py` | Mounting rotation (tilt/yaw/roll), `to_wall`, `solve_mounting` (camera angles from the calibration marks) |
| `onnx_bridge/head/tracker.py` | `HeadTracker` (production pipeline) + `HeadOutput` (fallback, matte check, median, geometry) |
| `onnx_bridge/headtest/` | The bench: `app.py` (loop, preview, CSV, OSC), `__main__.py` (CLI, series specs) |
| `td/src/*.py` | TouchDesigner component source (`bridge_logic` + callback DATs + builder) |
| `td/create_onnx_bridge_comp.py` | **Generated** single-file builder (paste into a Text DAT) |
| `tools/build_td_setup.py` | Regenerates the file above from `td/src/` |
| `tools/export_models.py` | One-time PyTorch → ONNX (YOLO via ultralytics, 3DDFA via a vendored MobileNet-V1) |
| `tools/analyze_headtest.py` | Head test CSV analysis: own noise, drift, what-if averages, still segments |
| `tests/` | pytest; the matting tests download the small MobileNetV3 fp32 model once |

## Architecture

```
camera -> [capture thread] -> latest-frame slot -+-> [main thread: RVM] -> one-slot job -> [output thread] -> Spout / vcam / preview
                                                 |          | last_alpha
                                                 +-> [head thread: HeadTracker] --OSC data--> TD :7402
                          OSC thread queues commands to the owning thread (_on_main / _on_output / _on_head)
```

- **Four pipeline threads, each owning its resources.** Capture owns the
  `cv2.VideoCapture` (not thread-safe). Main owns the RVM ONNX session. The output
  thread owns Spout (its OpenGL context is thread-bound), the virtual webcam
  and the preview window. The head thread owns the head models, tracker state
  and calibration. Other threads never touch these directly: they post
  closures (`CaptureThread._post`, `Bridge._on_main`, `Bridge._on_output`).
- **Newest frame wins.** Both hand-offs hold a single slot, and a newer frame
  overwrites an unconsumed one (`OutputWorker.dropped` counts these; it shows
  as "output busy, skipped N" in the log). Latency can't build up.
- **Throughput is max(stage), not sum(stage),** because inference and output
  overlap. The head thread is a second reader of the capture slot
  (`wait_frame` doesn't consume), so it runs at its own rate and never delays
  the matte. Both share the GPU, so watch the matting ms with head on vs off.

### Matting (`matting.py`)

- `wrap_model()` edits the official RVM ONNX graph (opset 12) once and caches
  it next to the model as `*_bridge_vN.onnx`. Added:
  - Input `src_bgr_u8` [1,H,W,3] uint8: the OpenCV frame as-is. Cast, scale,
    BGR to RGB and NHWC to NCHW all happen in-graph.
  - Input `bg_rgb` [3] float (0..1): background colour for the matted image.
  - Outputs (`IMAGE_OUTPUTS`): `pha_u8`, `fgr_bgr_u8`, `rgba_cam_u8`,
    `rgba_fgr_u8`, `rgba_cam_pm_u8`, `rgba_fgr_pm_u8` (premultiplied),
    `rgba_raw_u8` (opaque camera), `rgba_matted_u8` (person over `bg_rgb`).
- `RVMEngine.process(frame, outputs=..., bg_rgb=...)` binds only the requested
  outputs to CPU. Everything else, plus the recurrent state `r1..r4`, stays on
  the GPU (OrtValues fed back each frame).
- Recurrent state resets on resolution change, `downsample_ratio` change, or
  `/bridge/matting/reset`.
- **When you change the wrapped graph, bump `WRAP_SUFFIX`** (currently
  `_bridge_v5.onnx`), or users keep the stale cached graph. The test
  `test_wrapped_model_matches_original` checks it against the raw model.
- `ort.preload_dlls()` loads CUDA/cuDNN from the `onnxruntime-gpu[cuda,cudnn]`
  pip extras. ORT log severity is 3 (errors only) unless `--log-level DEBUG`.

### Per-frame routing (`Bridge._process` / `_output`)

- Spout's key is `rgba_{cam|fgr}[_pm]_u8`, from the Spout RGB and Premultiply settings.
- The virtual webcam's key comes from `VirtualCamOutput.gpu_key()` per mode. The key
  travels with the job, and `send()` ignores an image built for a different mode
  (the mode can change between inference and output).
- **Matting off (alpha is None):** the output thread does one
  `cv2.cvtColor(BGR2RGBA)` and every output shares it (key `OPAQUE`). At full
  opacity, premultiply, matted and alpha all equal the camera image.

### Camera identity (`cameras.py`)

Never store OpenCV indices (Windows reorders them). The `CameraRef` holds the
device path, VID/PID and name. `match_device` tries, in order: exact path
(case-insensitive) → VID/PID (prefer same name) → name. An empty ref means the first
camera. Uses `cv2_enumerate_cameras`. DirectShow is the default backend
(property control and the settings dialog only work there).
`OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` is set before importing cv2.

### OSC and the TouchDesigner component

- The bridge listens on 7400 and sends to 7401. The full protocol table is in the README.
- **TD's parameters are the source of truth while connected.** On every
  `/bridge/hello`, TD re-sends all settings (`bridge_logic.push_all`). The bridge
  ignores settings it already has (same camera, mode, model, backend), so
  reconnects never interrupt the feed. Keep new handlers idempotent the same way.
- Incoming messages only update read-only status params and menus, which
  avoids parameter feedback loops.
- Watchdog: if no heartbeat arrives for 2 s, Alive goes off, and TD pings every 2 s.
- **After editing `td/src/`, run `python tools/build_td_setup.py`.** CI fails if
  the generated file is stale. Users must re-run the builder in TD (it replaces
  the component, so Python Exe and Working Dir have to be set again).
- Component defaults (user's request): Python Exe `../.venv/Scripts/python.exe`,
  Working Dir `../`, resolved against `project.folder` by
  `bridge_logic._resolve` (Windows resolves a relative exe against TD's own
  cwd otherwise); a bare command like `py` is left alone. **About** page:
  Open GitHub Page (`ui.viewFile(url)`). Matte Check is labelled "(uses previous
  frame)": it checks against last frame's matte and doesn't delay the output.
- The TD code was written without TD available. The parameter-name guesses are
  wrapped in `setp()`. It has been confirmed working in TD 2025.32460.


### Head tracking (`head/tracker.py`, `HeadWorker`)

- Series run in `dependency_order`: `scrfd`, `scrfd_crop` (also seeds 3DDFA
  and anchors YOLO), `tddfa` (tracking its own crop), `yolo_n` (anchored),
  then `fused` = geometric mean of the calibrated z of `cfg.head.fuse`.
- `HeadOutput.step`: matte check (optional) → choose the face result, else the
  YOLO fallback (z × median of fused/YOLO ratio, centre + median offset, both
  learned over the last 90 frames where both were valid, ≥10 needed) → running
  median of (z, x, y) over `median` frames → wall coordinates. **After a gap,
  nothing is output until the window is half full** (a lone false detection
  never gets out; costs 2 frames at median 5). Any gap clears the window.
- 3DDFA has no "no face" signal and fits anything, so `TddfaSeries` stops
  after 2 frames without a face from its source (found when a test covered the
  face and 3DDFA kept reporting distances from a blank patch).
- YOLO runs every `YOLO_EVERY` (3) frames while SCRFD sees a face (it only
  needs to keep learning the ratio), every frame once the face is lost, and
  not at all with the fallback off. It's always loaded if the export exists,
  so the fallback can be switched on live. First Windows run (head only,
  matting off): scrfd 12.5, scrfd_crop 13.9, tddfa 2.6, yolo_n 13.0 ms →
  ~42 ms, slower per model than in the bench (~8 ms); not yet explained.
  With matting on: matting ~20 ms (vs ~10 in the RVM bridge, GPU sharing),
  head ~38 ms. **SCRFD batching:** the model's batch is fixed at 1 but its
  height is free, so `Scrfd.prefetch` stacks the full-frame tile and the crop
  tile (640×1280) into one call; `DetectorSeries.planned_roi` tells the
  tracker which regions to prefetch, and `detect` returns cached results for
  the same frame (`is` identity) and region. Checked on 214.avi: full-frame
  boxes identical, crop boxes median 0.12 px different, same jitter, half the
  SCRFD calls. Logged as `scrfd_batch`; the per-series SCRFD ms are then cache
  lookups. **Measured on the 3090 Ti (matting off): scrfd_batch ~13.6 ms
  (was ~28 for two calls), tddfa 2.0, yolo_n 2.8 → head ~18.7 ms, 31–33 fps.
  With matting on (MobileNetV3 fp16, 1080p30): matting 10.7 ms (back to the
  RVM bridge's figure; it was ~20 before batching), Spout 1.3, latency
  ~11.5 ms, head ~18 ms at 31–33 fps. Both fit the 33 ms frame.**
  Per-call overhead dominates these small models, so batching is the lever.
  Next options if needed: drop `scrfd` from `fuse`, or threads.
- Before calibration the models' K values are scaled to agree (`_align`); the
  fused output waits for that (~20 frames). Calibrating resets the learned
  YOLO ratio (it was in the old scale).
- Calibration JSON defaults to `head_calibration.json` next to the config
  file; the bench's is next to the model folder (separate on purpose).
- Missing exported models (YOLO, 3DDFA) don't stop the bridge: they become
  notes, sent as `/bridge/error`, and the tracker runs without them.
- OSC data (`HeadWorker._send_data`, names from `DATA_FIELDS`): `/head/x`,
  `/head/y`, `/head/z` are **wall coordinates** (x along the wall, y height above
  the floor, z out from the wall; renamed Dec 28 from wall_x / wall_height /
  wall_out at the user's request), `/head/z_camera_axis[_raw]` is depth along
  the tilted camera axis (was `/head/z`). The bench uses the same names under
  `/headtest/<series>/`; its CSV columns keep the old names so the analyzer
  and old runs still match. `/head/valid` and `/head/source` every
  frame; the values only while valid (NaN pose during the fallback is
  skipped). Separate UDP client on `head.data_port` so it can't clog control.
- TD: the component's `headin` OSC In CHOP listens on `Headport` and feeds
  the `head_out` Out CHOP. Head params live on the **Head** page and are
  pushed with everything else on `/bridge/hello`; handlers are idempotent.

### Head model details (shared with the bench)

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
  still load. z is depth along the optical axis. The bench (and the bridge
  with eye height 0) assumes the camera level while calibrating, so depth =
  floor distance; the bridge's mounted calibration replaces the depths (below).
- **Mounted-camera calibration (bridge only, Dec 28; `geometry.py`,
  `HeadTracker.calibrate/_solve_mounting/verify`):** with `head.eye_height`
  set, near/far also record the median SCRFD eye midpoint (kps 0,1; crop
  series first). Each mark gives a ray (camera frame) and a wall direction
  `(0, eye_h − cam_h, d)`; with the two rays' cross product added, Kabsch
  gives the rotation. Wall frame has the opposite handedness to OpenCV's
  (`M0 = diag(1,−1,1)`, det −1) and Kabsch only returns proper rotations, so
  it solves with M0-flipped rays and then `R = A·M0`. Convention:
  `R = Ry(yaw)·Rx(tilt)·Rz(roll)·M0`. The marks' true depths (`R.T @ wall`)
  replace the floor distances in every series' points (`set_distances`) and
  the fit is redone. Two rays give 4 constraints for 3 angles; the leftover
  angle mismatch is the "misfit" (warn > 1°). It mainly catches a wrong eye
  height (5 cm ≈ 1.8° tilt, ~0.65° misfit). The measured angles are only
  *reported* (`/bridge/head/angles`); TD's Use Measured Angles copies them
  into its params, which stay the source of truth. Re-solves on a change of
  eye height, camera height or FOV, and once at startup. **mid is a verify
  step, not a fit point** (user's decision): placement error dominates
  near the wall (3 cm = 3.3% at 0.9 m), so a third fit point mostly adds
  noise. Verify reports the wall distance and eye height read at the mark.
  Eyes are used only here; the output stays at the face/head centre (eye
  midpoint was 15% of face width above the box centre, spread 1.6%, jitter
  similar; tested on 214.avi).
- **Wall coordinates (`stats.wall_coords` in the bench; `geometry.to_wall`
  with yaw/roll too in the bridge):** pinhole (principal point =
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


## Lessons from real hardware

- **Output failures must not change saved settings.** The RVM bridge set
  `spout.enabled = False` when creating the sender failed; on the first ONNX
  bridge run SpoutGL wasn't installed yet, Save Bridge Config persisted the
  `false`, and TD had no Spout toggle, so Spout stayed silently off. Now a
  failure only logs/reports and is retried on the next sync; the component
  has a **Spout Output** toggle (pushed on hello); startup warns when Spout is
  off in the config. (Not back-ported to the RVM bridge, by the user's choice.)
- **Spout: send `GL_RGBA`.** Sending BGRA with `GL_BGRA_EXT` arrived in TD with
  R and B swapped. The GPU graph builds RGBA directly.
- **Premultiply bug (fixed):** never let one output reuse another output's RGBA
  unless both want the same variant. Spout and the vcam have separate keys.
- **ONNX Runtime "1 Memcpy nodes are added" warning:** it copies the
  4-byte `downsample_ratio` to the GPU. Harmless, and now hidden.
- **Facecam negotiates UYVY** when YUY2 is requested. Both are uncompressed 4:2:2, so this is fine.
- **Unity Capture driver:** lists all 22 modes as 24-bit RGB first, then the same modes as 32-bit
  ARGB, all at 30 Hz. TD's Video Device In shows each resolution once and
  picks the 24-bit one, so **alpha over the virtual webcam doesn't reach TD**,
  and TD receives 30 fps. pyvirtualcam's OBS backend accepts only 3-channel
  input (no RGBA). These limitations are documented in the README, and the fork
  is listed on the roadmap.

## Measured performance, matting (3090 Ti, 1080p60, Facecam; from the RVM bridge)

| Config | Matting ms | Spout ms | Notes |
|---|---|---|---|
| ResNet50 fp16, downsample 0.25 | 7.5–11 | | Before parallel outputs: Spout 5.1 ms (CPU merge) |
| ResNet50 fp16, downsample 0.4, parallel outputs, GPU RGBA | ~10.7 | 0.9 | Output steady at 60, latency ~15 ms (preview on, ~3.7 ms) |
| MobileNetV3 fp16 + vcam alpha (Unity Capture) | 9.5–10.5 | 1.0 | vcam alpha ~1.3 ms. Raw/matted also ~1.3 ms after the GPU-built change |

The matting time includes the frame upload and the requested downloads. Larger
`downsample_ratio` values cost roughly in proportion to the pixels in the coarse pass.


## Head tracking: results so far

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
Second live run (1.4–3.1 m, after the face anchor): full-frame SCRFD was the
best single model (0.40% own noise, 0.9% drift). The SCRFD crop didn't beat
it (its 640 px input is already enough out to 3 m), but averaging SCRFD +
SCRFD crop + 3DDFA reached 0.26% own noise. `yolo_n_crop` was worse than
`yolo_n` and was dropped. Single-point calibration left distance-dependent
disagreement (YOLO 5–10% close at 2–3 m), hence the two-point fit; after it
the models agreed within ±5% (rest is pose, e.g. looking down at a keyboard).

The user also compared RVM with the NVIDIA Background TOP side by side: RVM
wasn't perfect but did much better. Feeding the *matted* image to the head
models was considered and rejected: box width is the distance signal, and
the matte's least certain region (hair, ears) is exactly at the face edge;
the matte is used as an optional yes/no check instead.

## Open threads / next ideas

- Bridge + head thread + TD Head page/CHOP confirmed working on Windows
  (Dec 15). Still to test: mounted calibration through the component
  (only smoke-tested on a still clip), YOLO fallback on a real turn-away,
  matte check.
- Real installation test: tilt/height/FOV values, stand on uncalibrated tape
  marks (30", 4, 6, 9 ft) to check accuracy, turn-away fallback.
- Measured focal length (checkerboard) and lens distortion for wall coords.
- Optical-flow (KLT) scale on the head crop, combined with detector scale in
  a complementary filter.
- Roadmap (README): forked Unity Capture driver, NDI output, macOS.

## Testing

- `pytest` (54 tests): camera matching, RVM graph-wrap equivalence vs the raw
  model, premultiplied/raw/matted outputs, the virtual webcam via a fake
  pyvirtualcam, config round-trips; head geometry, decoding, crops, target
  picking, calibration, wall coordinates, the mounting solve (synthetic
  angles, wrong eye height), mounted calibration + verify, statistics, and `HeadOutput`
  (fallback, median, matte check) without models.
- The Windows parts (Spout, DirectShow, real drivers) can only be tested on
  the maintainer's machine. For simulations, inject a fake `SpoutGL` (and
  `OpenGL.GL`) via `sys.modules` and run `Bridge` with `cfg.source_file`
  pointing to a looping video (`--source`), CPU providers for both
  `cfg.model` and `cfg.head`, and OSC listeners on 7401/7402. That's how the
  head thread was smoke-tested (Linux, CPU, 3DDFA_V2's `214.avi`).
- The log line every 5 s gives camera/output fps, latency, average ms per
  stage, and head fps/ms.
