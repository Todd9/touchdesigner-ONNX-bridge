# TouchDesigner ONNX Bridge

A Python app that runs ONNX models on your webcam feed and sends the results
to TouchDesigner. It currently runs two models side by side:

- **Background removal** with [Robust Video Matting (RVM)](https://github.com/PeterL1n/RobustVideoMatting).
  The camera image and RVM's soft alpha matte arrive over **Spout** as one RGBA
  image, always as a matched pair.
- **Head tracking:** where the viewer's head is, in metres, every frame over
  **OSC**. It's built for head-coupled perspective (a dynamic frustum) and
  presence triggers. It averages three face models and falls back to a head
  detector when the face turns away.

A TouchDesigner component starts the bridge, controls it over OSC, and gives
you the image (TOP) and the head data (CHOP).

```
 webcam ──► onnx_bridge (Python) ──Spout RGBA──────► TouchDesigner (Spout In TOP)
              │   │  ▲
              │   │  └──── OSC control ◄──── onnx_bridge COMP parameters
              │   └──OSC head data (port 7402)──► OSC In CHOP (head/x, head/y, head/z, …)
              └──► optional virtual webcam (raw or matted) ──► MediaPipe, OBS, Zoom…
```

The matting part started as
[touchdesigner-rvm-bridge](https://github.com/Todd9/touchdesigner-rvm-bridge),
which stays available as a matting-only app.

> **Status: v0.2.** The matting pipeline is the tested RVM bridge (Windows,
> RTX 3090 Ti, 1080p60). The head tracker's models and settings come from
> live tests with the [head distance test](docs/headtest.md). Head tracking
> running *inside* the bridge is new and not yet tested on Windows. Please
> report what you find.

## Requirements

- Windows 10/11 and an NVIDIA RTX GPU with a current driver
- Python 3.10–3.13. This is a separate install from TouchDesigner's built-in Python.
- TouchDesigner 2023 or newer
- Optional, for the virtual webcam output: the
  [Unity Capture](https://github.com/schellingb/UnityCapture) driver (needed for
  alpha), or [OBS Studio](https://obsproject.com) (provides "OBS Virtual Camera")

## Install

Make sure Python 3.12 is installed on your system. If you have Python, but a different version, run:
```bat
py install 3.12
```
Then:
```bat
git clone https://github.com/Todd9/touchdesigner-ONNX-bridge.git
cd touchdesigner-ONNX-bridge
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`onnxruntime-gpu[cuda,cudnn]` installs the CUDA and cuDNN libraries through
pip, so you don't need a separate CUDA Toolkit install. On first run, the RVM
weights (15–100 MB) and the SCRFD face detector are downloaded to
`%LOCALAPPDATA%\onnx_bridge\models`.

**One-time model export (head tracking).** The YOLO head detector and
3DDFA_V2 only exist as PyTorch weights, so convert them once. Use a separate
venv so PyTorch doesn't end up next to `onnxruntime-gpu`:

```bat
py -3.12 -m venv .venv-export
.venv-export\Scripts\pip install ultralytics
.venv-export\Scripts\python tools\export_models.py
```

This shallow-clones the two source repos with git, converts them, and writes
the `.onnx` files to the same model folder. PyTorch weight files can run code
when loaded, so the script only loads them in PyTorch's restricted
`weights_only` mode, against a list of known model classes. Without this step
the bridge still runs, averaging SCRFD only and with no fallback for a
turned-away face; it tells you so in the log and in TouchDesigner.

## Try it without TouchDesigner

```bat
python -m onnx_bridge --list-cameras
python -m onnx_bridge --camera "YoloCam S3" --mode 1920x1080@30 --preview
```

`--preview` opens a window showing camera | alpha | composite, with the
tracked head marked on the camera view. Press `q` to quit. If the log says
`... on cpu`, the GPU isn't being used (see Troubleshooting). The log line
every 5 s shows matting and head-tracking times.

## TouchDesigner setup

1. Create a **Text DAT**, paste in the contents of
   [`td/create_onnx_bridge_comp.py`](td/create_onnx_bridge_comp.py), then
   right-click it and choose **Run Script**. This builds an `onnx_bridge` component next to it.
2. On the component's **Bridge** page, check **Python Exe** and **Working Dir**.
   Relative paths are resolved from the folder your `.toe` is saved in. The
   defaults, `../.venv/Scripts/python.exe` and `../`, fit a project saved one
   folder inside the repo (e.g. `touchdesigner-ONNX-bridge\td\my_project.toe`)
   with the venv from *Install*. Otherwise give full paths, e.g.
   `C:\path\to\touchdesigner-ONNX-bridge\.venv\Scripts\python.exe` and
   `C:\path\to\touchdesigner-ONNX-bridge`. `py` also works if you installed
   the requirements into your normal Python (plain `python` often points at
   the Microsoft Store shortcut and fails). Then press **Start Bridge** (or
   turn on **Start With Project**).
3. Choose your camera under **Camera › Device**.
4. The component has two outputs: `out1` (TOP) is the RGBA image, and
   `head_out` (CHOP) has the head channels (see [Head tracking](#head-tracking)).
5. Right-click the component and choose **Save Component .tox** to reuse it.

You can also run the bridge yourself from a terminal. The component finds it
through OSC whether or not it launched it.

### Parameters

| Page | Parameter | What it does |
|---|---|---|
| Bridge | Python Exe | Python that runs the bridge. Default `../.venv/Scripts/python.exe`; relative paths are resolved from the `.toe` file's folder, and a bare command like `py` is used as is |
| Bridge | Working Dir | Folder the bridge runs in (the repo). Default `../`, also relative to the `.toe` |
| Bridge | Extra Args | Extra command-line flags passed to the bridge |
| Bridge | Bridge OSC Port | Port the bridge listens on (default 7400) |
| Bridge | TD OSC Port | Port the component listens on (default 7401) |
| Bridge | Start With Project | Start the bridge when the project opens |
| Bridge | Show Console | Run the bridge in a visible console window (useful for the log) |
| Bridge | Start Bridge / Stop Bridge | Launch or quit the bridge process |
| Bridge | Ping | Checks for a running bridge (it answers with hello, and the component re-sends all settings) |
| Bridge | Save Bridge Config | Writes the bridge's current settings to its config file, for running it without TouchDesigner |
| Bridge | Status / Message | Connection and camera state, and the last message or error (read-only) |
| Bridge | Bridge Version / Active Camera / Model | What's running (read-only) |
| Bridge | Alive | Turns off if heartbeats stop for 2 s (read-only) |
| Bridge | Camera FPS / Output FPS / Inference ms / Latency ms | Live performance numbers for matting (read-only) |
| Camera | Backend | DirectShow (default, best for camera controls) or Media Foundation |
| Camera | Device | Camera menu. Stores a stable ID, not an index (see below) |
| Camera | Refresh Devices | Re-lists the cameras |
| Camera | Mode (WxH@FPS) | e.g. `1920x1080@60` |
| Camera | Pixel Format | YUY2 / NV12 (uncompressed, cleanest edges) or MJPG |
| Camera | Reopen Camera | Closes and reopens the camera |
| Camera | Driver Settings Dialog | Opens the camera driver's own settings window (DirectShow only) |
| Camera | Property / Property Value / Set Property | UVC controls (exposure, gain, focus, white balance…). Values depend on the driver |
| Matting | Enable Matting | On/off. Off sends the plain camera image (opaque) |
| Matting | Model | MobileNetV3 (fast) or ResNet50 (better edges) |
| Matting | Precision | FP16 (recommended) or FP32 |
| Matting | Downsample Ratio | See *Tuning* (default 0.25) |
| Matting | Reset Temporal State | Clears RVM's memory of previous frames if it gets stuck on something wrong |
| Outputs | Spout Output | Spout on/off |
| Outputs | Spout Sender | Sender name (default `ONNX_Bridge`) |
| Outputs | Flip Spout Vertically | Flips the Spout image |
| Outputs | Spout RGB | Camera image, or RVM's predicted foreground (removes background colour spill on edges) |
| Outputs | Premultiply Alpha | Send premultiplied RGBA |
| Outputs | Virtual Webcam | Optional webcam output on/off |
| Outputs | Virtual Webcam Image | Raw camera, person over a colour, or person with alpha (Unity Capture; see limitations) |
| Outputs | Virtual Webcam Colour | Background colour for "Person Over Colour" (default green) |
| Head | Head Tracking | On/off |
| Head | Head Data Port | Where the head data is sent (default 7402); the component's OSC In CHOP listens here |
| Head | Camera Tilt / Yaw / Roll | Camera mounting angles: degrees down, toward the camera's right, right side up (see *Calibration*) |
| Head | Camera Height | Lens height above the floor, metres |
| Head | Camera Horizontal FOV | Degrees; used for the wall coordinates and the calibration solve |
| Head | Median Frames | Running median that removes one-frame spikes (default 5, 2 frames of delay; 1 = off) |
| Head | YOLO Fallback | Keep tracking from the head box while the face is turned away |
| Head | Matte Check | Drop a detection if the matte says nobody is there. Uses the previous frame's matte (off by default) |
| Head | Calibration Eye Height | Your eye height while calibrating, metres. Lets the calibration measure the camera's angles; 0 = calibrate with the camera level |
| Head | Calibration Near / Verify Distance / Calibration Far | Tape-mark distances from the wall to your face, metres (defaults 0.9 / 1.5 / 2.4) |
| Head | Record Near Point / Record Far Point | Two-point calibration (see *Calibration*) |
| Head | Verify at Mid Point | Checks the calibration at the verify mark without changing it |
| Head | Measured Tilt / Yaw / Roll / Misfit | Angles found by the calibration (read-only; misfit −1 = not measured) |
| Head | Use Measured Angles | Copies the measured angles into Camera Tilt / Yaw / Roll |
| Head | Clear Calibration | Starts the calibration over |
| Head | Reset Head Tracking | Clears the tracking state (crops, median, learned fallback ratio); keeps the calibration |
| Head | Head Status / Calibration / Verify Result | Read-only state and calibration summary |
| Head | Head FPS / Head ms | Head tracking rate and time per frame (read-only) |
| About | Repository | This repository's URL |
| About | Open GitHub Page | Opens it in the browser |

## Head tracking

### How it works

```
SCRFD face box (full frame) ─┐
SCRFD face box (crop) ───────┼─► average of distances ─┐
3DDFA_V2 face scale ─────────┘                         ├─► 5-frame median ─► z + wall coordinates
YOLO head box (while no face is visible) ──────────────┘
```

- **Distance from apparent size.** Each model's face or head size in pixels
  becomes a distance through its own calibration. The three face models make
  mostly independent errors, so their average (geometric mean) is steadier
  than any of them. In tests it reached about 0.3% of distance per frame,
  roughly 8 mm at 3 m, before any filtering.
- **Turned away:** the YOLO head detector takes over. While a face is
  visible it only runs every third frame (to keep learning the face/head
  ratio); once the face is lost it runs every frame. Its distance is scaled by
  the face/head ratio learned while both were visible, so Z continues without
  a jump. It's anchored to the face while one is visible, so a chair back or
  poster can't take over. Pose (yaw/pitch/roll) isn't available in this mode.
- **Spikes:** a running median (default 5 frames, 2 frames of delay) removes
  one-frame jumps. After a gap, nothing is reported until the median has a
  majority, so a single false detection never gets out. **There is no other
  filtering:** smooth the channels in TouchDesigner (Lag, Filter, OneEuro), where
  it's easier to tune.
- **Own thread:** head tracking reads the newest camera frame by itself, so it
  never delays the matte. At 30 fps it has a 33 ms budget. The 5 s log line
  shows the average ms per model, so you can see where the time goes.

### Calibration

A face's size in the image depends on its **depth along the camera's axis**
(`z_camera_axis`), not on the distance from the wall. Calibrate with the camera
**mounted where it will stay**: the bridge measures its angles at the same time.

1. **Tape two marks on the floor** on the line straight out from the lens,
   at the **Calibration Near** and **Far** distances from the wall (defaults
   0.9 m and 2.4 m), and a third at the **Verify Distance** (1.5 m) between
   them. Measure to where your *face* will be, not your toes: 3 cm of error
   is 3% at 0.9 m.
2. Set **Calibration Eye Height** to the height of your eyes above the floor,
   standing (within 2 cm or so), plus **Camera Height** (lens above the floor)
   and **Horizontal FOV**.
3. Stand with your face over the near mark, looking at the camera, for a
   couple of seconds, then press **Record Near Point**. Do the same at the far
   mark with **Record Far Point**.
4. From where your eyes appeared in the image at the two marks, the bridge
   works out the camera's **tilt, yaw and roll** (shown as Measured …) and the
   true depth of each mark along the tilted axis. Each model then fits
   **size = K / z + b** to those depths. The `b` term covers box padding that
   doesn't scale with distance, so the models agree at every distance, not just
   at the marks. If the sizes don't fit (e.g. you didn't move), it warns and
   uses one point.
5. Press **Use Measured Angles** to copy them into Camera Tilt / Yaw / Roll
   (they stay yours to edit). **Measured Misfit** says how well the two marks
   agree on one camera orientation: above about 1° (it warns), check the eye
   height, camera height, FOV, and that both marks are on the line out from
   the lens.
6. **Verify:** stand at the verify mark and press **Verify at Mid Point**. Verify
   Result shows the distance from the wall the tracker reads, and your eye
   height, against the tape. This uses the Camera parameters as they are now,
   and changes nothing.

With **Eye Height 0** the camera is assumed level during calibration (the old
behaviour): calibrate with it level, then mount it and type the tilt in.
Changing Eye Height, Camera Height or FOV later re-solves from the recorded
marks; no need to stand there again. The eyes are only used for this solve. The
output stays at the face/head centre, which sits a nearly constant amount
(about 15% of the face width) below the eyes.

Until you calibrate, the models are scaled to agree with each other and
distances are rough guesses (Calibration shows "aligned, not calibrated").
The calibration is saved to `head_calibration.json` next to the config file.
**Clear Calibration** starts over.

### Head data (OSC In CHOP channels)

Sent to the Head Data Port (default 7402) every processed frame. TouchDesigner's
OSC In CHOP names each channel after its address (e.g. `head/z`).
Axes: x and y lie in the wall's plane, z is perpendicular to it.
`valid` and `source` arrive every frame. The other values arrive only while
`valid` is 1, so the channels hold their last value while nobody is there.

| Address | Value |
|---|---|
| `/head/valid` | 1 while a head is tracked |
| `/head/source` | 1 = face models, 2 = YOLO head fallback, 0 = none |
| `/head/x` | metres along the wall from the lens, positive to the camera's right (the viewer's left when facing the wall) |
| `/head/y` | head height above the floor, metres |
| `/head/z` | **horizontal distance out from the wall**, metres: drives the frustum and presence |
| `/head/z_camera_axis` | depth along the (tilted) camera axis, metres (after the median); equals `z` only with the camera level |
| `/head/z_camera_axis_raw` | same, before the median |
| `/head/u`, `/head/v` | head position in the image, 0–1 (v = 0 at the bottom) |
| `/head/yaw`, `/head/pitch`, `/head/roll` | degrees (face models only) |
| `/head/models` | how many face models agreed this frame (1–3) |

For door-style triggers, use separate on and off distances (hysteresis)
rather than a single threshold.

## Camera selection that survives reordering

Windows renumbers cameras when devices are plugged, unplugged or woken up, so
the bridge never stores an index. It stores the camera's **device path**,
**USB VID/PID** and **name**, and matches them against the current device list
every time it opens a camera:

1. **Exact device path:** same camera on the same USB port. This also tells
   two identical cameras apart.
2. **Same VID/PID:** same camera model, moved to a different port.
3. **Same name.**

If the camera disappears, the bridge reports `lost`, keeps retrying with
increasing intervals, and reconnects on its own when the camera comes back.
The last working choice is saved in the config file, so it reconnects after a
reboot too.

## Tuning

**Downsample ratio.** RVM finds the person at reduced resolution, then refines
the edges at full resolution. The RVM authors suggest choosing a ratio so the
reduced image is roughly 256–512 px:

| Input | Portrait / upper body | Full body |
|---|---|---|
| 1280×720 | 0.375 | 0.6 |
| 1920×1080 | 0.25 | 0.4 |
| 3840×2160 | 0.125 | 0.2 |

Other tips:
- **ResNet50** gives noticeably better hair and fine edges and is still fast on a modern RTX card.
- **1080p60 usually beats 4K30** for live work: RVM works at reduced resolution internally anyway, and 60 fps makes the jump between frames smaller.
- Lock exposure, gain, white balance and focus. Automatic adjustments make the edges crawl, and autofocus "breathing" changes the apparent head size.
- **TensorRT** (optional, faster): add `"TensorrtExecutionProvider"` to the front of `model.providers` in the config file. The first run builds an engine for your GPU, which can take several minutes. Engines are cached afterwards.

## Virtual webcam

Turn it on with **Outputs › Virtual Webcam** or `--vcam`. Choose the image with
**Virtual Webcam Image** or `--vcam-mode`:

| Mode | What apps receive | Driver needed |
|---|---|---|
| **Raw** | The untouched camera image. Since the bridge owns the camera, this is how other apps can still use it | OBS Virtual Camera or Unity Capture |
| **Matted** | The person composited over **Colour** | OBS Virtual Camera or Unity Capture |
| **Alpha** | The person with a real alpha channel, *if* the receiving app selects the 32-bit format (see limitations below) | Unity Capture only |

**Alpha mode** works the way some commercial virtual cameras deliver
transparency: the [Unity Capture](https://github.com/schellingb/UnityCapture)
driver offers its frames to Windows apps as 32-bit ARGB. Apps that ask for that
format (TouchDesigner's Video Device In TOP, OBS with *Video Format: ARGB*) get
the alpha; apps that don't (Zoom, browsers) just see the camera image. OBS's own
virtual camera only outputs YUV, so it can't carry alpha.

To install Unity Capture, download the repository, put its `Install` folder
somewhere permanent (the driver is registered from that location), and run
`Install.bat`. If registering fails, right-click it and choose *Run as
administrator*. With no backend configured, the bridge uses Unity Capture when it's installed
and falls back to OBS's camera otherwise. Unity Capture is also the faster
choice: it accepts RGBA, so every mode is sent as an image the GPU has already
built. Set `virtualcam.backend` to `"obs"` in the config file to force OBS.

The virtual webcam always sends straight (non-premultiplied) alpha.

### Known limitations of the stock Unity Capture driver

- **Alpha doesn't reach TouchDesigner.** Unity Capture offers every resolution
  twice: first as 24-bit RGB (no alpha), then as 32-bit ARGB. The Video Device
  In TOP's *Signal Format* menu lists each resolution only once and picks the
  24-bit version, with no way to select the ARGB one. The bridge does send
  alpha to the driver; it's lost when TouchDesigner chooses the format. Apps
  that let you choose the format explicitly (OBS: *Video Format: ARGB*) can
  receive it. **Use Spout for alpha in TouchDesigner.**
- **Advertised as 30 fps.** The driver lists every mode at 30 Hz, so apps that
  take the listed rate (TouchDesigner included) receive 30 fps even though the
  bridge sends 60.

Both are driver behaviours, not bridge settings. See [Roadmap](#roadmap).

Spout is still the better route into TouchDesigner: it hands over a GPU texture
directly, while a virtual webcam goes through shared memory and DirectShow.

## OSC reference

The bridge listens on port **7400** and sends control messages to **7401**,
and head data to **7402** (all on 127.0.0.1; change with `--osc-port` /
`--td-port` / `--head-port` or the config file).

**To the bridge**

| Address | Arguments |
|---|---|
| `/bridge/ping` | Replies with `/bridge/hello` and the full current state |
| `/bridge/devices/refresh` | Re-sends `/bridge/devices` |
| `/bridge/camera/select` | `id` (from `/bridge/devices`; `""` = first camera) |
| `/bridge/camera/backend` | `dshow` \| `msmf` |
| `/bridge/camera/mode` | `w h fps [fourcc]`, or a single string such as `"1920x1080@60"` |
| `/bridge/camera/fourcc` | `YUY2` \| `NV12` \| `MJPG` |
| `/bridge/camera/prop` | `name value` (names listed in `/bridge/propnames`) |
| `/bridge/camera/dialog`, `/bridge/camera/reopen` | none |
| `/bridge/matting/enable` | `0/1` |
| `/bridge/matting/model` | `mobilenetv3\|resnet50 [fp16\|fp32]` |
| `/bridge/matting/downsample` | `float` |
| `/bridge/matting/reset` | none |
| `/bridge/spout/enable`, `/bridge/spout/invert`, `/bridge/spout/premultiply` | `0/1` |
| `/bridge/spout/name` | `string` |
| `/bridge/spout/source` | `camera` \| `foreground` |
| `/bridge/vcam/enable` | `0/1` |
| `/bridge/vcam/mode` | `raw` \| `matted` \| `alpha` |
| `/bridge/vcam/color` | `r g b` (0–1 or 0–255) |
| `/bridge/head/enable`, `/bridge/head/fallback`, `/bridge/head/matte_check` | `0/1` |
| `/bridge/head/tilt`, `/bridge/head/yaw`, `/bridge/head/roll`, `/bridge/head/height`, `/bridge/head/hfov` | `float` (degrees / metres / degrees) |
| `/bridge/head/eye_height` | `float` metres, eye height of the person calibrating (0 = calibrate with the camera level) |
| `/bridge/head/median` | `int` frames (1 = off) |
| `/bridge/head/calib_distance` | `near\|mid\|far metres` |
| `/bridge/head/calibrate` | `near\|far`: record a point now; `mid`: verify at the mid mark (changes nothing) |
| `/bridge/head/calib_clear`, `/bridge/head/reset` | none |
| `/bridge/head/data_port` | `int` |
| `/bridge/save` | Writes current settings to the config file |
| `/bridge/quit` | Exits the bridge |

Settings the bridge already has are ignored, so a controller can safely re-send
everything whenever it reconnects. The TouchDesigner component does exactly that.

**From the bridge** (control port)

| Address | Arguments |
|---|---|
| `/bridge/hello` | `version` |
| `/bridge/heartbeat` | `counter` (every 0.5 s) |
| `/bridge/status` | `state message`, state = `connecting` \| `live` \| `lost` \| `error` \| `stopped` |
| `/bridge/devices` | `id1 label1 id2 label2 …` |
| `/bridge/camera` | `id label width height fps fourcc` (what was actually opened) |
| `/bridge/props` | `name1 value1 name2 value2 …` |
| `/bridge/modes`, `/bridge/fourccs`, `/bridge/propnames` | lists for menus |
| `/bridge/model` | `variant precision device providers downsample filename` |
| `/bridge/outputs` | `spout_on spout_name vcam_on vcam_device` |
| `/bridge/stats` | `camera_fps output_fps inference_ms latency_ms` |
| `/bridge/head/status` | `state message`, state = `off` \| `loading` \| `running` \| `error` |
| `/bridge/head/calib` | calibration summary, e.g. `near@0.90,far@2.40 (2-point, mounted); measured tilt 14.8 yaw -1.2 roll 0.4 (misfit 0.3)` |
| `/bridge/head/angles` | `tilt yaw roll misfit` (degrees) measured by the calibration; no arguments = not measured |
| `/bridge/head/verify` | text, e.g. `verify 1.50 m: reads 1.52 m (+2 cm, +1.3%), eye height 1.64 m (-1 cm)` |
| `/bridge/head/stats` | `fps ms` |
| `/bridge/error` | `message` |
| `/bridge/saved` | `path` |

The head data itself goes to the data port: see [Head data](#head-data-osc-in-chop-channels).

## Configuration file

Default location: `%APPDATA%\onnx_bridge\config.json` (override with
`--config`). It's created by `--save` or the **Save Bridge Config** pulse.
Unknown keys are ignored, so it's safe to edit by hand. Run
`python -m onnx_bridge --help` for the command-line options. The `head` section
also has `fuse` (which face models to average, default
`["scrfd", "scrfd_crop", "tddfa"]`), read at startup.

## Troubleshooting

- **Log says `on cpu`:** check that `onnxruntime-gpu` (not plain
  `onnxruntime`) is installed. Having both installed conflicts: `pip uninstall
  onnxruntime onnxruntime-gpu`, then reinstall `onnxruntime-gpu[cuda,cudnn]`.
  Also update your NVIDIA driver.
- **Image is upside down in TouchDesigner:** turn on **Flip Spout Vertically**.
- **`could not open … (in use by another app?)`:** only one program can use a
  webcam at a time. Close the camera's own app, OBS, browser tabs, any Video
  Device In TOP using it, or the head distance test.
- **`opened but sent no frames (mode not supported?)`:** the camera doesn't
  support that resolution, frame rate and format combination. Try MJPG or a
  lower mode. **Active Camera** shows what was actually negotiated.
- **Camera properties do nothing:** some drivers ignore some controls through
  OpenCV. Use **Driver Settings Dialog**, or the camera maker's app. Many
  cameras store those settings in the camera itself.
- **Edges flicker or stick to the wrong object:** press **Reset Temporal State**,
  try ResNet50, and adjust the downsample ratio.
- **Head tracking says a model is "not available":** run the one-time model
  export (see Install).
- **Matting got slower with head tracking on:** both share the GPU. Compare the
  log line with **Head Tracking** off. Lowering the camera to 30 fps gives each
  more time.

## Head distance test

[docs/headtest.md](docs/headtest.md) describes the bench for comparing head and
face models side by side, with live jitter numbers, CSV logs and an analyzer.
Run it instead of the bridge: `python -m onnx_bridge.headtest`.

## Models and licences

This repo is GPL-3.0. The models are not included in it.

| Model | Used for | Source | Licence notes |
|---|---|---|---|
| RVM | Matting | [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) releases | GPL-3.0 |
| SCRFD | Face boxes | [InsightFace](https://github.com/deepinsight/insightface) release packs `buffalo_sc` / `buffalo_l` | Code MIT; pretrained models are for **non-commercial research** only |
| YOLOv8 head | Turned-away fallback | [Abcfsa/YOLOv8_head_detector](https://github.com/Abcfsa/YOLOv8_head_detector) | No licence file. Converted on your machine, not redistributed. Ultralytics (AGPL-3.0) is only used by the export script |
| 3DDFA_V2 | Face scale and pose | [cleardusk/3DDFA_V2](https://github.com/cleardusk/3DDFA_V2) | MIT |

Check the head-tracking models' terms before using them in paid work.

## Roadmap

Possible future work. Nothing here is scheduled.

- **Forked virtual camera driver.** A lightly modified build of Unity Capture
  (its filter is MIT-licensed) that lists the 32-bit ARGB modes first and
  advertises 60 fps, installed under its own name. This would let
  TouchDesigner and other apps that take the first matching mode receive alpha
  at full frame rate over an ordinary webcam input. The driver has to be
  compiled with Visual Studio, so the plan is a GitHub Actions workflow that
  builds the DLLs from source, so users don't have to trust a prebuilt binary.
- **NDI output** for running the bridge on a separate machine from the show
  computer.
- **macOS support** via Syphon and CoreML.
- **Head tracking:** lens-distortion correction, a measured focal length, and
  optical-flow scale for even steadier Z.

## Development

```bat
pip install -e .[dev,vcam]
pytest
```

The tests download the small MobileNetV3 model once and check that the
bridge's GPU-friendly wrapped model gives the same output as the official one.
The head tests need no model files. The TouchDesigner script is generated from
`td/src/`. After editing those files, run `python tools/build_td_setup.py`.

## License and credits

GPL-3.0, matching Robust Video Matting. See [LICENSE](LICENSE).

The RVM model and weights are by Shanchuan Lin, Linjie Yang, Imran Saleemi and
Soumyadip Sengupta. They are downloaded at runtime from the official RVM releases:

> Lin et al., *Robust High-Resolution Video Matting with Temporal Guidance*, WACV 2022.

SCRFD: Guo et al., *Sample and Computation Redistribution for Efficient Face
Detection*, 2021. 3DDFA_V2: Guo et al., *Towards Fast, Accurate and Stable 3D
Dense Face Alignment*, ECCV 2020.
