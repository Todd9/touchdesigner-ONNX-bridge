# Builds the "onnx_bridge" Base COMP in the network that contains this Text DAT.
#
# How to use:
#   1. In TouchDesigner, create a Text DAT and paste this whole file into it
#      (or point the DAT's File parameter at it).
#   2. Right-click the DAT > Run Script.
#   3. Check "Python Exe" and "Working Dir" on the new component's Bridge page.
#      The defaults (../.venv/Scripts/python.exe and ../) are relative to the
#      .toe's folder and fit a project saved one folder inside the repo. Then
#      press Start Bridge.
#   4. Right-click the component > Save Component .tox... to keep a copy.
#
# Running it again replaces an existing 'onnx_bridge' in the same network.

FILES = {}  # filled in by tools/build_td_setup.py

COMP_NAME = 'onnx_bridge'
REPO_URL = 'https://github.com/Todd9/touchdesigner-ONNX-bridge'
DEFAULT_MODES = ['640x480@30', '1280x720@30', '1280x720@60', '1920x1080@30',
                 '1920x1080@60', '2560x1440@30', '3840x2160@30']
PROP_NAMES = ['brightness', 'contrast', 'saturation', 'hue', 'sharpness', 'gamma', 'gain',
              'exposure', 'auto_exposure', 'white_balance', 'auto_wb', 'focus', 'autofocus',
              'zoom', 'backlight', 'pan', 'tilt']


def setp(o, names, value=None, expr=None):
    """Set the first parameter that exists from a list of candidate names
    (parameter names have shifted slightly between TouchDesigner builds)."""
    for n in names:
        par = getattr(o.par, n, None)
        if par is not None:
            if expr is not None:
                par.expr = expr
            else:
                par.val = value
            return par
    debug('onnx_bridge setup: none of {} exist on {}'.format(names, o.path))
    return None


def first(pars):
    return pars[0]


def str_menu(page, name, label):
    """A string parameter with a dropdown (free text still allowed)."""
    fn = getattr(page, 'appendStrMenu', None) or page.appendStr
    return first(fn(name, label=label))


def build():
    net = me.parent()
    old = net.op(COMP_NAME)
    if old is not None:
        old.destroy()

    comp = net.create(baseCOMP, COMP_NAME)
    comp.nodeX = me.nodeX + 250
    comp.nodeY = me.nodeY
    comp.color = (0.25, 0.45, 0.6)

    # ---------------- custom parameters ----------------
    pg = comp.appendCustomPage('Bridge')
    # Relative paths are resolved against the .toe's folder (project.folder),
    # so a project saved inside the repo (e.g. repo/td/) finds the repo's venv.
    p = first(pg.appendStr('Pythonexe', label='Python Exe'))
    p.default = '../.venv/Scripts/python.exe'; p.val = p.default
    p = first(pg.appendFolder('Workingdir', label='Working Dir')); p.default = '../'; p.val = '../'
    first(pg.appendStr('Extraargs', label='Extra Args'))
    p = first(pg.appendInt('Oscport', label='Bridge OSC Port')); p.default = 7400; p.val = 7400
    p = first(pg.appendInt('Tdport', label='TD OSC Port')); p.default = 7401; p.val = 7401
    first(pg.appendToggle('Autostart', label='Start With Project'))
    p = first(pg.appendToggle('Showconsole', label='Show Console')); p.default = True; p.val = True
    first(pg.appendPulse('Start', label='Start Bridge'))
    first(pg.appendPulse('Stop', label='Stop Bridge'))
    first(pg.appendPulse('Ping', label='Ping'))
    first(pg.appendPulse('Savebridgeconfig', label='Save Bridge Config'))
    for name, label in (('Status', 'Status'), ('Message', 'Message'), ('Bridgeversion', 'Bridge Version'),
                        ('Activecamera', 'Active Camera'), ('Modelinfo', 'Model')):
        first(pg.appendStr(name, label=label)).readOnly = True
    first(pg.appendToggle('Alive', label='Alive')).readOnly = True
    for name, label in (('Camfps', 'Camera FPS'), ('Outfps', 'Output FPS'),
                        ('Inferms', 'Inference ms'), ('Latencyms', 'Latency ms')):
        first(pg.appendFloat(name, label=label)).readOnly = True

    pg = comp.appendCustomPage('Camera')
    p = first(pg.appendMenu('Backend', label='Backend'))
    p.menuNames = ['dshow', 'msmf']; p.menuLabels = ['DirectShow', 'Media Foundation']
    p.default = 'dshow'; p.val = 'dshow'
    p = str_menu(pg, 'Device', 'Device')
    p.menuNames = []; p.menuLabels = []
    first(pg.appendPulse('Refreshdevices', label='Refresh Devices'))
    p = str_menu(pg, 'Mode', 'Mode (WxH@FPS)')
    p.menuNames = DEFAULT_MODES; p.menuLabels = DEFAULT_MODES
    p.default = '1920x1080@60'; p.val = '1920x1080@60'
    p = first(pg.appendMenu('Fourcc', label='Pixel Format'))
    p.menuNames = ['YUY2', 'NV12', 'MJPG']; p.menuLabels = ['YUY2 (uncompressed)', 'NV12 (uncompressed)', 'MJPG (compressed)']
    p.default = 'YUY2'; p.val = 'YUY2'
    first(pg.appendPulse('Reopen', label='Reopen Camera'))
    first(pg.appendPulse('Settingsdialog', label='Driver Settings Dialog'))
    p = first(pg.appendMenu('Propname', label='Property'))
    p.menuNames = PROP_NAMES; p.menuLabels = PROP_NAMES; p.val = 'exposure'
    first(pg.appendFloat('Propvalue', label='Property Value')).normMin = -10
    first(pg.appendPulse('Setprop', label='Set Property'))

    pg = comp.appendCustomPage('Matting')
    p = first(pg.appendToggle('Enable', label='Enable Matting')); p.default = True; p.val = True
    p = first(pg.appendMenu('Model', label='Model'))
    p.menuNames = ['mobilenetv3', 'resnet50']; p.menuLabels = ['MobileNetV3 (fast)', 'ResNet50 (better edges)']
    p.val = 'mobilenetv3'
    p = first(pg.appendMenu('Precision', label='Precision'))
    p.menuNames = ['fp16', 'fp32']; p.menuLabels = ['FP16', 'FP32']; p.val = 'fp16'
    p = first(pg.appendFloat('Downsample', label='Downsample Ratio'))
    p.min = 0.05; p.max = 1.0; p.clampMin = True; p.clampMax = True
    p.normMin = 0.05; p.normMax = 1.0; p.default = 0.25; p.val = 0.25
    first(pg.appendPulse('Resetmatting', label='Reset Temporal State'))

    pg = comp.appendCustomPage('Outputs')
    p = first(pg.appendToggle('Spout', label='Spout Output')); p.default = True; p.val = True
    p = first(pg.appendStr('Spoutname', label='Spout Sender')); p.default = 'ONNX_Bridge'; p.val = 'ONNX_Bridge'
    first(pg.appendToggle('Spoutinvert', label='Flip Spout Vertically'))
    p = first(pg.appendMenu('Spoutsource', label='Spout RGB'))
    p.menuNames = ['camera', 'foreground']; p.menuLabels = ['Camera Image', 'RVM Foreground (no spill)']
    p.val = 'camera'
    first(pg.appendToggle('Premultiply', label='Premultiply Alpha'))
    first(pg.appendToggle('Vcam', label='Virtual Webcam'))
    p = first(pg.appendMenu('Vcammode', label='Virtual Webcam Image'))
    p.menuNames = ['raw', 'matted', 'alpha']; p.menuLabels = ['Raw Camera', 'Person Over Colour', 'Person With Alpha (Unity Capture)']; p.val = 'raw'
    rgb = pg.appendRGB('Vcamcolor', label='Virtual Webcam Colour')
    for par, v in zip(rgb, (0.0, 1.0, 0.0)):
        par.default = v
        par.val = v

    pg = comp.appendCustomPage('Head')
    p = first(pg.appendToggle('Headenable', label='Head Tracking')); p.default = True; p.val = True
    p = first(pg.appendInt('Headport', label='Head Data Port')); p.default = 7402; p.val = 7402
    for name, label, default, lo, hi in (('Headtilt', 'Camera Tilt (deg down)', 15.0, 0.0, 45.0),
                                         ('Headyaw', 'Camera Yaw (deg, + = its right)', 0.0, -45.0, 45.0),
                                         ('Headroll', 'Camera Roll (deg, + = right side up)', 0.0, -20.0, 20.0),
                                         ('Headheight', 'Camera Height (m)', 2.13, 0.0, 4.0),
                                         ('Headhfov', 'Camera Horizontal FOV (deg)', 78.0, 30.0, 150.0)):
        p = first(pg.appendFloat(name, label=label))
        p.normMin, p.normMax, p.default, p.val = lo, hi, default, default
    p = first(pg.appendInt('Headmedian', label='Median Frames (1 = off)'))
    p.min = 1; p.clampMin = True; p.normMin, p.normMax, p.default, p.val = 1, 15, 5, 5
    p = first(pg.appendToggle('Headfallback', label='YOLO Fallback (face turned away)')); p.default = True; p.val = True
    first(pg.appendToggle('Headmattecheck', label='Matte Check (uses previous frame)'))
    # Eye height of the person calibrating: set it to measure the camera's angles.
    p = first(pg.appendFloat('Eyeheight', label='Calibration Eye Height (m, 0 = camera level)'))
    p.normMin, p.normMax, p.default, p.val = 0.0, 2.2, 0.0, 0.0
    for name, label, default in (('Calibnear', 'Calibration Near (m)', 0.9), ('Calibmid', 'Verify Distance (m)', 1.5),
                                 ('Calibfar', 'Calibration Far (m)', 2.4)):
        p = first(pg.appendFloat(name, label=label))
        p.normMin, p.normMax, p.default, p.val = 0.3, 4.0, default, default
    first(pg.appendPulse('Recordnear', label='Record Near Point'))
    first(pg.appendPulse('Recordfar', label='Record Far Point'))
    first(pg.appendPulse('Recordmid', label='Verify at Mid Point'))
    for name, label in (('Measuredtilt', 'Measured Tilt'), ('Measuredyaw', 'Measured Yaw'),
                        ('Measuredroll', 'Measured Roll'), ('Measuredmisfit', 'Measured Misfit (deg)')):
        p = first(pg.appendFloat(name, label=label)); p.readOnly = True
    p.default = p.val = -1  # misfit -1 = not measured
    first(pg.appendPulse('Usemeasured', label='Use Measured Angles'))
    first(pg.appendPulse('Clearcalib', label='Clear Calibration'))
    first(pg.appendPulse('Resethead', label='Reset Head Tracking'))
    for name, label in (('Headstatus', 'Head Status'), ('Calibration', 'Calibration'), ('Verify', 'Verify Result')):
        first(pg.appendStr(name, label=label)).readOnly = True
    for name, label in (('Headfps', 'Head FPS'), ('Headms', 'Head ms')):
        first(pg.appendFloat(name, label=label)).readOnly = True

    pg = comp.appendCustomPage('About')
    p = first(pg.appendStr('Repourl', label='Repository')); p.default = REPO_URL; p.val = REPO_URL
    p.readOnly = True
    first(pg.appendPulse('Opengithub', label='Open GitHub Page'))

    # ---------------- internals ----------------
    def text_dat(name, key, x, y):
        d = comp.create(textDAT, name)
        d.text = FILES[key]
        d.nodeX, d.nodeY = x, y
        return d

    text_dat('bridge_logic', 'bridge_logic.py', 0, 300)
    cb = text_dat('oscin_callbacks', 'oscin_callbacks.py', 0, 0)

    oscin = comp.create(oscinDAT, 'oscin')
    oscin.nodeX, oscin.nodeY = 0, -150
    setp(oscin, ['port'], expr='parent().par.Tdport')
    setp(oscin, ['callbacks'], cb.name)
    setp(oscin, ['maxlines'], 20)

    oscout = comp.create(oscoutDAT, 'oscout')
    oscout.nodeX, oscout.nodeY = 200, -150
    setp(oscout, ['address', 'netaddress'], '127.0.0.1')
    setp(oscout, ['port'], expr='parent().par.Oscport')

    parexec = comp.create(parameterexecuteDAT, 'parexec')
    parexec.nodeX, parexec.nodeY = 200, -300
    parexec.text = FILES['parexec_callbacks.py']
    setp(parexec, ['op'], '..')
    setp(parexec, ['pars'], '*')
    setp(parexec, ['custom'], True)
    setp(parexec, ['builtin'], False)
    setp(parexec, ['valuechange'], True)
    setp(parexec, ['onpulse'], True)

    execdat = comp.create(executeDAT, 'execute')
    execdat.nodeX, execdat.nodeY = 400, -300
    execdat.text = FILES['execute_callbacks.py']
    setp(execdat, ['start'], True)
    setp(execdat, ['framestart'], True)
    setp(execdat, ['exit'], True)

    for name, x in (('devices', 600), ('camera_props', 800)):
        t = comp.create(tableDAT, name)
        t.nodeX, t.nodeY = x, 0
        t.clear()

    spout = comp.create(syphonspoutinTOP, 'spoutin')
    spout.nodeX, spout.nodeY = 600, -300
    setp(spout, ['sendername'], expr='parent().par.Spoutname')
    out = comp.create(outTOP, 'out1')
    out.nodeX, out.nodeY = 800, -300
    out.inputConnectors[0].connect(spout)

    # Head data: the bridge sends /head/z, /head/wall_out, ... every frame to
    # Headport; the OSC In CHOP turns each address into a channel.
    headin = comp.create(oscinCHOP, 'headin')
    headin.nodeX, headin.nodeY = 600, -500
    setp(headin, ['port'], expr='parent().par.Headport')
    headout = comp.create(outCHOP, 'head_out')
    headout.nodeX, headout.nodeY = 800, -500
    headout.inputConnectors[0].connect(headin)

    comp.op('bridge_logic').module.set_status(
        comp, 'idle', 'check Python Exe and Working Dir (relative to this .toe), then press Start Bridge')
    debug('onnx_bridge component created at ' + comp.path)
    return comp


build()
