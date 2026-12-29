# bridge_logic: shared logic for the ONNX Bridge component.
# Lives in a Text DAT named 'bridge_logic' inside the component. The callback DATs
# call into it with the component as the first argument.
#
# Design: TouchDesigner's parameters are the source of truth while connected.
# Whenever the bridge says hello, TD pushes every setting to it; the bridge
# ignores settings that haven't changed, so this never interrupts the feed.
# Incoming messages only update status fields and menus.

import os
import shlex
import subprocess
import time

# Module-level state survives while TouchDesigner runs (not saved in the .toe).
_PROCS = {}       # comp path -> subprocess.Popen
_LAST_BEAT = {}   # comp path -> time of last heartbeat
_LAST_PING = {}   # comp path -> time of last ping
_PROPS = {}       # comp path -> {name: value}
_LABELS = {}      # device id -> last known label (for unplugged cameras)

ALIVE_TIMEOUT = 2.0
PING_INTERVAL = 2.0


def _osc(comp):
    return comp.op('oscout')


def send(comp, address, *args):
    try:
        _osc(comp).sendOSC(address, list(args))
    except Exception as e:  # bridge not running is normal
        debug('ONNX Bridge OSC send failed: {}'.format(e))


# ---------------------------------------------------------------------------
# Process control
# ---------------------------------------------------------------------------
def start(comp):
    key = comp.path
    proc = _PROCS.get(key)
    if proc is not None and proc.poll() is None:
        set_status(comp, 'running', 'bridge already running (pid {})'.format(proc.pid))
        return
    exe = _resolve(comp.par.Pythonexe.eval()) or 'py'
    workdir = _resolve(comp.par.Workingdir.eval()) or None
    cmd = [exe, '-m', 'onnx_bridge',
           '--osc-port', str(int(comp.par.Oscport.eval())),
           '--td-port', str(int(comp.par.Tdport.eval())),
           '--head-port', str(int(comp.par.Headport.eval()))]
    extra = comp.par.Extraargs.eval()
    if extra:
        cmd += shlex.split(extra, posix=False)
    flags = 0
    if comp.par.Showconsole.eval():
        flags = getattr(subprocess, 'CREATE_NEW_CONSOLE', 0)
    else:
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        _PROCS[key] = subprocess.Popen(cmd, cwd=workdir, creationflags=flags)
        set_status(comp, 'starting', ' '.join(cmd))
    except Exception as e:
        set_status(comp, 'error', 'could not start bridge: {}'.format(e))


def _resolve(path):
    """Relative paths are taken relative to the .toe's folder. A bare command
    such as 'py' (no folder in it) is left for Windows to find on PATH."""
    if not path:
        return path
    if os.path.isabs(path) or ('/' not in path and '\\' not in path):
        return path
    return os.path.normpath(os.path.join(project.folder, path))


def stop(comp):
    send(comp, '/bridge/quit')
    proc = _PROCS.pop(comp.path, None)
    if proc is not None:
        def _kill(p=proc):
            if p.poll() is None:
                p.terminate()
        run('args[0]()', _kill, delayFrames=int(3 * project.cookRate))


# ---------------------------------------------------------------------------
# Pushing settings to the bridge
# ---------------------------------------------------------------------------
def push_all(comp):
    p = comp.par
    send(comp, '/bridge/camera/backend', p.Backend.eval())
    if p.Device.eval():
        send(comp, '/bridge/camera/select', p.Device.eval())
    push_par(comp, p.Mode)
    push_par(comp, p.Enable)
    push_par(comp, p.Model)
    push_par(comp, p.Downsample)
    push_par(comp, p.Spout)
    push_par(comp, p.Spoutname)
    push_par(comp, p.Spoutinvert)
    push_par(comp, p.Spoutsource)
    push_par(comp, p.Premultiply)
    push_par(comp, p.Vcammode)
    push_par(comp, p.Vcamcolorr)
    push_par(comp, p.Vcam)
    for par in (p.Headport, p.Headtilt, p.Headyaw, p.Headroll, p.Headheight, p.Headhfov, p.Eyeheight,
                p.Headmedian, p.Headfallback,
                p.Headmattecheck, p.Calibnear, p.Calibmid, p.Calibfar, p.Headenable):
        push_par(comp, par)


def push_par(comp, par):
    p = comp.par
    n = par.name
    if n == 'Backend':
        send(comp, '/bridge/camera/backend', par.eval())
    elif n == 'Device':
        if par.eval():
            send(comp, '/bridge/camera/select', par.eval())
    elif n in ('Mode', 'Fourcc'):
        mode = p.Mode.eval()
        try:
            size, _, fps = mode.partition('@')
            w, _, h = size.partition('x')
            send(comp, '/bridge/camera/mode', int(w), int(h), float(fps or 30), p.Fourcc.eval())
        except ValueError:
            set_status(comp, 'error', 'bad mode "{}" (use WIDTHxHEIGHT@FPS)'.format(mode))
    elif n == 'Enable':
        send(comp, '/bridge/matting/enable', int(par.eval()))
    elif n in ('Model', 'Precision'):
        send(comp, '/bridge/matting/model', p.Model.eval(), p.Precision.eval())
    elif n == 'Downsample':
        send(comp, '/bridge/matting/downsample', float(par.eval()))
    elif n == 'Spout':
        send(comp, '/bridge/spout/enable', int(par.eval()))
    elif n == 'Spoutname':
        send(comp, '/bridge/spout/name', par.eval())
    elif n == 'Spoutinvert':
        send(comp, '/bridge/spout/invert', int(par.eval()))
    elif n == 'Spoutsource':
        send(comp, '/bridge/spout/source', par.eval())
    elif n == 'Premultiply':
        send(comp, '/bridge/spout/premultiply', int(par.eval()))
    elif n == 'Vcam':
        send(comp, '/bridge/vcam/enable', int(par.eval()))
    elif n == 'Vcammode':
        send(comp, '/bridge/vcam/mode', par.eval())
    elif n == 'Headenable':
        send(comp, '/bridge/head/enable', int(par.eval()))
    elif n == 'Headport':
        send(comp, '/bridge/head/data_port', int(par.eval()))
    elif n == 'Headtilt':
        send(comp, '/bridge/head/tilt', float(par.eval()))
    elif n == 'Headyaw':
        send(comp, '/bridge/head/yaw', float(par.eval()))
    elif n == 'Headroll':
        send(comp, '/bridge/head/roll', float(par.eval()))
    elif n == 'Eyeheight':
        send(comp, '/bridge/head/eye_height', float(par.eval()))
    elif n == 'Headheight':
        send(comp, '/bridge/head/height', float(par.eval()))
    elif n == 'Headhfov':
        send(comp, '/bridge/head/hfov', float(par.eval()))
    elif n == 'Headmedian':
        send(comp, '/bridge/head/median', int(par.eval()))
    elif n == 'Headfallback':
        send(comp, '/bridge/head/fallback', int(par.eval()))
    elif n == 'Headmattecheck':
        send(comp, '/bridge/head/matte_check', int(par.eval()))
    elif n in ('Calibnear', 'Calibmid', 'Calibfar'):
        send(comp, '/bridge/head/calib_distance', n[5:], float(par.eval()))
    elif n.startswith('Vcamcolor'):
        send(comp, '/bridge/vcam/color', float(p.Vcamcolorr.eval()), float(p.Vcamcolorg.eval()),
             float(p.Vcamcolorb.eval()))


def on_pulse(comp, par):
    n = par.name
    if n == 'Start':
        start(comp)
    elif n == 'Stop':
        stop(comp)
    elif n == 'Refreshdevices':
        send(comp, '/bridge/devices/refresh')
    elif n == 'Reopen':
        send(comp, '/bridge/camera/reopen')
    elif n == 'Settingsdialog':
        send(comp, '/bridge/camera/dialog')
    elif n == 'Setprop':
        send(comp, '/bridge/camera/prop', comp.par.Propname.eval(), float(comp.par.Propvalue.eval()))
    elif n == 'Resetmatting':
        send(comp, '/bridge/matting/reset')
    elif n == 'Savebridgeconfig':
        send(comp, '/bridge/save')
    elif n == 'Ping':
        send(comp, '/bridge/ping')
    elif n in ('Recordnear', 'Recordmid', 'Recordfar'):
        label = n[6:]
        # send the distance first, in case it was typed but not yet sent
        send(comp, '/bridge/head/calib_distance', label, float(getattr(comp.par, 'Calib' + label).eval()))
        send(comp, '/bridge/head/calibrate', label)
    elif n == 'Clearcalib':
        send(comp, '/bridge/head/calib_clear')
    elif n == 'Usemeasured':
        p = comp.par
        if p.Measuredmisfit.eval() < 0:
            set_status(comp, 'error', 'no measured angles: set the eye height and record near and far')
        else:  # TD stays the source of truth: the change is pushed like a typed value
            p.Headtilt, p.Headyaw, p.Headroll = p.Measuredtilt.eval(), p.Measuredyaw.eval(), p.Measuredroll.eval()
    elif n == 'Opengithub':
        ui.viewFile(comp.par.Repourl.eval())
    elif n == 'Resethead':
        send(comp, '/bridge/head/reset')


# ---------------------------------------------------------------------------
# Incoming messages
# ---------------------------------------------------------------------------
def set_status(comp, state, message=''):
    comp.par.Status = state
    comp.par.Message = message


def _set_menu(par, names, labels, keep_current=True):
    names = [str(n) for n in names]
    labels = [str(l) for l in labels]
    cur = par.eval()
    if keep_current and cur and cur not in names:
        names.append(cur)
        labels.append('(not connected) ' + _LABELS.get(cur, cur[-40:]))
    par.menuNames = names
    par.menuLabels = labels


def on_osc(comp, address, args):
    p = comp.par
    key = comp.path
    if address == '/bridge/heartbeat':
        _LAST_BEAT[key] = time.time()
        if not p.Alive.eval():
            p.Alive = True
    elif address == '/bridge/hello':
        _LAST_BEAT[key] = time.time()
        p.Alive = True
        p.Bridgeversion = args[0] if args else ''
        push_all(comp)
    elif address == '/bridge/status':
        set_status(comp, args[0] if args else '', args[1] if len(args) > 1 else '')
    elif address == '/bridge/error':
        p.Message = 'ERROR: ' + (str(args[0]) if args else '')
        debug('ONNX Bridge: ' + p.Message.eval())
    elif address == '/bridge/devices':
        ids = list(args[0::2])
        labels = list(args[1::2])
        _LABELS.update(zip(ids, labels))
        _set_menu(p.Device, ids, labels)
        table = comp.op('devices')
        table.clear()
        table.appendRow(['id', 'label'])
        for i, l in zip(ids, labels):
            table.appendRow([i, l])
    elif address == '/bridge/camera':
        dev_id, label, w, h, fps, fourcc = (list(args) + [''] * 6)[:6]
        if dev_id and label:
            _LABELS[dev_id] = label
        if dev_id and not p.Device.eval():
            p.Device = dev_id  # bridge picked the first camera; show it
        p.Activecamera = '{}  {}x{}@{:g} {}'.format(label, w, h, float(fps or 0), fourcc) if label else ''
    elif address == '/bridge/props':
        props = dict(zip(args[0::2], args[1::2]))
        _PROPS[key] = props
        table = comp.op('camera_props')
        table.clear()
        table.appendRow(['property', 'value'])
        for k, v in props.items():
            table.appendRow([k, v])
    elif address == '/bridge/modes':
        _set_menu(p.Mode, list(args), list(args))
    elif address == '/bridge/fourccs':
        _set_menu(p.Fourcc, list(args), list(args))
    elif address == '/bridge/propnames':
        _set_menu(p.Propname, list(args), list(args), keep_current=False)
    elif address == '/bridge/model':
        a = (list(args) + [''] * 6)[:6]
        p.Modelinfo = '{} on {} ({})'.format(a[5] or (str(a[0]) + ' ' + str(a[1])), a[2], a[3])
    elif address == '/bridge/stats':
        cam, out, infer, lat = (list(args) + [0, 0, 0, 0])[:4]
        p.Camfps = cam
        p.Outfps = out
        p.Inferms = infer
        p.Latencyms = lat
    elif address == '/bridge/head/status':
        p.Headstatus = '{} {}'.format(args[0] if args else '', args[1] if len(args) > 1 else '').strip()
    elif address == '/bridge/head/calib':
        p.Calibration = str(args[0]) if args else ''
    elif address == '/bridge/head/angles':  # tilt, yaw, roll, misfit; nothing = not measured
        a = list(args)
        if len(a) >= 4:
            p.Measuredtilt, p.Measuredyaw, p.Measuredroll, p.Measuredmisfit = [round(float(v), 2) for v in a[:4]]
        else:
            p.Measuredtilt = p.Measuredyaw = p.Measuredroll = 0
            p.Measuredmisfit = -1
    elif address == '/bridge/head/verify':
        p.Verify = str(args[0]) if args else ''
    elif address == '/bridge/head/stats':
        fps, ms = (list(args) + [0, 0])[:2]
        p.Headfps = fps
        p.Headms = ms
    elif address == '/bridge/saved':
        p.Message = 'saved bridge config to ' + (str(args[0]) if args else '')


# ---------------------------------------------------------------------------
# Watchdog (called every frame from the Execute DAT)
# ---------------------------------------------------------------------------
def tick(comp):
    key = comp.path
    now = time.time()
    alive = (now - _LAST_BEAT.get(key, 0)) < ALIVE_TIMEOUT
    if comp.par.Alive.eval() != alive:
        comp.par.Alive = alive
        if not alive:
            set_status(comp, 'disconnected', 'no heartbeat from bridge')
            comp.par.Camfps = 0
            comp.par.Outfps = 0
            comp.par.Headfps = 0
    if not alive and now - _LAST_PING.get(key, 0) > PING_INTERVAL:
        _LAST_PING[key] = now
        send(comp, '/bridge/ping')
    proc = _PROCS.get(key)
    if proc is not None and proc.poll() is not None:
        _PROCS.pop(key, None)
        set_status(comp, 'error', 'bridge process exited with code {}'.format(proc.returncode))


def on_exit(comp):
    send(comp, '/bridge/quit')
    proc = _PROCS.pop(comp.path, None)
    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=2)
        except Exception:
            proc.terminate()


def on_start(comp):
    if comp.par.Autostart.eval():
        start(comp)
    send(comp, '/bridge/ping')
