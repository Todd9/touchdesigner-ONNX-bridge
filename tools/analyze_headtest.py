"""Summarise a headtest CSV: how noisy is each model/metric's distance estimate?

    pip install matplotlib
    python tools/analyze_headtest.py headtest_runs/20261214_101500_corridor.csv

Every size metric in the CSV (box width, height, eye distance, 3DDFA scale...)
is turned into a distance and compared on the same footing:

* All metrics are scaled to agree with the first series' median distance
  (which is calibrated if you pressed C during the run), so "cm" figures are
  comparable. The "%" figures don't depend on that scaling at all.
* Still segments are found automatically (the consensus of all series barely
  moving for at least --min-still seconds). Within them, any movement is
  noise: "std" is the spread around the segment mean (jitter plus slow
  wander), "p2p" the full peak-to-peak range.
* "jitter" is the robust frame-to-frame noise over the whole run, which
  ignores slow real movement, so it also works on walking footage.
* "own" splits jitter into the part that is the model's own noise and the
  part every model sees (real head movement), by comparing models with each
  other (the "three-cornered hat" method used for clocks): if two models'
  noise is independent, var(a - b) = own_a + own_b, and movement cancels.
* "drift" is slow error: how far a track wanders from the consensus of all
  series once both are smoothed over 0.5 s (head-pose and hair effects,
  for example). Filters can't remove this part.

Writes <csv>_summary.txt and <csv>_plot.png next to the CSV.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

SIZE_METRICS = ("w", "h", "wh", "iod", "kps", "scale", "inv")


def load(path: Path):
    fused_sources = {}
    with open(path, newline="") as f:
        lines = f.readlines()
    for line in lines:
        for how in (" = average of ", " = median of "):
            if line.startswith("# ") and how in line:
                name, srcs = line[2:].strip().split(how)
                fused_sources[name] = srcs.split(",")
    rows = list(csv.reader(l for l in lines if not l.startswith("#")))
    header, body = rows[0], rows[1:]
    cols = {}
    for i, name in enumerate(header):
        col = np.array([float(r[i]) if i < len(r) and r[i] != "" else np.nan for r in body])
        cols[name] = col
    series = [h[:-6] for h in header if h.endswith("_valid")]
    return cols, series, fused_sources


def robust_jitter(v: np.ndarray) -> float:
    d = np.diff(v)
    d = d[np.isfinite(d)]
    if d.size < 5:
        return math.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


def rvar(x: np.ndarray) -> float:
    """Robust variance (MAD based)."""
    x = x[np.isfinite(x)]
    if x.size < 10:
        return math.nan
    return float((1.4826 * np.median(np.abs(x - np.median(x)))) ** 2)


def own_noise(diffs: dict, primaries: list, related: dict) -> dict:
    """Per-track independent noise variance from frame-to-frame log-distance changes.

    Solves own_i + own_j = var(d_i - d_j) by least squares over pairs of primary
    tracks, then estimates every other track against the primaries it is not
    related to (same series, or a fused series and its sources).
    """
    import itertools
    rows, rhs = [], []
    for i, j in itertools.combinations(range(len(primaries)), 2):
        a, b = primaries[i], primaries[j]
        if b in related[a]:
            continue
        v = rvar(diffs[a] - diffs[b])
        if math.isfinite(v):
            r = np.zeros(len(primaries))
            r[i] = r[j] = 1
            rows.append(r)
            rhs.append(v)
    own = {}
    if len(rows) >= len(primaries) and len(primaries) >= 3:
        sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
        own = {p: max(float(v), 0.0) for p, v in zip(primaries, sol)}
    for label in diffs:
        if label in own:
            continue
        ests = [rvar(diffs[label] - diffs[p]) - own[p] for p in own if p not in related[label] and label not in related[p]]
        ests = [e for e in ests if math.isfinite(e)]
        if ests:
            own[label] = max(float(np.median(ests)), 0.0)
    return own


def rolling_median(v: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(v, np.nan)
    h = n // 2
    for i in range(len(v)):
        w = v[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w)]
        if w.size:
            out[i] = np.median(w)
    return out


def find_still(consensus: np.ndarray, fps: float, min_still: float, tol_pct: float):
    """Segments where the smoothed consensus stays within tol_pct of its own mean."""
    smooth = rolling_median(consensus, max(3, int(fps * 0.25)) | 1)
    win = max(3, int(fps * 0.5))
    still = np.zeros(len(smooth), bool)
    for i in range(len(smooth) - win):
        w = smooth[i:i + win]
        if np.isfinite(w).all() and (w.max() - w.min()) / np.mean(w) * 100 < tol_pct:
            still[i:i + win] = True
    segs, start = [], None
    for i, s in enumerate(np.append(still, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if (i - start) / fps >= min_still:
                segs.append((start, i))
            start = None
    return segs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--min-still", type=float, default=1.5, help="shortest still segment, seconds (default 1.5)")
    ap.add_argument("--still-tol", type=float, default=3.0,
                    help="max %% drift of the smoothed consensus within 0.5 s to count as still (default 3)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    cols, series, fused_sources = load(args.csv)
    t = cols["t"]
    fps = 1 / np.median(np.diff(t)) if len(t) > 2 else 30.0
    n = len(t)
    duration = t[-1] - t[0] if n > 1 else 0.0

    # Distance for every (series, metric): K / size, K chosen to match the
    # first series' median distance.
    ref_z = cols[f"{series[0]}_z"]
    ref_med = np.nanmedian(ref_z) if np.isfinite(ref_z).any() else 1.0
    tracks = {}  # label -> distance array
    det = {}
    ms = {}
    for s in series:
        valid = cols[f"{s}_valid"] == 1
        det[s] = 100 * valid.mean()
        ms[s] = np.nanmean(cols[f"{s}_ms"])
        for m in SIZE_METRICS:
            key = f"{s}_{m}"
            if key not in cols:
                continue
            size = np.where(valid & (cols[key] > 0), cols[key], np.nan)
            if not np.isfinite(size).any():
                continue
            raw = 1.0 / size
            tracks[f"{s}:{m}"] = raw * (ref_med / np.nanmedian(raw))

    labels = list(tracks)
    consensus = np.nanmedian(np.stack([tracks[l] for l in labels]), axis=0)
    segs = find_still(consensus, fps, args.min_still, args.still_tol)

    # ---- own noise and drift, on log distance (changes are relative)
    primaries = [f"{s}:{_primary(cols, s)}" for s in series]
    primaries = [p for p in primaries if p in tracks]
    fused = [s for s in series if f"{s}_inv" in cols]
    related = {l: {x for x in labels if x.split(":")[0] == l.split(":")[0]} for l in labels}
    def expand(name, seen=()):
        out = set()
        for x in fused_sources.get(name) or [y for y in series if y != name]:
            out.add(x)
            if x in fused_sources and x not in seen:
                out |= expand(x, seen + (name,))
        return out

    for f in fused:
        # a derived series shares noise with its sources (all of them if the CSV doesn't say which)
        srcs = expand(f) | set(fused)
        members = {x for x in labels if x.split(":")[0] in srcs}
        for l in labels:
            if l.split(":")[0] == f:
                related[l] |= members
            elif l in members:
                related[l] |= {x for x in labels if x.split(":")[0] == f}
    logs = {l: np.log(tracks[l]) for l in labels}
    good = np.append(np.diff(t) < 1.5 * np.median(np.diff(t)), False)[:-1] if n > 1 else np.array([])
    base = [p for p in primaries if p.split(":")[0] not in fused]
    cons0 = np.nanmedian(np.stack([logs[p] for p in base]), axis=0) if base else np.zeros(n)
    diffs = {}
    for l in labels:
        # leave out frames where this track is off by >15% (wrong target, lost face):
        # those are counted as spikes, not as everyday jitter
        ok = np.abs(logs[l] - cons0) < 0.15
        diffs[l] = np.where(good & ok[1:] & ok[:-1], np.diff(logs[l]), np.nan)
    own = own_noise(diffs, base, related)
    cons_log = np.nanmedian(np.stack([logs[p] for p in base]), axis=0) if base else np.log(consensus)
    smooth_n = max(3, int(fps * 0.5)) | 1
    cons_s = rolling_median(cons_log, smooth_n)
    drift = {}
    for l in labels:
        dev = rolling_median(logs[l], smooth_n) - cons_s
        drift[l] = math.sqrt(rvar(dev)) * 100 if np.isfinite(dev).sum() > 20 else math.nan

    lines = [f"{args.csv.name}: {n} frames over {duration:.1f} s ({fps:.1f} fps between frames"
             f"{'; includes pauses/gaps' if duration > 1.2 * n / fps else ''}); "
             f"distances scaled to {series[0]}'s median {ref_med:.2f} m",
             f"{len(segs)} still segment(s): " + ", ".join(
                 f"{t[a]:.1f}-{t[b - 1]:.1f}s @ {np.nanmedian(consensus[a:b]):.2f} m" for a, b in segs), ""]
    hdr = (f"{'series:metric':<24}{'det%':>6}{'ms':>6}{'jitter':>9}{'jit%':>7}{'own%':>7}{'drift%':>8}"
           f"{'still std%':>11}{'p2p':>8}{'spikes':>8}")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    rows = []
    for l in labels:
        s, m = l.split(":")
        z = tracks[l]
        jit = robust_jitter(z)
        stds, p2ps, rels = [], [], []
        for a, b in segs:
            w = z[a:b]
            w = w[np.isfinite(w)]
            if w.size > 5:
                stds.append(np.std(w))
                p2ps.append(np.ptp(w))
                rels.append(np.std(w) / np.mean(w) * 100)
        d = np.abs(np.diff(z))
        d = d[np.isfinite(d)]
        spikes = int((d > 6 * jit * math.sqrt(2)).sum()) if jit > 0 else 0
        o = math.sqrt(own[l]) * 100 if l in own else math.nan
        rows.append((o if math.isfinite(o) else 99, drift[l] if math.isfinite(drift[l]) else 99, l))
        lines.append(f"{l:<24}{det[s]:6.1f}{ms[s]:6.1f}{jit * 100:7.2f}cm{jit / ref_med * 100:6.2f}%{o:6.2f}%"
                     f"{drift[l]:7.2f}%{(np.mean(rels) if rels else math.nan):10.2f}%"
                     f"{(np.mean(p2ps) * 100 if p2ps else math.nan):6.1f}cm{spikes:8d}")
    lines += ["", "jit% = frame-to-frame jitter; own% = the model's own part of it; drift% = slow error vs consensus",
              "Lowest own noise: " + ", ".join(f"{l} {o:.2f}%" for o, _, l in sorted(rows)[:4]),
              "Lowest drift:     " + ", ".join(f"{l} {d:.2f}%" for _, d, l in sorted(rows, key=lambda r: r[1])[:4])]
    # ---- what-if averages of the live metrics, from this same recording
    combos = []
    import itertools
    cand = [p for p in base if np.isfinite(diffs[p]).sum() > 50]
    for k in (2, 3):
        for members in itertools.combinations(cand, k):
            others = [p for p in own if p in cand and p not in members]
            if len(others) < 2:
                continue
            avg = np.nanmean(np.stack([logs[m] for m in members]), axis=0)
            ok = np.abs(avg - cons0) < 0.15
            d = np.where(good & ok[1:] & ok[:-1], np.diff(avg), np.nan)
            ests = [rvar(d - diffs[o]) - own[o] for o in others]
            ests = [e for e in ests if math.isfinite(e)]
            dev = rolling_median(avg, smooth_n) - cons_s
            indep = math.sqrt(sum(own[m] for m in members if m in own)) / k * 100
            if ests:
                combos.append((math.sqrt(max(np.mean(ests), 0)) * 100, indep, math.sqrt(rvar(dev)) * 100,
                               " + ".join(members)))
    if combos:
        lines += ["", "What if we averaged them? (geometric mean, from this recording. own% is measured against the "
                  "models left out, so it's rough with few series; 'indep' is what independent noise would give. "
                  "drift is vs the consensus of all series, which flatters averages of many of them)",
                  f"{'average of':<48}{'own%':>7}{'indep':>8}{'drift%':>8}"]
        for o, ind, d, name in sorted(combos, key=lambda c: c[0] + c[2])[:8]:
            lines.append(f"{name:<48}{o:6.2f}%{ind:7.2f}%{d:7.2f}%")
    if segs:
        lines += ["", "Mean distance per still segment (compare with your tape marks):",
                  f"{'segment':<16}" + "".join(f"{s[:12]:>13}" for s in series)]
        for a, b in segs:
            vals = []
            for s in series:
                z = cols[f"{s}_z"][a:b]
                vals.append(f"{np.nanmean(z):12.3f}m" if np.isfinite(z).any() else f"{'-':>13}")
            lines.append(f"{t[a]:6.1f}-{t[b - 1]:6.1f}s  " + "".join(vals))
        lines.append("(these use each series' live calibration from the run, i.e. the CSV z column)")

    text = "\n".join(lines)
    print(text)
    out_txt = args.csv.with_name(args.csv.stem + "_summary.txt")
    out_txt.write_text(text + "\n")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("\n(pip install matplotlib for the plot)")
            return 0
        primary = [f"{s}:{_primary(cols, s)}" for s in series]
        primary = [p for p in primary if p in tracks]
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        smooth = rolling_median(consensus, max(3, int(fps * 0.5)) | 1)
        for l in primary:
            a1.plot(t, tracks[l], lw=0.8, label=l)
            a2.plot(t, (tracks[l] - smooth) / smooth * 100, lw=0.6, label=l)
        for a, b in segs:
            for ax in (a1, a2):
                ax.axvspan(t[a], t[b - 1], color="0.9", zorder=0)
        a1.set_ylabel("distance (m)")
        a1.legend(fontsize=8, ncol=4)
        a1.set_title(f"{args.csv.name} (grey = still segments)")
        a2.set_ylabel("difference from smoothed consensus (%)")
        a2.set_ylim(-10, 10)
        a2.set_xlabel("time (s)")
        fig.tight_layout()
        out_png = args.csv.with_name(args.csv.stem + "_plot.png")
        fig.savefig(out_png, dpi=110)
        print(f"\nwrote {out_txt.name}, {out_png.name}")
    return 0


def _primary(cols, s):
    """The live metric: the one whose values match the series' size column."""
    size = cols[f"{s}_size"]
    for m in SIZE_METRICS:
        c = cols.get(f"{s}_{m}")
        if c is not None and np.isfinite(size).any() and np.allclose(c[np.isfinite(size)], size[np.isfinite(size)],
                                                                     rtol=1e-3, equal_nan=True):
            return m
    return "w"


if __name__ == "__main__":
    sys.exit(main())
