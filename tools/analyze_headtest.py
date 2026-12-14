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

Writes <csv>_summary.txt and <csv>_plot.png next to the CSV.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

SIZE_METRICS = ("w", "h", "wh", "iod", "kps", "scale")


def load(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    cols = {}
    for i, name in enumerate(header):
        col = np.array([float(r[i]) if i < len(r) and r[i] != "" else np.nan for r in body])
        cols[name] = col
    series = [h[:-6] for h in header if h.endswith("_valid")]
    return cols, series


def robust_jitter(v: np.ndarray) -> float:
    d = np.diff(v)
    d = d[np.isfinite(d)]
    if d.size < 5:
        return math.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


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

    cols, series = load(args.csv)
    t = cols["t"]
    fps = 1 / np.median(np.diff(t)) if len(t) > 2 else 30.0
    n = len(t)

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

    lines = [f"{args.csv.name}: {n} frames, {n / fps:.1f} s at {fps:.1f} fps; "
             f"distances scaled to {series[0]}'s median {ref_med:.2f} m",
             f"{len(segs)} still segment(s): " + ", ".join(
                 f"{t[a]:.1f}-{t[b - 1]:.1f}s @ {np.nanmedian(consensus[a:b]):.2f} m" for a, b in segs), ""]
    hdr = f"{'series:metric':<24}{'det%':>6}{'ms':>7}{'jitter':>10}{'jit%':>7}{'still std':>11}{'std%':>7}{'p2p':>9}{'spikes':>8}"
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
        std = np.mean(stds) if stds else math.nan
        rows.append((np.mean(rels) if rels else jit / ref_med * 100, l))
        lines.append(f"{l:<24}{det[s]:6.1f}{ms[s]:7.1f}{jit * 100:8.2f}cm{jit / ref_med * 100:6.2f}%"
                     f"{std * 100:9.2f}cm{(np.mean(rels) if rels else math.nan):6.2f}%"
                     f"{(np.mean(p2ps) * 100 if p2ps else math.nan):7.1f}cm{spikes:8d}")
    lines += ["", "Steadiest (still std%, else jitter%): " + ", ".join(l for _, l in sorted(rows)[:3])]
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
