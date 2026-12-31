"""Build odd, even and secondary views from the saved light curves.

Run from the repo root: python src/extra_views.py
"""
from pathlib import Path

import lightkurve as lk
import numpy as np
import pandas as pd

from preprocess import binned_median

OUT = Path("data/extra")


def view(phase, flux, centre, duration, period):
    """Zoomed view around `centre`. Keeps real depth; it is scaled later."""
    d = (phase - centre + period / 2) % period - period / 2
    order = np.argsort(d)
    half = min(4 * duration, period / 2)
    centres = np.linspace(-half, half, 201)
    try:
        return binned_median(d[order], flux[order], centres, 0.16 * duration)
    except ValueError:  # no points at all
        return np.zeros(201)


def three_views(time, flux, period, t0, duration):
    flux = flux - np.median(flux)
    phase = (time - t0 + period / 2) % period - period / 2
    odd = np.round((time - t0) / period).astype(int) % 2 == 1
    main = view(phase, flux, 0, duration, period)
    scale = abs(main.min()) or 1.0  # one shared scale keeps depths comparable

    # secondary eclipse: the deepest dip away from the main one
    away = np.abs(phase) > 1.5 * duration
    order = np.argsort(phase[away])
    p, f = phase[away][order], flux[away][order]
    total = np.concatenate([[0], np.cumsum(f)])
    centres = np.arange(-period / 2, period / 2, duration / 4)
    centres = centres[np.abs(centres) > 2 * duration]
    lo = np.searchsorted(p, centres - duration / 2)
    hi = np.searchsorted(p, centres + duration / 2)
    if len(centres) and (hi > lo).any():
        mean = np.where(hi > lo, (total[hi] - total[lo]) / np.maximum(hi - lo, 1), np.inf)
        second = view(p, f, centres[np.argmin(mean)], duration, period)
    else:
        second = np.zeros(201)

    views = [view(phase[odd], flux[odd], 0, duration, period),
             view(phase[~odd], flux[~odd], 0, duration, period), second]
    return np.clip(np.stack(views) / scale, -3, 3).astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("data/tce.csv")
    paths = sorted(Path("data/processed").glob("*.npz"))
    for i, path in enumerate(paths, 1):
        kepid = int(path.stem)
        rows = df[df.kepid == kepid]
        z = np.load(Path("data/lightcurves") / path.name)
        lc = lk.LightCurve(time=z["time"], flux=z["flux"].astype(float))
        mask = np.zeros(len(lc), dtype=bool)
        for r in rows.itertuples():
            mask |= lc.create_transit_mask(period=r.tce_period,
                                           transit_time=r.tce_time0bk,
                                           duration=r.tce_duration / 24)
        flat = lc.flatten(window_length=401, mask=mask)
        time = np.asarray(flat.time.value, dtype=float)
        flux = np.asarray(flat.flux.value, dtype=float)
        ok = np.isfinite(flux)

        views = []
        for n in np.load(path)["plnt_num"]:  # same order as the processed file
            r = rows[rows.tce_plnt_num == n].iloc[0]
            views.append(three_views(time[ok], flux[ok], r.tce_period,
                                     r.tce_time0bk, r.tce_duration / 24))
        np.savez_compressed(OUT / path.name, views=np.stack(views))
        print(f"[{i}/{len(paths)}] KIC {kepid} done", flush=True)


if __name__ == "__main__":
    main()