"""Turn Kepler light curves into global and local views, one .npz file per star.

Run from the repo root:  python src/preprocess.py --per-class 100
Safe to stop and rerun: finished stars are skipped.
"""
import argparse
import multiprocessing as mp
import shutil
from pathlib import Path

import lightkurve as lk
import numpy as np
import pandas as pd

OUT = Path("data/processed")
FITS = Path("data/fits")


def pick_stars(df, per_class):
    stars = {11442793}  # Kepler-90
    for label in ["PC", "AFP", "NTP"]:
        ids = pd.Series(df[df.av_training_set == label].kepid.unique())
        stars.update(ids.sample(min(per_class, len(ids)), random_state=42))
    return sorted(int(s) for s in stars)


def binned_median(x, y, centers, width):
    """Median of y around each center. x must be sorted."""
    lo = np.searchsorted(x, centers - width / 2)
    hi = np.searchsorted(x, centers + width / 2)
    out = np.array([np.median(y[a:b]) if b > a else np.nan for a, b in zip(lo, hi)])
    good = ~np.isnan(out)
    return np.interp(centers, centers[good], out[good])


def normalise(v):
    """Baseline at 0, deepest point at -1."""
    v = v - np.median(v)
    depth = abs(v.min())
    return (v / depth if depth > 0 else v).astype(np.float32)


def make_views(time, flux, period, t0, duration):
    """period, t0 and duration are all in days."""
    phase = (time - t0 + period / 2) % period - period / 2
    order = np.argsort(phase)
    phase, flux = phase[order], flux[order]
    g = binned_median(phase, flux, np.linspace(-period / 2, period / 2, 2001),
                      period / 2001)
    half = min(4 * duration, period / 2)
    l = binned_median(phase, flux, np.linspace(-half, half, 201), 0.16 * duration)
    return normalise(g), normalise(l)


def process_star(kepid, rows):
    search = lk.search_lightcurve(f"KIC {kepid}", author="Kepler", cadence="long")
    lc = search.download_all(download_dir=str(FITS)).stitch().remove_nans()

    # hide every detected signal on this star before detrending
    mask = np.zeros(len(lc), dtype=bool)
    for r in rows.itertuples():
        mask |= lc.create_transit_mask(period=r.tce_period,
                                       transit_time=r.tce_time0bk,
                                       duration=r.tce_duration / 24)
    flat = lc.flatten(window_length=401, mask=mask)
    time = np.asarray(flat.time.value, dtype=float)
    flux = np.asarray(flat.flux.value, dtype=float)
    ok = np.isfinite(flux)

    labelled = rows[rows.av_training_set.isin(["PC", "AFP", "NTP"])]
    views = [make_views(time[ok], flux[ok], r.tce_period, r.tce_time0bk,
                        r.tce_duration / 24) for r in labelled.itertuples()]
    np.savez_compressed(
        OUT / f"{kepid}.tmp.npz",
        global_view=np.stack([v[0] for v in views]),
        local_view=np.stack([v[1] for v in views]),
        label=labelled.av_training_set.to_numpy().astype(str),
        plnt_num=labelled.tce_plnt_num.to_numpy(),
    )
    (OUT / f"{kepid}.tmp.npz").replace(OUT / f"{kepid}.npz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("data/tce.csv")
    stars = pick_stars(df, args.per_class)

    for i, kepid in enumerate(stars, 1):
        if (OUT / f"{kepid}.npz").exists():
            continue
        print(f"[{i}/{len(stars)}] KIC {kepid} downloading...", flush=True)
        # a separate process, so a hung download can be killed
        job = mp.Process(target=process_star, args=(kepid, df[df.kepid == kepid]))
        job.start()
        job.join(args.timeout)
        if job.is_alive():
            job.terminate()
            job.join()
            status = "TIMED OUT"
        else:
            status = "done" if job.exitcode == 0 else "FAILED"
        print(f"[{i}/{len(stars)}] KIC {kepid} {status}", flush=True)
        shutil.rmtree(FITS, ignore_errors=True)  # save disk space


if __name__ == "__main__":
    main()