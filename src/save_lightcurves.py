"""Download and keep the light curves of already processed stars.

Run from the repo root: python src/save_lightcurves.py  (safe to stop and rerun)
"""
import multiprocessing as mp
import shutil
from pathlib import Path

import lightkurve as lk
import numpy as np

OUT = Path("data/lightcurves")
FITS = Path("data/fits")


def save(kepid):
    search = lk.search_lightcurve(f"KIC {kepid}", author="Kepler", cadence="long")
    lc = search.download_all(download_dir=str(FITS)).stitch().remove_nans()
    tmp = OUT / f"{kepid}.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, time=np.asarray(lc.time.value, dtype=float),
                            flux=np.asarray(lc.flux.value, dtype=np.float32))
    tmp.replace(OUT / f"{kepid}.npz")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stars = sorted(int(p.stem) for p in Path("data/processed").glob("*.npz"))
    for i, kepid in enumerate(stars, 1):
        if (OUT / f"{kepid}.npz").exists():
            continue
        print(f"[{i}/{len(stars)}] KIC {kepid} downloading...", flush=True)
        job = mp.Process(target=save, args=(kepid,))
        job.start()
        job.join(600)
        if job.is_alive():
            job.terminate()
            job.join()
        ok = (OUT / f"{kepid}.npz").exists()
        print(f"[{i}/{len(stars)}] KIC {kepid} {'done' if ok else 'FAILED'}", flush=True)
        shutil.rmtree(FITS, ignore_errors=True)


if __name__ == "__main__":
    main()