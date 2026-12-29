"""Plot the CNN's worst mistakes. Run from the repo root: python src/errors.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from baseline import split_of
from evaluate import cnn_scores, load_pool


def load_info():
    """Same file order as load_pool, so rows line up."""
    rows = []
    for path in sorted(Path("data/processed").glob("*.npz")):
        kepid = int(path.stem)
        if split_of(kepid) == "test":
            continue
        z = np.load(path)
        rows += [dict(kepid=kepid, planet=int(n), label=str(l))
                 for n, l in zip(z["plnt_num"], z["label"])]
    return pd.DataFrame(rows)


def plot(rows, X, title, path):
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 2.2 * len(rows)),
                             squeeze=False)
    for (ax_g, ax_l), (i, r) in zip(axes, rows.iterrows()):
        ax_g.plot(X[i, :2001], lw=0.6)
        ax_l.plot(X[i, 2001:], lw=1)
        ax_g.set_title(f"KIC {r.kepid} #{r.planet}: {r.label}, score {r.score:.2f}")
        ax_l.set_title("zoom on dip")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    X, y, star = load_pool()
    info = load_info()
    info["score"] = np.nan
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(folds.split(X, y, star), 1):
        print(f"training fold {fold} of 5...", flush=True)
        info.loc[va, "score"] = cnn_scores(X[tr], y[tr], star[tr], X[va], seed=fold)

    Path("results").mkdir(exist_ok=True)
    info.to_csv("results/predictions.csv", index=False)

    alarms = info[(info.label != "PC") & (info.score >= 0.5)]
    missed = info[(info.label == "PC") & (info.score < 0.5)]
    print(f"false alarms: {len(alarms)}  {alarms.label.value_counts().to_dict()}")
    print(f"missed planets: {len(missed)} of {(info.label == 'PC').sum()}")
    if len(alarms):
        plot(alarms.nlargest(8, "score"), X, "Worst false alarms",
             "results/false_alarms.png")
    if len(missed):
        plot(missed.nsmallest(8, "score"), X, "Worst missed planets",
             "results/missed_planets.png")


if __name__ == "__main__":
    main()