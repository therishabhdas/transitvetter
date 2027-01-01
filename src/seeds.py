"""Repeat both CNNs with several seeds on the same folds. Run: python src/seeds.py

Saves after every fold, so it is safe to stop and rerun.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from compare import train_and_score
from errors import load_info
from evaluate import cnn_scores, load_pool

OUT = Path("results/seeds.csv")


def main():
    X, y, star = load_pool()
    extra = np.vstack([np.load(Path("data/extra") / f"{k}.npz")["views"]
                       for k in load_info().kepid.unique()])
    Xx = np.hstack([X, extra.reshape(len(extra), -1)]).astype(np.float32)

    rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
    done = {(r["repeat"], r["fold"]) for r in rows}
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                 .split(X, y, star))
    for repeat in [1, 2, 3]:
        for fold, (tr, va) in enumerate(folds, 1):
            if (repeat, fold) in done:
                continue
            seed = 100 * repeat + fold
            runs = {"before": cnn_scores(X[tr], y[tr], star[tr], X[va], seed),
                    "after": train_and_score(Xx[tr], y[tr], star[tr], Xx[va], seed)}
            row = {"repeat": repeat, "fold": fold}
            for name, p in runs.items():
                yes = p >= 0.5
                row[f"{name}_pr_auc"] = average_precision_score(y[va], p)
                row[f"{name}_false_alarms"] = int((yes & (y[va] == 0)).sum())
                row[f"{name}_found"] = int((yes & (y[va] == 1)).sum())
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"repeat {repeat} fold {fold}: before {row['before_pr_auc']:.3f}, "
                  f"after {row['after_pr_auc']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    totals = df.groupby("repeat").sum(numeric_only=True)
    means = df.groupby("repeat").mean(numeric_only=True)
    for name in ["before", "after"]:
        print(f"{name}: PR-AUC {means[f'{name}_pr_auc'].mean():.3f}, "
              f"found {totals[f'{name}_found'].mean():.1f}, "
              f"false alarms {totals[f'{name}_false_alarms'].mean():.1f}")
    wins = (df.after_pr_auc > df.before_pr_auc).sum()
    print(f"new views scored higher in {wins} of {len(df)} folds")


if __name__ == "__main__":
    main()