"""Baseline models on the processed views. Run from the repo root: python src/baseline.py"""
import hashlib
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def split_of(kepid):
    """A star always lands in the same split, even as more stars are downloaded."""
    if kepid == 11442793:  # Kepler-90 is held out
        return "test"
    bucket = int(hashlib.md5(str(kepid).encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def load(folder="data/processed"):
    data = {s: ([], []) for s in ["train", "val", "test"]}
    for path in sorted(Path(folder).glob("*.npz")):
        try:
            z = np.load(path)
            x = np.hstack([z["global_view"], z["local_view"]])
            y = (z["label"] == "PC").astype(int)
        except Exception:  # a file still being written
            continue
        X, Y = data[split_of(int(path.stem))]
        X.append(x)
        Y.append(y)
    return {s: (np.vstack(X), np.concatenate(Y)) for s, (X, Y) in data.items() if X}


def main():
    data = load()
    (Xtr, ytr), (Xv, yv) = data["train"], data["val"]
    print(f"train {len(ytr)} signals ({ytr.sum()} planets), "
          f"val {len(yv)} signals ({yv.sum()} planets)")
    print(f"a random guess would score PR-AUC about {yv.mean():.3f}")

    models = {
        "logistic regression": LogisticRegression(C=0.1, max_iter=5000),
        "random forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }
    for name, model in models.items():
        p = model.fit(Xtr, ytr).predict_proba(Xv)[:, 1]
        print(f"{name}: PR-AUC {average_precision_score(yv, p):.3f}, "
              f"ROC-AUC {roc_auc_score(yv, p):.3f}")


if __name__ == "__main__":
    main()