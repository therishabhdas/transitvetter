# transitvetter

A 1D convolutional neural network that vets transit signals in NASA Kepler data: is this repeating dip a planet candidate, or something imitating one?

**Status:** work in progress. The CNN beats both baselines in cross-validation on a subset of the data (see Results). Test stars have not been evaluated yet.

## The problem

When a planet passes in front of its star, the star dims slightly. Other things also cause dips, such as two stars eclipsing each other, or instrument noise. Kepler found far more repeating dips than are comfortable to check by hand.

## How it works

1. Download the Kepler DR24 table of detected signals and its labels.
2. Download each star’s light curve (brightness over time).
3. Hide the known transits and remove slow brightness changes.
4. Fold the curve on the orbital period, so repeated dips stack up.
5. Make two views: the whole orbit (2001 points) and a zoom on the dip (201 points).
6. A two-branch 1D CNN scores each signal as planet candidate or not.

Data is split by star, so the same star never appears in both training and testing.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir data results             # PowerShell: mkdir data, results
python src/get_table.py
python src/preprocess.py --per-class 100
python src/baseline.py
python src/train_cnn.py
```

## Results

5-fold cross-validation, split by star, on 425 signals from 271 Kepler stars (131 planet candidates). Test stars are held out. This is a subset of DR24, so results on the full data may differ.

| Model               | PR-AUC (mean ± std) | ROC-AUC (mean ± std) |
| ------------------- | ------------------- | -------------------- |
| Logistic regression | 0.81 ± 0.10         | 0.90 ± 0.04          |
| Random forest       | 0.85 ± 0.06         | 0.91 ± 0.04          |
| CNN                 | 0.92 ± 0.06         | 0.95 ± 0.04          |

## Planned

- Inputs for odd/even transit depth and secondary eclipses, to catch eclipsing binaries
- Injection-recovery tests to find the smallest planets the model can detect
- A small web demo

## Error analysis

In cross-validation, at a 0.5 threshold, the CNN found 111 of 131 planet candidates. It wrongly accepted 25 of 185 astrophysical false positives and 6 of 109 non-transit signals.

Of the 19 accepted false positives with a KOI entry, 9 are flagged for stellar eclipses, 7 for centroid offset, 6 for contamination and 1 as not transit-like (flags can overlap).

## Experiment: odd/even and secondary eclipse views

I added these inputs to catch eclipsing binaries. A first single-seed run looked better, but across 3 more seeds (15 paired folds) the new model won only 6. Mean PR-AUC was 0.890, against 0.901 for the original, so the original model is kept.

## Limitations

Labels mark planet _candidates_, not confirmed planets. The current training sample is a small subset of the data.

## Credits

The two-view design follows [Shallue & Vanderburg (2018)](https://arxiv.org/abs/1712.05044). Data comes from the NASA Exoplanet Archive and MAST.
