# transitvetter

A 1D convolutional neural network that vets transit signals in NASA Kepler data: is this repeating dip a planet candidate, or something imitating one?

**Status:** work in progress. The data pipeline, baselines and CNN are written. No reportable results yet.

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

To be added: logistic regression, random forest and CNN compared by PR-AUC and ROC-AUC on unseen stars.

## Planned

- Inputs for odd/even transit depth and secondary eclipses, to catch eclipsing binaries
- Injection-recovery tests to find the smallest planets the model can detect
- A small web demo

## Limitations

Labels mark planet _candidates_, not confirmed planets. The current training sample is a small subset of the data.

## Credits

The two-view design follows [Shallue & Vanderburg (2018)](https://arxiv.org/abs/1712.05044). Data comes from the NASA Exoplanet Archive and MAST.
