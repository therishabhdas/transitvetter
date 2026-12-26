import numpy as np
import pandas as pd
import lightkurve as lk
import matplotlib.pyplot as plt

KIC = 6922244

df = pd.read_csv("data/tce.csv")
rows = df[df.kepid == KIC].sort_values("tce_plnt_num")
t = rows.iloc[0]

lc = lk.search_lightcurve(f"KIC {KIC}", author="Kepler",
                          cadence="long").download_all().stitch().remove_nans()

# hide the transit so detrending doesn't flatten it
mask = lc.create_transit_mask(period=t.tce_period,
                              transit_time=t.tce_time0bk,
                              duration=t.tce_duration / 24)
flat = lc.flatten(window_length=401, mask=mask)

folded = flat.fold(period=t.tce_period, epoch_time=t.tce_time0bk)
folded.scatter(s=1)
plt.title(f"KIC {KIC}: {t.av_training_set}")
plt.savefig("results/first_transit.png", dpi=150)