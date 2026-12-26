import pandas as pd

URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
       "query=select+*+from+q1_q17_dr24_tce&format=csv")

df = pd.read_csv(URL)
df.to_csv("data/tce.csv", index=False)
print(len(df))
print(df["av_training_set"].value_counts())