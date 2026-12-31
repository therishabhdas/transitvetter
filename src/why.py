import pandas as pd

URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
       "select+kepid,koi_tce_plnt_num,koi_fpflag_nt,koi_fpflag_ss,"
       "koi_fpflag_co,koi_fpflag_ec+from+q1_q17_dr24_koi&format=csv")

koi = pd.read_csv(URL).rename(columns={"koi_tce_plnt_num": "planet"})
df = pd.read_csv("results/predictions.csv").merge(koi, on=["kepid", "planet"], how="left")
flags = [c for c in df.columns if c.startswith("koi_fpflag")]

fa = df[(df.label == "AFP") & (df.score >= 0.5)]
print("AFP false alarms:", len(fa), "| no KOI entry:", fa[flags[0]].isna().sum())
print(fa[flags].sum())
print(df[df.kepid == 5565486][["planet", "label", "score"] + flags])