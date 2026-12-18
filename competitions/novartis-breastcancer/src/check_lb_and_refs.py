import os, zipfile
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer\reports"
api = KaggleApi()
api.authenticate()

api.competition_leaderboard_download("novartis-breastcancer", path=BASE, quiet=True)
zp = os.path.join(BASE, "novartis-breastcancer.zip")
with zipfile.ZipFile(zp) as z:
    fn = [n for n in z.namelist() if n.endswith(".csv")][0]
    df = pd.read_csv(z.open(fn))
print("Total teams:", len(df))
print("Score counts:\n", df["Score"].value_counts().sort_index(ascending=False).head(8).to_string())
me = df[df["TeamName"].str.contains("akhil", case=False, na=False)]
print("ME:\n", me[["Rank", "TeamName", "Score", "SubmissionCount"]].to_string(index=False))
print("Top 5:\n", df.head(5)[["Rank", "TeamName", "Score", "SubmissionCount"]].to_string(index=False))
print("0.71 count:", len(df[df["Score"] >= 0.71]), ">=0.70 count:", len(df[df["Score"] >= 0.70]))

for i, ref in enumerate([
    "kalidenaiarys/novartis-lb-0-71-clinical-cox-domain-ranks",
    "helloromiro/day-99-ranking-breast-cancer-progression",
], 1):
    d = os.path.join(BASE, f"tmp_ref{i}")
    os.makedirs(d, exist_ok=True)
    api.kernels_pull(ref, path=d)
    print(f"Pulled {ref} -> {os.listdir(d)}")
