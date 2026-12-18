import os, zipfile
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer\reports"
api = KaggleApi()
api.authenticate()
for s in api.competition_submissions("novartis-breastcancer")[:5]:
    print(f"SUB {s.ref}: status={s.status} pub={s.public_score!r} priv={s.private_score!r} | {s.description[:80]}")

api.competition_leaderboard_download("novartis-breastcancer", path=BASE, quiet=True)
with zipfile.ZipFile(os.path.join(BASE, "novartis-breastcancer.zip")) as z:
    fn = [n for n in z.namelist() if n.endswith(".csv")][0]
    df = pd.read_csv(z.open(fn))
me = df[df["TeamName"].str.contains("akhil", case=False, na=False)]
print("Total teams:", len(df))
print("Score counts:\n", df["Score"].value_counts().sort_index(ascending=False).head(6).to_string())
print("ME:\n", me[["Rank", "TeamName", "Score", "SubmissionCount"]].to_string(index=False))
