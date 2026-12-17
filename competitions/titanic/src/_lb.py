"""Print recent Titanic submissions."""

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
subs = api.competition_submissions("titanic")
for s in subs[:8]:
    score = getattr(s, "publicScore", None)
    if score in (None, ""):
        score = getattr(s, "public_score", None)
    print(getattr(s, "date", ""), score, getattr(s, "description", ""), getattr(s, "status", ""))
