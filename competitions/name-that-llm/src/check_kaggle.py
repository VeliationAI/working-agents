import os
import sys
import importlib.util
from importlib import metadata
from pathlib import Path
from datetime import datetime, timezone

base = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\name-that-llm")
print("=== DATA FILES ===", flush=True)
for p in sorted((base / "data").glob("*")):
    print(f"  {p.name}: {p.stat().st_size / (1024*1024):.2f} MB", flush=True)

print("\n=== PYTHON & PACKAGES ===", flush=True)
print(f"Python: {sys.version.split()[0]}, CPUs: {os.cpu_count()}", flush=True)
for pkg, dist in [
    ("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"),
    ("sklearn", "scikit-learn"), ("lightgbm", "lightgbm"), ("xgboost", "xgboost"),
    ("catboost", "catboost"), ("matplotlib", "matplotlib"), ("seaborn", "seaborn"),
    ("torch", "torch"), ("transformers", "transformers"), ("sentence_transformers", "sentence-transformers"),
    ("pyarrow", "pyarrow"), ("optuna", "optuna"), ("nltk", "nltk"), ("spacy", "spacy"),
]:
    if importlib.util.find_spec(pkg) is not None:
        try:
            ver = metadata.version(dist)
        except Exception:
            ver = "installed"
        print(f"  {pkg}: {ver}", flush=True)
    else:
        print(f"  {pkg}: NOT installed", flush=True)

print("\n=== KAGGLE API ===", flush=True)
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    comp = "name-that-llm"

    print("\n--- Competition Info ---", flush=True)
    comps_resp = api.competitions_list(search=comp)
    comps = getattr(comps_resp, "competitions", comps_resp) or []
    for c in comps:
        ref = str(getattr(c, "ref", ""))
        if ref.endswith(comp):
            print(f"  ref={ref} | title={c.title} | deadline={c.deadline} | metric={c.evaluation_metric} | maxDailySub={c.max_daily_submissions} | teamCount={c.team_count} | isKernelsOnly={c.is_kernels_submissions_only}", flush=True)

    print("\n--- My Submissions ---", flush=True)
    subs_resp = api.competition_submissions(comp)
    subs = getattr(subs_resp, "submissions", subs_resp) or []
    today_utc = datetime.now(timezone.utc).date()
    today_cnt = 0
    for s in subs[:15]:
        d = getattr(s, "date", None)
        d_str = str(d)
        if hasattr(d, "date") and d.date() == today_utc:
            today_cnt += 1
        elif isinstance(d, str) and d.startswith(str(today_utc)):
            today_cnt += 1
        print(f"  ref={s.ref} | date={d_str} | status={s.status} | pub={s.public_score} | priv={s.private_score} | file={s.file_name} | desc={s.description}", flush=True)
    print(f"Submissions today (UTC {today_utc}): {today_cnt}", flush=True)

    print("\n--- Top Leaderboard ---", flush=True)
    lb_resp = api.competition_leaderboard_view(comp)
    lb = getattr(lb_resp, "submissions", lb_resp) or []
    for i, row in enumerate(lb[:10], 1):
        print(f"  #{i} | {row.team_name} | {row.score} | {row.submission_date}", flush=True)
except Exception:
    import traceback
    traceback.print_exc()
