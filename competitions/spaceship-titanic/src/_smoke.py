import faulthandler, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
faulthandler.enable(file=open(ROOT/"models"/"fault.log","w"), all_threads=True)
try:
    print("1 import", flush=True)
    import pandas as pd
    from catboost import CatBoostClassifier, Pool
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score
    from src.features import engineer
    print("2 load", flush=True)
    tr=pd.read_csv(ROOT/"data"/"train.csv"); te=pd.read_csv(ROOT/"data"/"test.csv")
    X,Xt,y=engineer(tr,te)
    print("3 shape", X.shape, flush=True)
    cats=[c for c in ["HomePlanet","Destination","Deck","Side","CabinSector","AgeBin","HomeDest","DeckSide"] if c in X.columns]
    tr_i,va_i=next(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y))
    print("4 fit", flush=True)
    m=CatBoostClassifier(iterations=400, learning_rate=0.05, depth=6, random_seed=42, verbose=50, allow_writing_files=False, task_type="CPU", thread_count=2, early_stopping_rounds=50, eval_metric="Accuracy")
    m.fit(Pool(X.iloc[tr_i], y.iloc[tr_i], cat_features=cats), eval_set=Pool(X.iloc[va_i], y.iloc[va_i], cat_features=cats), use_best_model=True)
    p=m.predict_proba(X.iloc[va_i])[:,1]
    acc=accuracy_score(y.iloc[va_i], (p>=0.5).astype(int))
    print("5 acc", acc, flush=True)
    (ROOT/"models"/"smoke_ok.txt").write_text(str(acc))
except Exception:
    traceback.print_exc()
    (ROOT/"models"/"smoke_err.txt").write_text(traceback.format_exc())
