import json, os, shutil
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

res = api.competition_submit_code(
    file_name="submission.csv",
    message="Sub2: 27-model 5x5-fold Two-Head V3 (trial-safe nocnt + CB-AFT + IPCW-CB/ET/LR + DTHaz-CB + XGBCox + ETMart + ECG/VS experts + RCT-w AFT, rank blend)",
    competition="novartis-breastcancer",
    kernel="akhilchintu987/novartis-bc-v2-twohead-aft-trees-ensemble",
    kernel_version=2,
)
print("SUBMIT:", res.to_dict() if hasattr(res, "to_dict") else vars(res))

out = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer\reports\tmp_sub2_v2"
os.makedirs(out, exist_ok=True)
api.kernels_output("akhilchintu987/novartis-bc-v2-twohead-aft-trees-ensemble", path=out)
for fn in os.listdir(out):
    if fn.endswith(".log"):
        raw = open(os.path.join(out, fn), encoding="utf-8", errors="ignore").read()
        try:
            events = json.loads(raw)
            txt = "".join(e.get("data", "") for e in events if e.get("stream_name") == "stdout")
            print(txt[-4000:])
        except Exception:
            print(raw[-3000:])
shutil.rmtree(out, ignore_errors=True)
