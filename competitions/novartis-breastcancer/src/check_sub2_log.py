import os
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
st = api.kernels_status("akhilchintu987/novartis-bc-v2-twohead-aft-trees-ensemble")
print("STATUS:", vars(st) if hasattr(st, "__dict__") else st)
print("failure_message:", getattr(st, "failure_message", None))
out = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer\reports\tmp_sub2_log"
os.makedirs(out, exist_ok=True)
try:
    api.kernels_output("akhilchintu987/novartis-bc-v2-twohead-aft-trees-ensemble", path=out)
    print("Files:", os.listdir(out))
    for fn in os.listdir(out):
        if fn.endswith(".log"):
            txt = open(os.path.join(out, fn), encoding="utf-8", errors="ignore").read()
            print(f"=== {fn} (last 3000 chars) ===\n", txt[-3000:])
except Exception as e:
    print("output err:", e)
