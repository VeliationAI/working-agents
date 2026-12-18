import json, os, shutil
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

res = api.competition_submit_code(
    file_name="submission.csv",
    message="Sub3: 33-model 5x8-fold Two-Head V3 lin_peak + Compact 62/67-feat oncology view + ECG/VS experts + RCT-w AFT (rank_z blend)",
    competition="novartis-breastcancer",
    kernel="akhilchintu987/novartis-bc-v3-twohead-compact-ensemble",
    kernel_version=1,
)
print("SUBMIT:", res.to_dict() if hasattr(res, "to_dict") else vars(res))

out = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer\reports\tmp_sub3_v1"
os.makedirs(out, exist_ok=True)
api.kernels_output("akhilchintu987/novartis-bc-v3-twohead-compact-ensemble", path=out)
for fn in os.listdir(out):
    if fn.endswith(".log"):
        raw = open(os.path.join(out, fn), encoding="utf-8", errors="ignore").read()
        try:
            events = json.loads(raw)
            txt = "".join(e.get("data", "") for e in events if e.get("stream_name") == "stdout")
            print(txt[-4500:])
        except Exception:
            print(raw[-3000:])
shutil.rmtree(out, ignore_errors=True)
