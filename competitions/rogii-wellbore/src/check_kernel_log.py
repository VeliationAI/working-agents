from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

out = Path(r"C:\Users\akhil\AppData\Local\rogii_data\kaggle_out")
out.mkdir(parents=True, exist_ok=True)
api = KaggleApi()
api.authenticate()
api.kernels_output("akhilchintu987/rogii-wellbore-eda-v1-inference", path=str(out))
for p in sorted(out.iterdir()):
    print(f"=== {p.name} ({p.stat().st_size} bytes) ===")
    if p.suffix in (".log", ".txt", ".json"):
        txt = p.read_text(errors="replace")
        print(txt[-4000:])
