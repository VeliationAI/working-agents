from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

kdir = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore\kaggle_kernel")
api = KaggleApi()
api.authenticate()
res = api.kernels_push(str(kdir))
print("Push result:", res)
