"""Submit the completed Sub 8 notebook to the Novartis competition."""
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

res = api.competition_submit_code(
    file_name="submission.csv",
    message=(
        "Sub8: Sub7 registry head + linear/kernel trial head; "
        "local 5x6 CV registry 0.6664 / trial 0.6659"
    ),
    competition="novartis-breastcancer",
    kernel="akhilchintu987/novartis-bc-v8-linear-trial-head",
    kernel_version=1,
)
print("SUBMIT:", res.to_dict() if hasattr(res, "to_dict") else res)
