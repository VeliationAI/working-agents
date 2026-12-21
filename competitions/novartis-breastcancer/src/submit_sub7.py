"""Submit the completed Sub 7 notebook to the Novartis competition."""
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

KERNEL = "akhilchintu987/novartis-bc-v7-trajectory-features"
MESSAGE = (
    "Sub7: Sub5 two-head 5x6 rank_z ensemble + 5 trajectory features "
    "(ECG RR/HR/QTcF late-vs-baseline, pulse pressure mean, late QS1 score 1); "
    "local 5x6 CV registry 0.6664 / trial 0.6600"
)

last_err = None
for version in (1, 2, 3):
    try:
        res = api.competition_submit_code(
            file_name="submission.csv",
            message=MESSAGE,
            competition="novartis-breastcancer",
            kernel=KERNEL,
            kernel_version=version,
        )
        print("SUBMIT_OK version", version)
        print(res.to_dict() if hasattr(res, "to_dict") else vars(res) if hasattr(res, "__dict__") else res)
        last_err = None
        break
    except Exception as e:
        last_err = e
        print("SUBMIT_FAIL version", version, type(e).__name__, e)

if last_err is not None:
    raise SystemExit(1)
