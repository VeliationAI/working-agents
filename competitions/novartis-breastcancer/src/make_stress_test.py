"""Build a clean synthetic 920-row hidden-test stress test simulating STUDYTYPE=1 & 2 shift & edge cases."""
import os
import shutil
import numpy as np
import pandas as pd


def make_stress_dir(src_data_dir, dst_dir):
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(os.path.join(dst_dir, "test"), exist_ok=True)
    # Symlink/copy train
    shutil.copy2(os.path.join(src_data_dir, "train.csv"), os.path.join(dst_dir, "train.csv"))
    shutil.copytree(os.path.join(src_data_dir, "train"), os.path.join(dst_dir, "train"))

    rng = np.random.default_rng(123)
    tr = pd.read_csv(os.path.join(src_data_dir, "train.csv"))
    feat_cols = [c for c in tr.columns if c not in ("PROGRESS", "PROGRESSDAY")]
    idx = rng.choice(len(tr), size=920, replace=True)
    te = tr.iloc[idx][feat_cols].reset_index(drop=True).copy()
    te["USUBJID"] = [f"{i:016x}" for i in range(920)]
    old_ids = tr.iloc[idx]["USUBJID"].values

    # First 346 = STUDYTYPE=1 (interventional trial shift!)
    te["STUDYTYPE"] = 2
    te.loc[:345, "STUDYTYPE"] = 1
    # Activate all-zero-in-train alias cols on S1
    te.loc[:345, "THERAPY5"] = rng.integers(0, 2, size=346)
    cmatc_cols = [c for c in te.columns if c.startswith("CMATC_")]
    te.loc[:345, cmatc_cols] = 0
    for c in ["CMATC_2", "CMATC_3", "CMATC_4"]:
        if c in te.columns:
            te.loc[:345, c] = rng.integers(0, 3, size=346)
    # Inject edge cases: STAGEINIT=0, HISTGRAD=99, NaNs
    te.loc[0, "STAGEINIT"] = 0
    te.loc[1, "HISTGRAD"] = 99
    te.loc[2, "STAGEINITDAY"] = np.nan
    te.loc[3, "AGEGROUP"] = np.nan
    te.loc[4, ["RECSTATUS1", "RECSTATUS2", "RECSTATUS3", "HISTGRAD", "STAGEBSL"]] = np.nan
    te.to_csv(os.path.join(dst_dir, "test.csv"), index=False)

    sub = pd.DataFrame({"USUBJID": te["USUBJID"], "prediction": 0.0})
    sub.to_csv(os.path.join(dst_dir, "sample_submission.csv"), index=False)

    # Copy subset of sub-tables remapped to new USUBJIDs, injecting S1 ECG QRS/PR=NaN & unseen codes
    id_map = pd.DataFrame({"old_id": old_ids[:200], "new_id": te["USUBJID"].values[:200]})
    for tbl in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]:
        df = pd.read_csv(os.path.join(src_data_dir, "train", f"{tbl}.csv"))
        m = df.merge(id_map, left_on="USUBJID", right_on="old_id", how="inner")
        m["USUBJID"] = m["new_id"]
        m = m.drop(columns=["old_id", "new_id"])
        if tbl == "ECG":
            s1_ids = set(te.loc[:345, "USUBJID"])
            is_s1 = m["USUBJID"].isin(s1_ids)
            m.loc[is_s1, ["QRSINTERV", "PRINTERV"]] = np.nan
            if len(m) > 0:
                m.iloc[0, m.columns.get_loc("QTCFTIME")] = 999.9
        if tbl == "PriorMED" and len(m) > 0:
            m.iloc[0, m.columns.get_loc("PTMEDNAM")] = 6  # unseen drug class!
        if tbl == "PriorRAD" and len(m) > 0:
            m.iloc[0, m.columns.get_loc("RADIOLOC")] = 5  # unseen Abdomen!
        m.to_csv(os.path.join(dst_dir, "test", f"{tbl}.csv"), index=False)
    print(f"Created 920-row stress test at {dst_dir}")


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(__file__), "..")
    make_stress_dir(os.path.join(base, "data"), os.path.join(base, "models", "stress_920"))
