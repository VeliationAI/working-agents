"""Exp 23: test Exp 22 trajectory features inside the full Sub 5 two-head ensemble.

Variants (selected with NBC_VARIANT):
  base       : unchanged Sub 5 ensemble
  greedy     : + 5 greedy Exp 22 features, standard V5 scaling
  greedy_obs : + 5 greedy Exp 22 features, low-coverage ECG deltas scaled by observed-only std
  hc         : + 2 high-coverage Exp 22 features (pulse pressure mean, late QS1 score 1)
  ecg2_obs   : + RR and HR late-vs-baseline ECG deltas, scaled by observed-only std

All preprocessing statistics are fit on the training portion of each fold.
CV scheme defaults to the Sub 5 notebook scheme (5x6); override with NBC_N_SPLITS / NBC_N_REPEATS.
"""
import os
import sys

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_NB = os.path.join(BASE, "notebooks", "sub5", "novartis_sub5.py")

GREEDY = [
    "e22_ecg_rr_delta_late_bsl",
    "e22_vs_pp_mean",
    "e22_qs_score1_late",
    "e22_ecg_hr_delta_late_bsl",
    "e22_ecg_qtcf_delta_late_bsl",
]
HC = ["e22_vs_pp_mean", "e22_qs_score1_late"]
ECG2 = ["e22_ecg_rr_delta_late_bsl", "e22_ecg_hr_delta_late_bsl"]
LOW_COV = ["e22_ecg_rr_delta_late_bsl", "e22_ecg_hr_delta_late_bsl", "e22_ecg_qtcf_delta_late_bsl"]

VARIANTS = {
    "base": ([], False),
    "greedy": (GREEDY, False),
    "greedy_obs": (GREEDY, True),
    "hc": (HC, False),
    "ecg2_obs": (ECG2, True),
}


def build_source(variant: str) -> str:
    extra, obs_scale = VARIANTS[variant]
    code = open(SRC_NB, encoding="utf-8").read()

    code = code.replace(
        "import os\nimport glob\n",
        "import os\nimport glob\nimport sys\n"
        f"sys.path.insert(0, {os.path.join(BASE, 'src')!r})\n"
        "from exp22_eda_fe_test import build_exp22_candidates\n"
        "from features_v4 import add_v4_features\n",
        1,
    )

    old_feat = (
        '    feat_tr = add_v5_features(feat_tr, main_tr, data_dir, "train")\n'
        '    feat_te = add_v5_features(feat_te, main_te, data_dir, "test")\n'
    )
    new_feat = old_feat + (
        '    _c22_tr, _ = build_exp22_candidates((lambda _g: _g.loc[:, ~_g.columns.duplicated(keep="last")])(add_v4_features(feat_tr.copy(), main_tr, data_dir, "train")), main_tr, data_dir, "train")\n'
        '    _c22_te, _ = build_exp22_candidates((lambda _g: _g.loc[:, ~_g.columns.duplicated(keep="last")])(add_v4_features(feat_te.copy(), main_te, data_dir, "test")), main_te, data_dir, "test")\n'
        f"    for _c in {extra!r}:\n"
        "        feat_tr[_c] = _c22_tr[_c].to_numpy(float)\n"
        "        feat_te[_c] = _c22_te[_c].to_numpy(float)\n"
    )
    assert old_feat in code
    code = code.replace(old_feat, new_feat, 1)

    for name in ("fs_n", "fs_t", "fs_comp"):
        marker = f"    fs_r = uniq(fs_n + cnt_cols + v3_med)\n" if name == "fs_n" else None
    anchor = "    fs_r = uniq(fs_n + cnt_cols + v3_med)\n"
    assert anchor in code
    code = code.replace(
        anchor,
        f"    fs_n = uniq(fs_n + {extra!r})\n" + anchor + f"    fs_r = uniq(fs_r + {extra!r})\n",
        1,
    )
    for anchor in (
        "    fs_t = uniq(fs_n + vs_d)\n",
    ):
        assert anchor in code
    comp_anchor = '        "v4_wt_ontx_pct", "v4_wt_slope30", "v4_ecg_rr_mean_dd",\n    ])\n'
    assert comp_anchor in code
    code = code.replace(comp_anchor, comp_anchor + f"    fs_comp = uniq(fs_comp + {extra!r})\n    fs_t = uniq(fs_t + {extra!r})\n", 1)

    if obs_scale:
        old_sd = "    sd = np.where(X_tr.std(axis=0) > 1e-8, X_tr.std(axis=0), 1.0)\n"
        assert old_sd in code
        new_sd = old_sd + (
            f"    _obs_cols = set({LOW_COV!r})\n"
            "    for _j, _c in enumerate(cols):\n"
            "        if _c in _obs_cols:\n"
            "            _raw = X_tr_df[_c].to_numpy(dtype=np.float64)\n"
            "            _obs = _raw[np.isfinite(_raw)]\n"
            "            if len(_obs) > 5:\n"
            "                if clip_q and clip_q > 0 and len(np.unique(X_tr[:, _j])) > 5:\n"
            "                    _lo, _hi = np.quantile(X_tr[:, _j], [clip_q, 1.0 - clip_q])\n"
            "                    _obs = np.clip(_obs, _lo, _hi)\n"
            "                _s = float(np.std(_obs))\n"
            "                if _s > 1e-8:\n"
            "                    _ratio = _s / sd[_j]\n"
            "                    X_tr[:, _j] = (X_tr[:, _j] - mu[_j]) / _s\n"
            "                    X_va[:, _j] = (X_va[:, _j] - mu[_j]) / _s\n"
            "                    X_te[:, _j] = (X_te[:, _j] - mu[_j]) / _s\n"
        )
        # The block above must run after standard scaling, so place it before z clipping.
        code = code.replace(old_sd, old_sd, 1)
        z_anchor = "    if z_clip is not None:\n        X_tr = np.clip(X_tr, -z_clip, z_clip)\n"
        assert z_anchor in code
        obs_block = (
            f"    _obs_cols = set({LOW_COV!r})\n"
            "    if scale == \"std\":\n"
            "        for _j, _c in enumerate(cols):\n"
            "            if _c in _obs_cols:\n"
            "                _raw = X_tr_df[_c].to_numpy(dtype=np.float64)\n"
            "                _obs = _raw[np.isfinite(_raw)]\n"
            "                if len(_obs) > 5:\n"
            "                    if clip_q and clip_q > 0:\n"
            "                        _lo, _hi = np.quantile(_obs, [clip_q, 1.0 - clip_q])\n"
            "                        _obs = np.clip(_obs, _lo, _hi)\n"
            "                    _s = float(np.std(_obs))\n"
            "                    if _s > 1e-8 and sd[_j] > 1e-8:\n"
            "                        _k = sd[_j] / _s\n"
            "                        X_tr[:, _j] *= _k\n"
            "                        X_va[:, _j] *= _k\n"
            "                        X_te[:, _j] *= _k\n"
        )
        code = code.replace(z_anchor, obs_block + z_anchor, 1)

    if os.environ.get("NBC_N_SPLITS"):
        code = code.replace("N_SPLITS = 6\n", f"N_SPLITS = {int(os.environ['NBC_N_SPLITS'])}\n", 1)
    if os.environ.get("NBC_N_REPEATS"):
        code = code.replace("N_REPEATS = 5\n", f"N_REPEATS = {int(os.environ['NBC_N_REPEATS'])}\n", 1)
    return code


def main():
    variant = os.environ.get("NBC_VARIANT", "base")
    code = build_source(variant)
    out_dir = os.path.join(BASE, "models", "exp23")
    os.makedirs(out_dir, exist_ok=True)
    gen = os.path.join(out_dir, f"gen_{variant}.py")
    with open(gen, "w", encoding="utf-8", newline="\n") as f:
        f.write(code)
    os.environ.setdefault("NBC_DATA", os.path.join(BASE, "data"))
    os.environ.setdefault("NBC_OUT", os.path.join(BASE, "submissions", f"exp23_{variant}_local.csv"))
    os.environ.setdefault("NBC_OOF_OUT", os.path.join(out_dir, f"oof_{variant}.npz"))
    ns = {"__name__": "__main__", "__file__": gen}
    exec(compile(code, gen, "exec"), ns)


if __name__ == "__main__":
    main()
