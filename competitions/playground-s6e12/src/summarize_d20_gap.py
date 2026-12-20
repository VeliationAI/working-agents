"""Print key D20 gap-analysis numbers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "models" / "analyze_d20_gap.json").read_text(encoding="utf-8"))

print("runtime", round(d["runtime_s"], 1))
print("p4", d["part4_v35"])
print("ridge", {k: d["generator_ridge"][k] for k in ("auc", "delta", "folds_won")})
print("dgp", {k: d["dgp"][k] for k in ("solo_auc", "nested_auc", "nested_delta", "folds_won", "nested_w")})
print("denpu fold", d["denpugovkin_fold_match"])
print("--- denpu ---")
for r in d["denpugovkin_members"]:
    print(
        f"{r['model']:16s} solo={r['solo_auc']:.6f} nested={r.get('nested_auc', float('nan')):.6f} "
        f"d={r.get('nested_delta', float('nan')):+.6f} wins={r.get('folds_won')} "
        f"w={r.get('nested_w')} all={r['beats_p4_all_folds']} folds={['%.6f' % x for x in r['fold_auc']]}"
    )
print("aman fold", d["amanatar_fold_match"])
print("best solo", d["amanatar_best_solo"]["model"], d["amanatar_best_solo"]["solo_auc"], d["amanatar_best_solo"]["fold_auc"])
print("nonmeta stack", d["amanatar_nonmeta_nested_stack"])
v = d["v20"]
print("v20 solo", v["solo_auc"], "folds", v["fold_auc"], "nested", v["nested_auc"], "w", v["nested_w"], "wins", v["folds_won"])
print("v20 vs nonmeta", v["spearman_vs_nonmeta_stack"], "corr p4", v["spearman_vs_p4"])
print("v20 nested fold rows", v.get("fold_rows"))
print("audit", d["audit_best"])
print("v20_vs_audit", {k: d["v20_vs_audit"][k] for k in d["v20_vs_audit"] if k != "fold_rows"})
print("davut_vs_audit", {k: d["davut_vs_audit"][k] for k in d["davut_vs_audit"] if k != "fold_rows"})
print("davut_vs_v20", {k: d["davut_vs_v20"][k] for k in d["davut_vs_v20"] if k != "fold_rows"})
print("midband", d["midband"])
print("--- aman meta ---")
for r in d["amanatar_members"]:
    if r["family"] == "meta_stack":
        print(
            f"{r['model']:12s} solo={r['solo_auc']:.6f} claimed={r['claimed_auc']:.6f} "
            f"nested={r.get('nested_auc')} d={r.get('nested_delta')} wins={r.get('folds_won')} "
            f"w={r.get('nested_w')} all={r['beats_p4_all_folds']} corr={r['spearman_vs_p4']:.5f} "
            f"folds={['%.6f' % x for x in r['fold_auc']]}"
        )
