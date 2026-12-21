"""Build the standalone Sub 7 notebook: Sub 5 two-head ensemble plus the five Exp 22 trajectory features."""
import ast
import json
import os
import re

import nbformat

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SLUG = "novartis-bc-v7-trajectory-features"


def extract_functions(path, names, rename):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    chunks = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            chunks.append(ast.get_source_segment(src, node))
    code = "\n\n\n".join(chunks)
    for old, new in rename.items():
        code = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", new, code)
    return code


def main():
    gen = open(os.path.join(BASE, "models", "exp23", "gen_greedy.py"), encoding="utf-8").read()
    # Remove experiment-only imports of local modules; helpers are inlined below.
    import_block = (
        "import sys\n"
        f"sys.path.insert(0, {os.path.join(BASE, 'src')!r})\n"
        "from exp22_eda_fe_test import build_exp22_candidates\n"
        "from features_v4 import add_v4_features\n"
    )
    assert import_block in gen
    gen = gen.replace(import_block, "", 1)

    v4 = extract_functions(
        os.path.join(BASE, "src", "features_v4.py"),
        {"_safe_read", "_dedup_same_day", "_slope30", "_twa_ecog", "_nanmean", "add_v4_features"},
        {"_safe_read": "_v4_safe_read", "_dedup_same_day": "_v4_dedup_same_day", "_slope30": "_v4_slope30",
         "_twa_ecog": "_v4_twa_ecog", "_nanmean": "_v4_nanmean"},
    )
    e22 = extract_functions(
        os.path.join(BASE, "src", "exp22_eda_fe_test.py"),
        {"_safe_read", "_dedup_median", "_bsl_late", "build_exp22_candidates"},
        {"_safe_read": "_e22_safe_read", "_dedup_median": "_e22_dedup_median", "_bsl_late": "_e22_bsl_late"},
    )
    helpers = "\n\n# ---- Exp 22 trajectory feature helpers (inlined for a standalone offline notebook) ----\n" + v4 + "\n\n\n" + e22 + "\n\n"
    marker = "\ndef main():\n"
    assert marker in gen
    gen = gen.replace(marker, helpers + marker, 1)
    gen = gen.replace(
        '"""Novartis - Breast Cancer Progression Prediction | SUB5 (novartis-bc-v5-twohead-bounded-tree)',
        '"""Novartis - Breast Cancer Progression Prediction | SUB7 (novartis-bc-v7-trajectory-features)\n'
        "Sub 5 two-head ensemble with five Exp 22 trajectory features: late-vs-baseline ECG RR, HR and QTcF\n"
        "changes, mean pulse pressure, and late QS1 score 1.",
        1,
    )
    gen = gen.replace("PRESET_NAME = 'sub5'", "PRESET_NAME = 'sub7'", 1)
    gen = gen.replace("| sub5 (novartis-bc-v5-twohead-bounded-tree)", f"| sub7 ({SLUG})", 1)
    assert "from exp22_eda_fe_test" not in gen and "from features_v4" not in gen
    compile(gen, "novartis_sub7.py", "exec")

    py_dir = os.path.join(BASE, "notebooks", "sub7")
    nb_dir = os.path.join(BASE, "notebooks", "sub7_nb")
    os.makedirs(py_dir, exist_ok=True)
    os.makedirs(nb_dir, exist_ok=True)
    with open(os.path.join(py_dir, "novartis_sub7.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(gen)

    md = (
        "# Novartis Breast Cancer — Sub 7 (V5 Two-Head Ensemble + Trajectory Features)\n\n"
        "Starts from the Sub 5 two-head ensemble (5x6-fold stratified CV bagging, within-STUDYTYPE rank_z blend) "
        "and adds five trajectory features selected in Exp 22:\n\n"
        "- `e22_ecg_rr_delta_late_bsl`, `e22_ecg_hr_delta_late_bsl`, `e22_ecg_qtcf_delta_late_bsl`: ECG change from Day <= 14 to Day >= 45\n"
        "- `e22_vs_pp_mean`: mean pulse pressure\n"
        "- `e22_qs_score1_late`: late QS1 score 1\n\n"
        "On the same 4x5 folds, the registry head moved from 0.6651 to 0.6677 and the trial head from 0.6584 to 0.6606. "
        "Mean leave-one-subgroup-out concordance moved from 0.6280 to 0.6312 (registry head) and from 0.6266 to 0.6298 (trial head). "
        "Offline, CPU only. This notebook has not been submitted to the competition."
    )
    nb = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_markdown_cell(md), nbformat.v4.new_code_cell(gen)],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
    )
    nbformat.write(nb, os.path.join(nb_dir, "novartis_sub7.ipynb"))
    meta = {
        "id": f"akhilchintu987/{SLUG}",
        "title": SLUG,
        "code_file": "novartis_sub7.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": [],
        "competition_sources": ["novartis-breastcancer"],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(os.path.join(nb_dir, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)
    print(f"Built Sub 7 notebook ({len(gen.splitlines())} lines)")


if __name__ == "__main__":
    main()
