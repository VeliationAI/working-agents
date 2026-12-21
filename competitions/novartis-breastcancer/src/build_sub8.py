"""Build the standalone Sub 8 notebook from the Sub 8 Python source."""
import json
import os

import nbformat

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SLUG = "novartis-bc-v8-linear-trial-head"


def main():
    src = os.path.join(BASE, "notebooks", "sub8", "novartis_sub8.py")
    gen = open(src, encoding="utf-8").read()
    compile(gen, "novartis_sub8.py", "exec")
    nb_dir = os.path.join(BASE, "notebooks", "sub8_nb")
    os.makedirs(nb_dir, exist_ok=True)
    md = (
        "# Novartis Breast Cancer — Sub 8 (Linear Trial Head)\n\n"
        "Keeps the Sub 7 registry head and five trajectory features. Replaces the "
        "tree-heavy STUDYTYPE=1 blend with a linear/kernel trial head.\n\n"
        "On the same 5x6 folds, the registry head stayed at 0.6664 and the trial head "
        "moved from 0.6600 to 0.6659. Sub 7 scored 0.69 on the public leaderboard.\n\n"
        "Offline, CPU only."
    )
    nb = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_markdown_cell(md), nbformat.v4.new_code_cell(gen)],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
    )
    nbformat.write(nb, os.path.join(nb_dir, "novartis_sub8.ipynb"))
    meta = {
        "id": f"akhilchintu987/{SLUG}",
        "title": SLUG,
        "code_file": "novartis_sub8.ipynb",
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
        f.write("\n")
    print(f"Built Sub 8 notebook ({len(gen.splitlines())} lines)")


if __name__ == "__main__":
    main()
