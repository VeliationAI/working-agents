"""Convert a .py script into a clean Kaggle .ipynb and UTF-8-without-BOM kernel-metadata.json."""
import json
import os
import sys


def pack_notebook(py_path, out_dir, slug, title, is_private=True, enable_gpu=False):
    os.makedirs(out_dir, exist_ok=True)
    with open(py_path, "r", encoding="utf-8") as fh:
        code = fh.read()
    nb_name = os.path.splitext(os.path.basename(py_path))[0] + ".ipynb"
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in code.splitlines()],
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    nb_path = os.path.join(out_dir, nb_name)
    with open(nb_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(nb, fh, indent=1)

    meta = {
        "id": slug,
        "title": title,
        "code_file": nb_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": is_private,
        "enable_gpu": enable_gpu,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": ["novartis-breastcancer"],
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = os.path.join(out_dir, "kernel-metadata.json")
    with open(meta_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, indent=2)
    # Verify NO BOM
    raw = open(meta_path, "rb").read()
    assert not raw.startswith(b"\xef\xbb\xbf"), "BOM detected!"
    print(f"Packed {nb_path} ({os.path.getsize(nb_path)} bytes) + {meta_path} (no BOM)")


if __name__ == "__main__":
    pack_notebook(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
