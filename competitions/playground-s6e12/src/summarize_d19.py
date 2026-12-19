"""Print full correlation table, verify fold alignment of denpugovkin OOFs, extract notebook & thread highlights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
D19 = ROOT / "data" / "nb_out_d19"


def show_corr() -> None:
    rows = json.loads((ROOT / "models" / "recon_d19_corr.json").read_text(encoding="utf-8"))
    print(f"{'Candidate':<64s} | {'md5':<12s} | {'uniq':>6s} | {'rho_old':>10s} | {'(1-r)e5_old':>11s} | {'m|dR|_old':>9s} | {'rho_new':>10s} | {'(1-r)e5_new':>11s} | {'m|dR|_new':>9s} | {'m|dR|_adp':>9s} | {'m|dR|_gir':>9s} | {'m|dR|_v49':>9s}")
    print("-" * 195)
    for r in rows:
        print(
            f"{r['label']:<64s} | {r['md5']:<12s} | {r['n_unique']:6d} | "
            f"{r['rho_p4_old']:10.7f} | {r['1m_rho_p4_old_e5']:11.3f} | {r['mdr_p4_old']:9.1f} | "
            f"{(r['rho_p4_new'] or 0):10.7f} | {(r['1m_rho_p4_new_e5'] or 0):11.3f} | {(r['mdr_p4_new'] or 0):9.1f} | "
            f"{r.get('mdr_adapt_p4f72_83907', 0):9.1f} | {r.get('mdr_giraffe_old', 0):9.1f} | {r.get('mdr_fo_v49_83897', 0):9.1f}"
        )


def check_folds_and_oofs() -> None:
    print("\n--- FOLD ALIGNMENT & OOF CHECK ---")
    train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["id", "attrition"])
    y = (train["attrition"] == "Yes").astype(np.int32).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    our_fold = np.empty(len(y), dtype=np.int32)
    for f, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        our_fold[va] = f

    for slug in ("attrition-one-gentf-update-on-two-rankings", "attrition-can-catboost-confirm-a-glm-shift"):
        pq = D19 / slug / "oof.parquet"
        df = pd.read_parquet(pq)
        if "fold" in df.columns:
            eq = np.mean(df["fold"].to_numpy() == our_fold)
            ct = pd.crosstab(our_fold, df["fold"])
            print(f"{slug}: exact fold match={eq:.6f}, id match={np.array_equal(df['id'].to_numpy(), train['id'].to_numpy())}")
            if eq < 1.0:
                print(ct)

    # Check local super-bank metadata
    sb_mem = ROOT / "data" / "oof_banks" / "s6e12-oof-super-bank" / "members.csv"
    if sb_mem.exists():
        m = pd.read_csv(sb_mem)
        print(f"\nLocal s6e12-oof-super-bank/members.csv: {len(m)} rows, cols={list(m.columns)[:10]}")
    sb_log = ROOT / "data" / "oof_banks" / "s6e12-oof-super-bank" / "CHANGELOG.md"
    if sb_log.exists():
        print("Local CHANGELOG.md head:")
        print(sb_log.read_text(encoding="utf-8", errors="replace")[:700])


def show_notebooks() -> None:
    print("\n--- NOTEBOOK SOURCE SUMMARIES ---")
    src_root = D19 / "_src"
    for slug_dir in sorted(src_root.iterdir()):
        if not slug_dir.is_dir():
            continue
        meta_p = slug_dir / "kernel-metadata.json"
        nb_files = list(slug_dir.glob("*.ipynb")) + list(slug_dir.glob("*.py"))
        print(f"\n=== {slug_dir.name} ===")
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8", errors="replace"))
            print(f"  title: {meta.get('title')}")
            print(f"  kernel_sources: {meta.get('kernel_sources', [])[:8]}")
            print(f"  dataset_sources: {meta.get('dataset_sources', [])[:8]}")
        for nf in nb_files:
            if nf.suffix == ".ipynb":
                nb = json.loads(nf.read_text(encoding="utf-8", errors="replace"))
                md_texts = []
                code_texts = []
                for cell in nb.get("cells", []):
                    src = "".join(cell.get("source", []))
                    if cell.get("cell_type") == "markdown":
                        md_texts.append(src)
                    else:
                        code_texts.append(src)
                print(f"  cells: {len(nb.get('cells', []))} ({len(md_texts)} md, {len(code_texts)} code)")
                if md_texts:
                    joined = "\n".join(md_texts[:2])
                    print(f"  first md: {joined[:500].replace(chr(10), ' ')}")
                # Check last code cell for final blend
                if code_texts:
                    tail = "\n".join(code_texts[-2:])
                    print(f"  last code snippet: {tail[-500:].replace(chr(10), ' ')}")


def show_threads_extra() -> None:
    print("\n--- EXTRA THREAD CONTENT (769787, 769367, 769344, 764528, 767798, 765314) ---")
    th = json.loads((ROOT / "models" / "recon_d19_threads.json").read_text(encoding="utf-8"))
    for tid in ["769787", "769367", "769344", "764528", "767798"]:
        if tid not in th:
            continue
        t = th[tid]
        print(f"\n[{tid}] {t['title']}")
        for i, c in enumerate(t["comments"][:10]):
            if len(c["body"]) > 10:
                print(f"  #{i} ({c['date']} v={c['votes']}): {c['body'][:450]}")

    # Also print full sources_and_weights.csv
    sw = D19 / "s6e12-beyond-the-three-way-tie-lb-0-83918" / "sources_and_weights.csv"
    if sw.exists():
        print("\n--- Full sources_and_weights.csv (beyond-the-three-way-tie) ---")
        df = pd.read_csv(sw)
        cols = [c for c in ["name", "notebook", "version", "source_auc", "mean_move", "weight", "short_weight"] if c in df.columns]
        print(df[cols].to_string(index=False))


def main() -> None:
    show_corr()
    check_folds_and_oofs()
    show_notebooks()
    show_threads_extra()


if __name__ == "__main__":
    main()
