"""Fetch discussion threads (including OP) and run full correlation + OOF audit on nb_out_d19."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

COMP = "playground-series-s6e12"
ROOT = Path(__file__).resolve().parents[1]
D19 = ROOT / "data" / "nb_out_d19"
SUBS = ROOT / "submissions"


def _unwrap(obj, *attrs):
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    for a in attrs:
        v = getattr(obj, a, None)
        if v is not None:
            return list(v)
    return list(obj) if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, dict)) else []


def _to_dict(t):
    d = {}
    for k in dir(t):
        if k.startswith("_"):
            continue
        try:
            v = getattr(t, k)
        except Exception:
            continue
        if callable(v):
            continue
        d[k] = str(v) if not isinstance(v, (int, float, bool, type(None), str)) else v
    return d


def strip_html(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fetch_discussions() -> dict:
    api = KaggleApi()
    api.authenticate()
    all_topics = {}
    for sb in ["hot", "top", "new", "recent", "active"]:
        try:
            res = api.competition_list_topics(COMP, sort_by=sb)
            for it in _unwrap(res, "topics", "items"):
                d = _to_dict(it)
                all_topics[str(d["id"])] = d
        except Exception as e:
            print(f"topics sort={sb} err: {e}")

    topics = list(all_topics.values())
    print(f"Total unique discussion topics: {len(topics)}")
    for t in sorted(topics, key=lambda x: str(x.get("post_date", "")), reverse=True)[:35]:
        print(f"  [{t['id']}] v={t.get('votes',0):>2} c={str(t.get('comment_count',0)):>2} | {str(t.get('post_date',''))[:10]} | {t.get('title','')}")

    # Pick key threads to inspect full body + comments
    kw = re.compile(r"0\.84|0\.839|urad|leak|generat|synth|stuck|round|curvat|digit|0\.9|accounting|noise|one-tick|giraffe|pitfall|10-fold|best single|0\.83918", re.I)
    must_ids = {"769820", "769787", "769367", "769344", "769179", "765716", "765314", "767798", "764528"}
    picked = [t for t in topics if str(t["id"]) in must_ids or kw.search(str(t.get("title", "")))]
    # Deduplicate and cap at 16
    seen = set()
    uniq_picked = []
    for t in sorted(picked, key=lambda x: (str(x["id"]) not in must_ids, -int(x.get("votes") or 0))):
        if str(t["id"]) not in seen:
            seen.add(str(t["id"]))
            uniq_picked.append(t)
    uniq_picked = uniq_picked[:16]

    threads = {}
    for t in uniq_picked:
        tid = int(t["id"])
        title = t.get("title", "")
        entry = {"id": tid, "title": title, "author": t.get("author_name", ""), "votes": t.get("votes", 0), "post_date": t.get("post_date", ""), "op": "", "comments": []}
        try:
            show = api.forums_topic_show(tid)
            sd = _to_dict(show)
            for k in ("first_message", "firstMessage", "body", "raw_markdown", "rawMarkdown", "content"):
                if sd.get(k):
                    entry["op"] = strip_html(str(sd[k]))
                    break
            if not entry["op"]:
                entry["op"] = strip_html(str(sd))[:2000]
        except Exception as e:
            entry["op_err"] = str(e)
        try:
            mres = api.competition_list_topic_messages(COMP, tid)
            mitems = _unwrap(mres, "messages", "comments", "items")
            for m in mitems[:15]:
                md = _to_dict(m)
                body = ""
                for k in ("raw_markdown", "rawMarkdown", "content", "body", "message"):
                    if md.get(k):
                        body = strip_html(str(md[k]))
                        break
                entry["comments"].append({
                    "author": md.get("author_name") or md.get("authorName") or md.get("author") or "",
                    "votes": md.get("votes", 0),
                    "date": str(md.get("post_date") or md.get("postDate") or "")[:16],
                    "body": body[:1000],
                })
        except Exception as e:
            entry["msg_err"] = str(e)
        threads[str(tid)] = entry

    (ROOT / "models" / "recon_d19_threads.json").write_text(json.dumps(threads, indent=2), encoding="utf-8")
    print("\n--- KEY THREAD DIGESTS ---")
    for tid in ["769820", "769787", "769367", "769344", "769179", "764528"]:
        if tid in threads:
            th = threads[tid]
            print(f"\n=== [{tid}] {th['title']} (by {th['author']}, v={th['votes']}, {str(th['post_date'])[:10]}) ===")
            print(f"OP: {th['op'][:700]}")
            for c in th["comments"][:6]:
                print(f"  - {c['author']} (v={c['votes']}): {c['body'][:350]}")
    return threads


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_sub(p: Path, sample_ids: np.ndarray) -> tuple[np.ndarray, dict] | tuple[None, dict]:
    try:
        df = pd.read_csv(p)
    except Exception as e:
        return None, {"error": f"read: {e}"}
    if list(df.columns) != ["id", "attrition"]:
        return None, {"error": f"cols={list(df.columns)}"}
    if len(df) != len(sample_ids):
        return None, {"error": f"rows={len(df)}"}
    if not np.array_equal(df["id"].to_numpy(), sample_ids):
        df = df.set_index("id").loc[sample_ids].reset_index()
        reordered = True
    else:
        reordered = False
    vals = pd.to_numeric(df["attrition"], errors="coerce").to_numpy(dtype=np.float64)
    n_nan = int(np.isnan(vals).sum())
    n_inf = int(np.isinf(vals).sum())
    if n_nan > 0 or n_inf > 0:
        return None, {"error": f"nan={n_nan}, inf={n_inf}"}
    info = {
        "rows": len(vals),
        "reordered": reordered,
        "min": float(vals.min()),
        "max": float(vals.max()),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "n_unique": int(np.unique(vals).size),
        "md5": md5_file(p),
        "in_0_1": bool(vals.min() >= 0.0 and vals.max() <= 1.0),
    }
    return vals, info


def audit_submissions() -> None:
    print("\n================ SUBMISSION AUDIT ================")
    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    sample_ids = sample["id"].to_numpy()

    anchors = {
        "p4_old_83907": SUBS / "submission_part4_pure.csv",
        "adapt_p4f72_83907": SUBS / "submission_adaptive_p4f72_ad20_v4908.csv",
        "p4_fam_adapt_83907": SUBS / "submission_part4_family_adapt.csv",
        "giraffe_old": SUBS / "submission_giraffe_v4_pure.csv",
        "fo_v49_83897": SUBS / "submission_foalt_v49_refinement.csv",
        "super_old_83882": SUBS / "submission_super_only.csv",
    }
    anchor_vals = {}
    anchor_ranks = {}
    for k, p in anchors.items():
        if p.exists():
            v, info = load_sub(p, sample_ids)
            if v is not None:
                anchor_vals[k] = v
                anchor_ranks[k] = rankdata(v)
                print(f"ANCHOR {k:<20s} | md5={info['md5']} | min={info['min']:.5f} max={info['max']:.5f} uniq={info['n_unique']}")

    # Collect all submission CSVs in D19
    cand_files = []
    for sub_dir in sorted(D19.iterdir()):
        if not sub_dir.is_dir() or sub_dir.name.startswith("_"):
            continue
        for csv in sorted(sub_dir.glob("*.csv")):
            if csv.name in ("rank_checks.csv", "sources_and_weights.csv", "ablation.csv", "rank-movement.csv", "scored-entry-history.csv"):
                continue
            cand_files.append((f"{sub_dir.name}/{csv.name}", csv))

    # Also check rounding-robust folder contents
    rr = D19 / "employee-attrition-rounding-robust-rank-blend"
    if rr.exists():
        print("rounding-robust folder contents:", [p.name for p in rr.rglob("*")])

    loaded = {}
    ranks = {}
    infos = {}
    for label, p in cand_files:
        v, info = load_sub(p, sample_ids)
        if v is None:
            print(f"  [SKIP] {label}: {info['error']}")
            continue
        loaded[label] = v
        ranks[label] = rankdata(v)
        infos[label] = info

    # Primary new 0.83918 anchor
    p4_new_key = "s6e12-part-4-265-oof-gentf-bag-lb-0-83918/submission.csv"
    p4_new_r = ranks.get(p4_new_key)

    print(f"\nLoaded {len(loaded)} valid candidate submission CSVs.")
    rows = []
    hdr = f"{'Candidate':<64s} | {'md5':<12s} | {'uniq':>6s} | {'(1-rho)*1e5 old':>15s} | {'m|dR| old':>9s} | {'(1-rho)*1e5 new':>15s} | {'m|dR| new':>9s} | {'pear_old':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for label, v in loaded.items():
        r = ranks[label]
        rho_old = spearmanr(r, anchor_ranks["p4_old_83907"]).statistic
        mdr_old = float(np.mean(np.abs(r - anchor_ranks["p4_old_83907"])))
        pear_old = pearsonr(v, anchor_vals["p4_old_83907"]).statistic
        if p4_new_r is not None:
            rho_new = spearmanr(r, p4_new_r).statistic
            mdr_new = float(np.mean(np.abs(r - p4_new_r)))
        else:
            rho_new, mdr_new = np.nan, np.nan
        print(f"{label:<64s} | {infos[label]['md5']:<12s} | {infos[label]['n_unique']:6d} | {(1-rho_old)*1e5:15.3f} | {mdr_old:9.1f} | {(1-rho_new)*1e5:15.3f} | {mdr_new:9.1f} | {pear_old:9.6f}")

        # Detailed correlations vs all anchors
        rec = {
            "label": label,
            **infos[label],
            "rho_p4_old": float(rho_old),
            "1m_rho_p4_old_e5": float((1 - rho_old) * 1e5),
            "mdr_p4_old": mdr_old,
            "pear_p4_old": float(pear_old),
            "rho_p4_new": float(rho_new) if np.isfinite(rho_new) else None,
            "1m_rho_p4_new_e5": float((1 - rho_new) * 1e5) if np.isfinite(rho_new) else None,
            "mdr_p4_new": float(mdr_new) if np.isfinite(mdr_new) else None,
        }
        for ak in ("adapt_p4f72_83907", "p4_fam_adapt_83907", "giraffe_old", "fo_v49_83897", "super_old_83882"):
            if ak in anchor_ranks:
                ra = spearmanr(r, anchor_ranks[ak]).statistic
                rec[f"rho_{ak}"] = float(ra)
                rec[f"mdr_{ak}"] = float(np.mean(np.abs(r - anchor_ranks[ak])))
        rows.append(rec)

    # Check pairwise correlations among top new main submissions
    top_keys = [
        "s6e12-part-4-265-oof-gentf-bag-lb-0-83918/submission.csv",
        "s6e12-beyond-the-three-way-tie-lb-0-83918/submission.csv",
        "road-to-20th-0-83918-s6e12-public-lab/submission.csv",
        "attrition-one-gentf-update-on-two-rankings/submission.csv",
        "attrition-can-catboost-confirm-a-glm-shift/submission.csv",
        "s6e12-0-83914-rank-blend-explained/submission.csv",
        "s6e12-nina-part-4-rank-blend-0-83913/submission.csv",
        "ps-s6e12-blend-3/submission.csv",
        "s6e12-in-ranks-we-trust-lb-0-83913/submission.csv",
        "s6e12-curvature-same-pipeline-lb-0-83913/submission.csv",
        "road-to-28th-0-83911-s6e12-public-lab/submission.csv",
        "employee-attrition-blend-anatomy/submission.csv",
        "s6e12-attrition-oof-ensemble-lab/submission.csv",
        "s6e12-giraffe-v4-1m-hybgen-lb-0-83907/submission.csv",
    ]
    top_keys = [k for k in top_keys if k in ranks]
    short = {k: k.split("/")[0].replace("s6e12-", "").replace("employee-", "").replace("attrition-", "")[:20] for k in top_keys}
    mat = pd.DataFrame(index=[short[k] for k in top_keys], columns=[short[k] for k in top_keys], dtype=float)
    for k1 in top_keys:
        for k2 in top_keys:
            mat.loc[short[k1], short[k2]] = round(float(np.mean(np.abs(ranks[k1] - ranks[k2]))), 1)
    print("\n--- PAIRWISE mean|dRank| MATRIX (top new main submissions) ---")
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    print(mat.to_string())

    # Exact duplicate MD5 groups
    by_md5 = {}
    for rec in rows:
        by_md5.setdefault(rec["md5"], []).append(rec["label"])
    for k, p in anchors.items():
        if p.exists():
            by_md5.setdefault(md5_file(p), []).append(f"ANCHOR:{k}")
    print("\n--- EXACT MD5 DUPLICATES ---")
    for h, lst in by_md5.items():
        if len(lst) > 1:
            print(f"  {h}: {lst}")

    (ROOT / "models" / "recon_d19_corr.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def audit_oofs() -> None:
    print("\n================ OOF AUDIT ================")
    train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["id", "attrition"])
    y = (train["attrition"] == "Yes").astype(np.int32).to_numpy()
    train_ids = train["id"].to_numpy()

    for slug in ("attrition-one-gentf-update-on-two-rankings", "attrition-can-catboost-confirm-a-glm-shift"):
        pq = D19 / slug / "oof.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        print(f"\n{slug}/oof.parquet: shape={df.shape}, cols={list(df.columns)[:15]}")
        if "id" in df.columns and not np.array_equal(df["id"].to_numpy(), train_ids):
            df = df.set_index("id").loc[train_ids].reset_index()
        num_cols = [c for c in df.columns if c not in ("id", "fold", "target", "attrition") and pd.api.types.is_numeric_dtype(df[c])]
        for c in num_cols:
            vals = df[c].to_numpy(dtype=np.float64)
            if np.isnan(vals).any():
                print(f"  {c}: has {np.isnan(vals).sum()} NaNs")
                continue
            auc = roc_auc_score(y, vals)
            print(f"  {c:<40s}: OOF AUC = {auc:.6f} (min={vals.min():.4f}, max={vals.max():.4f})")

        # Print ablation.csv & prediction_contract.json
        abl = D19 / slug / "ablation.csv"
        if abl.exists():
            print(f"  --- ablation.csv ---")
            print(pd.read_csv(abl).to_string(index=False))

    # Check reproduction_report.json, scored-entry-history.csv, 000-campaign-proof.json
    for rel in [
        "s6e12-0-83914-rank-blend-explained/reproduction_report.json",
        "s6e12-beyond-the-three-way-tie-lb-0-83918/sources_and_weights.csv",
        "s6e12-beyond-the-three-way-tie-lb-0-83918/rank_checks.csv",
        "employee-attrition-blend-anatomy/scored-entry-history.csv",
    ]:
        p = D19 / rel
        if p.exists():
            print(f"\n--- {rel} ---")
            txt = p.read_text(encoding="utf-8", errors="replace")
            print(txt[:2000])


def main() -> None:
    fetch_discussions()
    audit_submissions()
    audit_oofs()


if __name__ == "__main__":
    main()
