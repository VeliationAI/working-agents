"""Fetch Kaggle competition discussion topics, pull top kernel outputs and source notebooks."""

from __future__ import annotations

import json
import re
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "playground-series-s6e12"
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "nb_out_d19"
SRC_DIR = OUT_DIR / "_src"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR.mkdir(parents=True, exist_ok=True)

PULL_OUTPUTS = [
    "goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83918",
    "mikeyu2026/s6e12-beyond-the-three-way-tie-lb-0-83918",
    "katsudonchan/road-to-20th-0-83918-s6e12-public-lab",
    "mzishran/employee-attrition-rounding-robust-rank-blend",
    "denpugovkin/attrition-one-gentf-update-on-two-rankings",
    "denpugovkin/attrition-can-catboost-confirm-a-glm-shift",
    "realvisheshbhardawaj/s6e12-0-83914-rank-blend-explained",
    "kalidenaiarys/s6e12-nina-part-4-rank-blend-0-83913",
    "nina2025/ps-s6e12-blend-3",
    "omralinovtllama/s6e12-in-ranks-we-trust-lb-0-83913",
    "superduperspacezebra/s6e12-curvature-same-pipeline-lb-0-83913",
    "yummyummy/road-to-28th-0-83911-s6e12-public-lab",
    "sameershaikh27/employee-attrition-blend-anatomy",
    "dennis6886/s6e12-attrition-oof-ensemble-lab",
    "superduperspacezebra/s6e12-giraffe-v4-1m-hybgen-lb-0-83907",
]

PULL_SRC = [
    "goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83918",
    "mikeyu2026/s6e12-beyond-the-three-way-tie-lb-0-83918",
    "mzishran/employee-attrition-rounding-robust-rank-blend",
    "denpugovkin/attrition-one-gentf-update-on-two-rankings",
    "realvisheshbhardawaj/s6e12-0-83914-rank-blend-explained",
    "asteriospanoras/s6e12-why-is-everyone-stuck-at-0-838",
]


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


def fetch_discussions(api: KaggleApi) -> None:
    print("Valid topic sort_by:", getattr(api, "valid_topic_sort_by", None))
    all_topics = {}
    for sort_by in ["hotness", "votes", "recentComments", "published", "hot", "recent", "voteCount"]:
        try:
            res = api.competition_list_topics(COMP, sort_by=sort_by, page_size=30)
            items = _unwrap(res, "topics", "items")
            if items:
                print(f"Fetched {len(items)} topics via sort_by={sort_by}")
                for it in items:
                    d = _to_dict(it)
                    tid = d.get("id") or d.get("topic_id") or d.get("topicId") or d.get("ref") or d.get("title")
                    all_topics[str(tid)] = d
        except Exception as e:
            if "not one of" not in str(e).lower():
                pass
            else:
                print(f"  sort_by={sort_by} rejected: {str(e)[:120]}")

    if not all_topics:
        try:
            res = api.competition_list_topics(COMP)
            items = _unwrap(res, "topics", "items")
            print(f"Fetched {len(items)} topics via default sort")
            for it in items:
                d = _to_dict(it)
                tid = d.get("id") or d.get("topic_id") or d.get("title")
                all_topics[str(tid)] = d
        except Exception as e:
            print("Default competition_list_topics failed:", repr(e))

    topics_list = list(all_topics.values())
    if topics_list:
        print("Sample topic keys:", sorted(topics_list[0].keys())[:20])

    # Sort by votes desc
    def _votes(t):
        for k in ("votes", "vote_count", "voteCount", "totalVotes", "total_votes"):
            if t.get(k) is not None:
                try:
                    return int(t[k])
                except Exception:
                    pass
        return 0

    topics_list.sort(key=_votes, reverse=True)
    print(f"\n--- TOP COMPETITION TOPICS ({len(topics_list)} unique) ---")
    for i, t in enumerate(topics_list[:40], 1):
        tid = t.get("id") or t.get("topic_id") or t.get("topicId") or ""
        title = t.get("title") or t.get("name") or ""
        author = t.get("author") or t.get("creator_name") or t.get("userName") or t.get("author_user_name") or ""
        v = _votes(t)
        comments = t.get("comment_count") or t.get("commentCount") or t.get("total_comments") or ""
        print(f"{i:2d}. id={tid} | v={v:3d} | c={comments!s:>3s} | {str(author)[:20]:<20s} | {title}")

    (ROOT / "models" / "recon_d19_topics.json").write_text(json.dumps(topics_list, indent=2), encoding="utf-8")

    # Fetch messages for interesting topics
    kw = re.compile(r"0\.84|0\.839[1-9]|urad|leak|generat|synth|top|break|stuck|round|curvat|digit|0\.9|magic|secret|1st|place|winner|leader", re.I)
    picked = [t for t in topics_list if kw.search(str(t.get("title", "")))]
    print(f"\nFetching messages for {min(len(picked), 12)} keyword-matched topics...")
    msgs_out = {}
    for t in picked[:12]:
        tid = t.get("id") or t.get("topic_id") or t.get("topicId")
        title = t.get("title", "")
        if not tid:
            continue
        try:
            mres = api.competition_list_topic_messages(int(tid))
            mitems = _unwrap(mres, "messages", "comments", "items")
            md = [_to_dict(m) for m in mitems]
            msgs_out[str(tid)] = {"title": title, "messages": md}
            print(f"  Topic {tid} ({title[:55]}): {len(md)} messages")
        except Exception as e:
            print(f"  Topic {tid} err: {e!r}")
    (ROOT / "models" / "recon_d19_topic_msgs.json").write_text(json.dumps(msgs_out, indent=2), encoding="utf-8")


def main() -> None:
    # Check denpugovkin file list first
    fjson = json.loads((ROOT / "models" / "recon_d19_files.json").read_text(encoding="utf-8"))
    for ref in ("denpugovkin/attrition-one-gentf-update-on-two-rankings", "denpugovkin/attrition-can-catboost-confirm-a-glm-shift"):
        print(f"\nFiles in {ref}:")
        for f in fjson.get(ref, {}).get("files", []):
            print(f"  {f['name']}")

    api = KaggleApi()
    api.authenticate()

    fetch_discussions(api)

    print("\n--- Downloading kernel outputs ---")
    for ref in PULL_OUTPUTS:
        slug = ref.split("/")[-1]
        dest = OUT_DIR / slug
        if dest.exists() and any(dest.glob("*.csv")):
            print(f"  [SKIP exists] {slug}")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        try:
            api.kernels_output(ref, path=str(dest), quiet=True)
            csvs = list(dest.glob("*.csv"))
            sz_mb = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) / (1024 * 1024)
            print(f"  [OK] {slug} -> {len(csvs)} CSVs, {sz_mb:.1f} MB total")
        except Exception as e:
            print(f"  [ERR] {slug}: {e!r}")

    print("\n--- Pulling notebook sources ---")
    for ref in PULL_SRC:
        slug = ref.split("/")[-1]
        dest = SRC_DIR / slug
        dest.mkdir(parents=True, exist_ok=True)
        try:
            api.kernels_pull(ref, path=str(dest), metadata=True)
            print(f"  [OK] {slug}")
        except Exception as e:
            print(f"  [ERR] {slug}: {e!r}")


if __name__ == "__main__":
    main()
