"""Pull newest public frontier notebooks, outputs, and related datasets."""
from __future__ import annotations

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"
OUTS = ROOT / "tmp_lb" / "kernel_outputs"
DATASETS = ROOT / "tmp_lb" / "datasets"

KERNELS = [
    "goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-124-190",
    "katsudonchan/124-185-santa-verified-public-lab",
    "cosmorin/santa-2026-world-1-public-exact-124-191",
    "akibshaikh07/santa-2026-124-191-every-instruction-counts",
    "cosmorin/how-to-hit-124-191-public-exact-lab-x-neon",
    "ghazarosbarseghyan91/santa-2026-verified-merge",
    "jinusun/santa-2026-lb-124-191-register-wall-atlas",
    "sefacicek46/santa-2026-beam-dict-open-frontier-lb-124-191",
    "sefacicek46/santa-2026-hyperwalk-pollard-rho-lb-124-191",
    "boruikang/santa-2026-live-intel-frontier-lb-124-193",
    "helloromiro/s26-rewrite-the-graph-124-192",
    "hazard1919/124-193-verified-public-lab-santa-2026",
    "foodwood/santa-2026-verified-reproduction-ledger-124203",
    "dennis6886/santa-2026-elf-calculator-public-merge",
    "ghazarosbarseghyan91/santa-2026-error-chunk-merge",
]


def main():
    api = KaggleApi()
    api.authenticate()
    REFS.mkdir(parents=True, exist_ok=True)
    OUTS.mkdir(parents=True, exist_ok=True)
    DATASETS.mkdir(parents=True, exist_ok=True)

    print("=== DATASETS ===")
    try:
        ds = api.dataset_list(search="santa-2026")
        for d in ds:
            print(
                f"  {getattr(d, 'ref', d)} | {getattr(d, 'title', None)} | "
                f"updated={getattr(d, 'last_updated', getattr(d, 'lastUpdated', None))} | "
                f"size={getattr(d, 'total_bytes', getattr(d, 'totalBytes', None))}"
            )
    except Exception as e:
        print("dataset_list err", type(e).__name__, e)

    try:
        ds = api.dataset_list(search="santa 2026 programs")
        print("-- programs --")
        for d in ds:
            print(f"  {getattr(d, 'ref', d)} | {getattr(d, 'title', None)}")
    except Exception as e:
        print("dataset_list2 err", e)

    for ref in (
        "ozertuu/santa-2026-sota-portfolio-programs",
        "goodpjw2008/santa-2026-dag-lns-programs",
    ):
        dest = DATASETS / ref.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        print("\nDATASET DL", ref)
        try:
            api.dataset_download_files(ref, path=str(dest), unzip=True, quiet=False)
            for p in sorted(dest.rglob("*")):
                if p.is_file():
                    print("  ", p.relative_to(dest), p.stat().st_size)
        except Exception as e:
            print("  DS_ERR", type(e).__name__, e)

    for ref in KERNELS:
        slug = ref.split("/")[-1]
        dest = REFS / slug
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\nPULL {ref}")
        try:
            api.kernels_pull(ref, path=str(dest), metadata=True, quiet=True)
            meta = dest / "kernel-metadata.json"
            if meta.exists():
                print("  meta", meta.read_text(encoding="utf-8")[:800])
        except Exception as e:
            print("  PULL_ERR", type(e).__name__, e)

        odest = OUTS / ref.replace("/", "__")
        odest.mkdir(parents=True, exist_ok=True)
        print(f"OUTPUT {ref}")
        try:
            api.kernels_output(ref, path=str(odest), quiet=True)
            for p in sorted(odest.rglob("*")):
                if p.is_file():
                    print("  ", p.name, p.stat().st_size)
        except Exception as e:
            print("  OUT_ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
