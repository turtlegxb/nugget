from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.composite_training_data import CompositeConfig, build_composite_training_data  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build composite MNQ 1m training data from all available sources.")
    parser.add_argument("--schwab-csv", type=Path, default=Path("data/training/mnq_1m_730d.csv"))
    parser.add_argument("--schwab-manifest", type=Path, default=Path("data/training/mnq_1m_730d_manifest.json"))
    parser.add_argument("--nq-proxy-csv", type=Path, default=Path("~/Downloads/Dataset_NQ_1min_2022_2025.csv"))
    parser.add_argument("--polygon-gap-csv", type=Path, default=Path("data/training/mnq_1m_polygon_gap.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/training/mnq_1m_730d_composite.csv"))
    parser.add_argument("--source-map", type=Path, default=Path("data/training/mnq_1m_730d_composite_sources.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/training/mnq_1m_730d_composite_manifest.json"))
    args = parser.parse_args(argv)

    manifest = build_composite_training_data(
        CompositeConfig(
            schwab_csv_path=args.schwab_csv,
            schwab_manifest_path=args.schwab_manifest,
            nq_proxy_csv_path=args.nq_proxy_csv,
            polygon_gap_csv_path=args.polygon_gap_csv,
            output_path=args.out,
            source_map_path=args.source_map,
            manifest_path=args.manifest,
        )
    )
    print(json.dumps(summary(manifest), indent=2, sort_keys=True))
    return 0


def summary(manifest: dict) -> dict:
    return {
        "dataset_id": manifest["dataset_id"],
        "status": manifest["status"],
        "bars": manifest["bars"],
        "start_time": manifest["start_time"],
        "end_time": manifest["end_time"],
        "source_counts": manifest["source_counts"],
        "uncovered_ranges": manifest["uncovered_ranges"],
        "output_path": manifest["output_path"],
        "manifest_path": manifest["manifest_path"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
