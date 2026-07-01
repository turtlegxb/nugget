from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.polygon_futures import PolygonGapConfig, fetch_polygon_gap  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch missing MNQ 1m gap from Polygon/Massive futures.")
    parser.add_argument("--contracts", nargs="+", default=["MNQH6", "MNQM6"])
    parser.add_argument("--start", default="2025-12-12T01:53:00Z")
    parser.add_argument("--end", default="2026-05-15T01:52:00Z")
    parser.add_argument("--chunk-days", type=int, default=30)
    parser.add_argument("--sleep", type=float, default=13.0)
    parser.add_argument("--out", type=Path, default=Path("data/training/mnq_1m_polygon_gap.csv"))
    parser.add_argument("--source-map", type=Path, default=Path("data/training/mnq_1m_polygon_gap_sources.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/training/mnq_1m_polygon_gap_manifest.json"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    manifest = fetch_polygon_gap(
        PolygonGapConfig(
            contracts=tuple(args.contracts),
            start=parse_dt(args.start),
            end=parse_dt(args.end),
            chunk_days=args.chunk_days,
            request_sleep_seconds=args.sleep,
            output_path=args.out,
            source_map_path=args.source_map,
            manifest_path=args.manifest,
            force=args.force,
        )
    )
    print(json.dumps(summary(manifest), indent=2, sort_keys=True))
    return 0


def parse_dt(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return datetime.fromisoformat(value).astimezone(UTC)


def summary(manifest: dict) -> dict:
    return {
        "dataset_id": manifest["dataset_id"],
        "status": manifest["status"],
        "bars": manifest["bars"],
        "start_time": manifest["start_time"],
        "end_time": manifest["end_time"],
        "contracts": manifest["contracts"],
        "output_path": manifest["output_path"],
        "manifest_path": manifest["manifest_path"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
