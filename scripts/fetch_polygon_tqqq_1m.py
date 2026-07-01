from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.polygon_equities import PolygonEquityConfig, fetch_polygon_equity_history  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch TQQQ 1m Polygon aggregate bars for the trailing window.")
    parser.add_argument("--symbol", default="TQQQ")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--start", help="YYYY-MM-DD. Overrides --days when supplied.")
    parser.add_argument("--end", default=date.today().isoformat(), help="YYYY-MM-DD.")
    parser.add_argument("--chunk-days", type=int, default=30)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--adjusted", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", type=Path, default=Path("data/training/tqqq_1m_730d_polygon.csv"))
    parser.add_argument(
        "--source-map",
        type=Path,
        default=Path("data/training/tqqq_1m_730d_polygon_sources.csv"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/training/tqqq_1m_730d_polygon_manifest.json"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/polygon_equity_chunks"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--rebuild-output",
        action="store_true",
        help="Rewrite CSV/manifest from cached chunks without refetching cached chunks.",
    )
    parser.add_argument("--max-chunks", type=int)
    args = parser.parse_args(argv)

    end = parse_date(args.end)
    start = parse_date(args.start) if args.start else end - timedelta(days=args.days)
    manifest = fetch_polygon_equity_history(
        PolygonEquityConfig(
            symbol=args.symbol,
            start=start,
            end=end,
            adjusted=args.adjusted,
            chunk_days=args.chunk_days,
            request_sleep_seconds=args.sleep,
            output_path=args.out,
            source_map_path=args.source_map,
            manifest_path=args.manifest,
            cache_dir=args.cache_dir,
            force=args.force,
            rebuild_output=args.rebuild_output,
            max_chunks=args.max_chunks,
        )
    )
    print(json.dumps(summary(manifest), indent=2, sort_keys=True))
    return 0


def parse_date(raw: str) -> date:
    return datetime.fromisoformat(raw).astimezone(UTC).date() if "T" in raw else date.fromisoformat(raw)


def summary(manifest: dict) -> dict:
    return {
        "dataset_id": manifest["dataset_id"],
        "status": manifest["status"],
        "symbol": manifest["symbol"],
        "adjusted": manifest["adjusted"],
        "bars": manifest["bars"],
        "start_time": manifest["start_time"],
        "end_time": manifest["end_time"],
        "requested_start": manifest["requested_start"],
        "requested_end": manifest["requested_end"],
        "chunks_total": manifest["chunks_total"],
        "chunks_ok": manifest["chunks_ok"],
        "chunks_error": manifest["chunks_error"],
        "chunks_empty": manifest["chunks_empty"],
        "output_path": manifest["output_path"],
        "manifest_path": manifest["manifest_path"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
