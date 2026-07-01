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

from nugget.training_data import FetchTrainingConfig, fetch_mnq_training_data  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and save MNQ 1m Schwab training bars.")
    parser.add_argument("--symbol", default="/MNQ")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--chunk-days", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data/training/mnq_1m_730d.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/training/mnq_1m_730d_manifest.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/schwab_training_chunks"))
    parser.add_argument("--end", default=None, help="UTC end datetime, e.g. 2026-06-25T09:30:00Z.")
    parser.add_argument("--force", action="store_true", help="Refetch chunks even when chunk cache files exist.")
    parser.add_argument("--allow-partial", action="store_true", help="Write available bars even if some chunks fail.")
    parser.add_argument("--max-chunks", type=int, default=None, help="Debug/smoke limit.")
    args = parser.parse_args(argv)

    config = FetchTrainingConfig(
        symbol=args.symbol,
        days=args.days,
        chunk_days=args.chunk_days,
        output_path=args.out,
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        end=parse_end(args.end),
        force=args.force,
        allow_partial=args.allow_partial,
        max_chunks=args.max_chunks,
    )
    try:
        manifest = fetch_mnq_training_data(config)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary(manifest), indent=2, sort_keys=True))
    return 0


def parse_end(raw: str | None) -> datetime | None:
    if not raw:
        return None
    value = raw.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def summary(manifest: dict) -> dict:
    return {
        "dataset_id": manifest["dataset_id"],
        "status": manifest["status"],
        "bars": manifest["bars"],
        "start_time": manifest["start_time"],
        "end_time": manifest["end_time"],
        "output_path": manifest["output_path"],
        "manifest_path": manifest["manifest_path"],
        "chunks_ok": manifest["chunks_ok"],
        "chunks_error": manifest["chunks_error"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
