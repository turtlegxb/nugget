#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.futu_history import FutuHistoryConfig, fetch_futu_history, safe_token, write_json  # noqa: E402


DEFAULT_CODES = "US.TQQQ,US.QQQ,US.UVXY,US.SQQQ"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch Futu OpenD 1m history for the TQQQ live strategy universe. "
            "The output schema matches existing training CSVs: timestamp,open,high,low,close,volume."
        )
    )
    parser.add_argument("--codes", default=DEFAULT_CODES)
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--start", help="YYYY-MM-DD. Overrides --days when supplied.")
    parser.add_argument("--end", default=date.today().isoformat(), help="YYYY-MM-DD.")
    parser.add_argument("--session", default="ALL", choices=["ALL", "RTH", "ETH", "NONE"])
    parser.add_argument("--autype", default="NONE", choices=["NONE", "QFQ", "HFQ"])
    parser.add_argument("--no-extended-time", action="store_true")
    parser.add_argument(
        "--market-start-minute",
        type=int,
        default=4 * 60,
        help="Inclusive America/New_York minute filter. Default 240 keeps 04:00 ET and later.",
    )
    parser.add_argument(
        "--market-end-minute",
        type=int,
        default=20 * 60,
        help="Inclusive America/New_York minute filter. Default 1200 keeps through 20:00 ET.",
    )
    parser.add_argument("--no-market-minute-filter", action="store_true")
    parser.add_argument("--chunk-days", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=0.25)
    parser.add_argument("--max-count", type=int, default=1000)
    parser.add_argument("--host", default=os.environ.get("FUTU_OPEND_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FUTU_OPEND_PORT", "11111")))
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data/training")
    parser.add_argument("--cache-dir", type=Path, default=ROOT_DIR / "data/cache/futu_history_chunks")
    parser.add_argument("--bundle-manifest", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--rebuild-output",
        action="store_true",
        help="Rewrite CSV/source-map/manifest from cached Futu chunks without refetching cached chunks.",
    )
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    codes = parse_codes(args.codes)
    end = parse_date(args.end)
    start = parse_date(args.start) if args.start else end - timedelta(days=int(args.days))
    bundle_manifest = args.bundle_manifest or args.out_dir / f"tqqq_futu_1m_{args.days}d_bundle_manifest.json"
    configs = [
        symbol_config(
            code=code,
            args=args,
            start=start,
            end=end,
        )
        for code in codes
    ]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "codes": codes,
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "outputs": [config_summary(config) for config in configs],
                    "bundle_manifest": str(bundle_manifest),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    manifests: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for config in configs:
        try:
            manifest = fetch_futu_history(config)
            manifests[config.code] = manifest
        except Exception as exc:  # noqa: BLE001 - bundle manifest records per-symbol failures.
            errors[config.code] = str(exc).replace("\n", " ")[:500]
            if not args.allow_partial:
                write_bundle_manifest(bundle_manifest, args=args, manifests=manifests, errors=errors, status="error")
                raise

    status = "partial" if errors else "ok"
    write_bundle_manifest(bundle_manifest, args=args, manifests=manifests, errors=errors, status=status)
    print(json.dumps(bundle_summary(bundle_manifest, manifests, errors, status), indent=2, sort_keys=True))
    return 0 if not errors else 1


def symbol_config(*, code: str, args: argparse.Namespace, start: date, end: date) -> FutuHistoryConfig:
    symbol = code_symbol(code).lower()
    period = f"{int(args.days)}d"
    stem = f"{symbol}_1m_{period}_futu"
    return FutuHistoryConfig(
        code=code,
        days=int(args.days),
        start=start,
        end=end,
        autype=str(args.autype),
        session=str(args.session),
        extended_time=not bool(args.no_extended_time),
        market_start_minute=None if args.no_market_minute_filter else int(args.market_start_minute),
        market_end_minute=None if args.no_market_minute_filter else int(args.market_end_minute),
        chunk_days=int(args.chunk_days),
        request_sleep_seconds=float(args.sleep),
        max_count=int(args.max_count),
        host=str(args.host),
        port=int(args.port),
        output_path=args.out_dir / f"{stem}.csv",
        source_map_path=args.out_dir / f"{stem}_sources.csv",
        manifest_path=args.out_dir / f"{stem}_manifest.json",
        cache_dir=args.cache_dir / safe_token(code),
        force=bool(args.force),
        rebuild_output=bool(args.rebuild_output),
        allow_partial=bool(args.allow_partial),
        max_chunks=args.max_chunks,
    )


def write_bundle_manifest(
    path: Path,
    *,
    args: argparse.Namespace,
    manifests: dict[str, Any],
    errors: dict[str, str],
    status: str,
) -> None:
    payload = {
        "dataset_id": f"tqqq_futu_1m_{int(args.days)}d_bundle",
        "source": "futu_history_kline",
        "status": status,
        "codes": parse_codes(args.codes),
        "days": int(args.days),
        "session": str(args.session),
        "autype": str(args.autype),
        "extended_time": not bool(args.no_extended_time),
        "market_start_minute": None if args.no_market_minute_filter else int(args.market_start_minute),
        "market_end_minute": None if args.no_market_minute_filter else int(args.market_end_minute),
        "host": str(args.host),
        "port": int(args.port),
        "bundle_manifest": str(path),
        "symbols": {
            code: {
                "status": manifest.get("status", ""),
                "bars": int(manifest.get("bars", 0)),
                "start_time": manifest.get("start_time", ""),
                "end_time": manifest.get("end_time", ""),
                "output_path": manifest.get("output_path", ""),
                "source_map_path": manifest.get("source_map_path", ""),
                "manifest_path": manifest.get("manifest_path", ""),
            }
            for code, manifest in manifests.items()
        },
        "errors": errors,
    }
    write_json(path, payload)


def bundle_summary(path: Path, manifests: dict[str, Any], errors: dict[str, str], status: str) -> dict[str, Any]:
    return {
        "status": status,
        "bundle_manifest": str(path),
        "symbols": {
            code: {
                "bars": int(manifest.get("bars", 0)),
                "start_time": manifest.get("start_time", ""),
                "end_time": manifest.get("end_time", ""),
                "output_path": manifest.get("output_path", ""),
                "manifest_path": manifest.get("manifest_path", ""),
            }
            for code, manifest in manifests.items()
        },
        "errors": errors,
    }


def config_summary(config: FutuHistoryConfig) -> dict[str, Any]:
    return {
        "code": config.code,
        "output_path": str(config.output_path),
        "source_map_path": str(config.source_map_path),
        "manifest_path": str(config.manifest_path),
        "cache_dir": str(config.cache_dir),
        "market_start_minute": config.market_start_minute,
        "market_end_minute": config.market_end_minute,
    }


def parse_codes(raw: str) -> list[str]:
    codes = [item.strip().upper() for item in raw.split(",") if item.strip()]
    if not codes:
        raise SystemExit("--codes must include at least one Futu code")
    for code in codes:
        if "." not in code:
            raise SystemExit(f"Futu code must include market prefix: {code}")
    return codes


def parse_date(raw: str) -> date:
    return datetime.fromisoformat(raw).date()


def code_symbol(code: str) -> str:
    return code.split(".", 1)[1] if "." in code else code


if __name__ == "__main__":
    raise SystemExit(main())
