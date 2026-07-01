from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
FETCH_SCRIPT = ROOT_DIR / "scripts/fetch_polygon_tqqq_1m.py"
DEFAULT_OUT_ROOT = ROOT_DIR / "data/research"
SYMBOLS = ("TQQQ", "QQQ", "SPY", "UVXY")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch/rebuild a four-symbol Polygon 1m bundle for the TQQQ paper-trading pipeline."
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-date", default=date.today().strftime("%Y%m%d"))
    parser.add_argument("--run-label", default="")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--chunk-days", type=int, default=30)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rebuild-output", action="store_true")
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    run_label = args.run_label or f"tqqq_polygon_paper_bundle_{args.run_date}_v1"
    out_dir = args.out_root / run_label
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for symbol in SYMBOLS:
        lower = symbol.lower()
        cmd = [
            sys.executable,
            str(FETCH_SCRIPT),
            "--symbol",
            symbol,
            "--days",
            str(args.days),
            "--end",
            args.end,
            "--chunk-days",
            str(args.chunk_days),
            "--sleep",
            str(args.sleep),
            "--out",
            str(out_dir / f"{lower}_1m_730d_polygon_refresh.csv"),
            "--source-map",
            str(out_dir / f"{lower}_1m_730d_polygon_refresh_sources.csv"),
            "--manifest",
            str(out_dir / f"{lower}_1m_730d_polygon_refresh_manifest.json"),
            "--cache-dir",
            str(ROOT_DIR / f"data/cache/polygon_equity_chunks/{lower}"),
        ]
        if args.force:
            cmd.append("--force")
        if args.rebuild_output:
            cmd.append("--rebuild-output")
        if args.max_chunks is not None:
            cmd.extend(["--max-chunks", str(args.max_chunks)])
        print(f"[polygon-bundle] {symbol}: {' '.join(cmd)}")
        log_path = logs_dir / f"fetch_{lower}.log"
        if args.dry_run:
            rows.append({"symbol": symbol, "cmd": cmd, "log": str(log_path), "returncode": None})
            continue
        with log_path.open("w", encoding="utf-8") as handle:
            result = subprocess.run(cmd, cwd=ROOT_DIR, stdout=handle, stderr=subprocess.STDOUT, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Fetch failed for {symbol} with code {result.returncode}; see {log_path}")
        rows.append(
            {
                "symbol": symbol,
                "cmd": cmd,
                "log": str(log_path),
                "returncode": result.returncode,
                "output": str(out_dir / f"{lower}_1m_730d_polygon_refresh.csv"),
                "manifest": str(out_dir / f"{lower}_1m_730d_polygon_refresh_manifest.json"),
            }
        )

    manifest = {
        "run_label": run_label,
        "out_dir": str(out_dir),
        "days": args.days,
        "end": args.end,
        "dry_run": args.dry_run,
        "symbols": rows,
        "outputs": {
            symbol.lower(): str(out_dir / f"{symbol.lower()}_1m_730d_polygon_refresh.csv")
            for symbol in SYMBOLS
        },
    }
    manifest_path = out_dir / "polygon_paper_bundle_manifest.json"
    manifest_path.write_text(json.dumps(to_native(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "manifest": str(manifest_path), "dry_run": args.dry_run}, indent=2))
    return 0


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
