#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT_DIR / "data/training"
DEFAULT_CODES = "TQQQ,QQQ,UVXY,SQQQ"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_futu_native_training_data_quality_v1"
REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
ET_TZ = "America/New_York"
MARKET_START_MINUTE = 4 * 60
MARKET_END_MINUTE = 20 * 60
RTH_START = 9 * 60 + 30
RTH_END = 15 * 60 + 59
PRE60_START = 8 * 60 + 30
PREMARKET_END = 9 * 60 + 29
AFTER_START = 16 * 60
AFTER_END = 19 * 60 + 59


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Futu-native 730d 1m TQQQ strategy training data quality before retraining."
    )
    parser.add_argument("--codes", default=DEFAULT_CODES, help="Comma-separated symbols without market prefix.")
    parser.add_argument("--training-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--bundle-manifest", type=Path, default=TRAINING_DIR / "tqqq_futu_1m_730d_bundle_manifest.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-rth-sessions", type=int, default=450)
    parser.add_argument("--min-common-rth-sessions", type=int, default=450)
    return parser.parse_args()


def build_audit(args: argparse.Namespace) -> dict[str, Any]:
    symbols = parse_symbols(args.codes)
    symbol_reports: dict[str, dict[str, Any]] = {}
    coverage_frames: list[pd.DataFrame] = []
    for symbol in symbols:
        paths = symbol_paths(args.training_dir, symbol)
        report, coverage = audit_symbol(symbol, paths, min_rth_sessions=int(args.min_rth_sessions))
        symbol_reports[symbol] = report
        coverage_frames.append(coverage)

    coverage_frame = pd.concat(coverage_frames, ignore_index=True, sort=False) if coverage_frames else pd.DataFrame()
    common_rth_sessions = common_sessions(coverage_frame)
    bundle_report = audit_bundle_manifest(args.bundle_manifest, symbol_reports)
    checks = build_checks(
        symbol_reports=symbol_reports,
        bundle_report=bundle_report,
        common_rth_sessions=common_rth_sessions,
        min_common_rth_sessions=int(args.min_common_rth_sessions),
    )
    failed = [check for check in checks if check["status"] != "pass"]
    decision = "PASS" if not failed else "FAIL"
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "decision": decision,
        "passed": decision == "PASS",
        "inputs": {
            "symbols": symbols,
            "training_dir": str(args.training_dir),
            "bundle_manifest": str(args.bundle_manifest),
            "min_rth_sessions": int(args.min_rth_sessions),
            "min_common_rth_sessions": int(args.min_common_rth_sessions),
            "market_minute_filter": "America/New_York 04:00-20:00 inclusive",
        },
        "summary": {
            "symbols": len(symbols),
            "failed_checks": len(failed),
            "common_rth_sessions": int(len(common_rth_sessions)),
            "first_common_rth_session": common_rth_sessions[0] if common_rth_sessions else "",
            "last_common_rth_session": common_rth_sessions[-1] if common_rth_sessions else "",
        },
        "symbols": symbol_reports,
        "bundle_manifest": bundle_report,
        "checks": checks,
        "_coverage": coverage_frame,
    }


def parse_symbols(raw: str) -> list[str]:
    symbols = [item.strip().upper() for item in raw.split(",") if item.strip()]
    if not symbols:
        raise SystemExit("--codes must include at least one symbol")
    return symbols


def symbol_paths(training_dir: Path, symbol: str) -> dict[str, Path]:
    lower = symbol.lower()
    stem = f"{lower}_1m_730d_futu"
    return {
        "csv": training_dir / f"{stem}.csv",
        "sources": training_dir / f"{stem}_sources.csv",
        "manifest": training_dir / f"{stem}_manifest.json",
    }


def audit_symbol(symbol: str, paths: dict[str, Path], *, min_rth_sessions: int) -> tuple[dict[str, Any], pd.DataFrame]:
    base_report: dict[str, Any] = {
        "symbol": symbol,
        "csv_path": str(paths["csv"]),
        "source_map_path": str(paths["sources"]),
        "manifest_path": str(paths["manifest"]),
        "csv_exists": paths["csv"].exists(),
        "source_map_exists": paths["sources"].exists(),
        "manifest_exists": paths["manifest"].exists(),
    }
    if not paths["csv"].exists():
        return {**base_report, "passed": False, "error": "csv_missing"}, empty_coverage(symbol)
    try:
        frame = pd.read_csv(paths["csv"])
    except Exception as exc:  # noqa: BLE001 - report parse failure.
        return {**base_report, "passed": False, "error": f"csv_unreadable: {exc}"}, empty_coverage(symbol)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        return {
            **base_report,
            "passed": False,
            "rows": int(len(frame)),
            "missing_columns": missing_columns,
            "error": "missing_required_columns",
        }, empty_coverage(symbol)

    quality = frame_quality(frame)
    coverage = session_coverage(symbol, quality["frame"])
    manifest_report = audit_manifest(paths["manifest"], expected_rows=int(len(frame)), expected_path=paths["csv"])
    source_report = audit_source_map(paths["sources"], expected_rows=int(len(frame)))
    rth_sessions = int((coverage["rth_rows"] >= 120).sum()) if not coverage.empty else 0
    passed = bool(
        not missing_columns
        and quality["timestamp_parse_failures"] == 0
        and quality["duplicate_timestamps"] == 0
        and quality["invalid_ohlc_rows"] == 0
        and quality["outside_market_window_rows"] == 0
        and manifest_report["passed"]
        and source_report["passed"]
        and rth_sessions >= int(min_rth_sessions)
    )
    report = {
        **base_report,
        "passed": passed,
        "rows": int(len(frame)),
        "first_timestamp": quality["first_timestamp"],
        "last_timestamp": quality["last_timestamp"],
        "timestamp_parse_failures": quality["timestamp_parse_failures"],
        "duplicate_timestamps": quality["duplicate_timestamps"],
        "invalid_ohlc_rows": quality["invalid_ohlc_rows"],
        "negative_volume_rows": quality["negative_volume_rows"],
        "outside_market_window_rows": quality["outside_market_window_rows"],
        "rth_sessions_ge_120": rth_sessions,
        "first_rth_session": str(coverage.loc[coverage["rth_rows"] >= 120, "session_date"].min()) if rth_sessions else "",
        "last_rth_session": str(coverage.loc[coverage["rth_rows"] >= 120, "session_date"].max()) if rth_sessions else "",
        "median_rth_rows": safe_float(coverage["rth_rows"].median()) if not coverage.empty else math.nan,
        "median_pre60_rows": safe_float(coverage["pre60_rows"].median()) if not coverage.empty else math.nan,
        "median_premarket_rows": safe_float(coverage["premarket_rows"].median()) if not coverage.empty else math.nan,
        "manifest": manifest_report,
        "source_map": source_report,
    }
    return report, coverage


def frame_quality(frame: pd.DataFrame) -> dict[str, Any]:
    out = frame.copy()
    out["timestamp_dt"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    timestamp_parse_failures = int(out["timestamp_dt"].isna().sum())
    for column in ("open", "high", "low", "close", "volume"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["timestamp_dt"]).copy()
    out["et"] = out["timestamp_dt"].dt.tz_convert(ET_TZ)
    out["session_date"] = out["et"].dt.date.astype(str)
    out["minute_et"] = out["et"].dt.hour * 60 + out["et"].dt.minute
    duplicate_timestamps = int(out["timestamp"].duplicated().sum())
    invalid_ohlc = (
        (out["high"] < out[["open", "low", "close"]].max(axis=1))
        | (out["low"] > out[["open", "high", "close"]].min(axis=1))
        | out[["open", "high", "low", "close"]].isna().any(axis=1)
    )
    outside_window = ~out["minute_et"].between(MARKET_START_MINUTE, MARKET_END_MINUTE)
    negative_volume = out["volume"].fillna(0.0) < 0
    return {
        "frame": out.sort_values("timestamp_dt").reset_index(drop=True),
        "first_timestamp": str(out["timestamp"].min()) if not out.empty else "",
        "last_timestamp": str(out["timestamp"].max()) if not out.empty else "",
        "timestamp_parse_failures": timestamp_parse_failures,
        "duplicate_timestamps": duplicate_timestamps,
        "invalid_ohlc_rows": int(invalid_ohlc.sum()),
        "negative_volume_rows": int(negative_volume.sum()),
        "outside_market_window_rows": int(outside_window.sum()),
    }


def session_coverage(symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return empty_coverage(symbol)
    rows = []
    grouped = frame.groupby("session_date", sort=True)
    for session, group in grouped:
        premarket = group[group["minute_et"].between(MARKET_START_MINUTE, PREMARKET_END)]
        pre60 = group[group["minute_et"].between(PRE60_START, PREMARKET_END)]
        rth = group[group["minute_et"].between(RTH_START, RTH_END)]
        after = group[group["minute_et"].between(AFTER_START, AFTER_END)]
        after_with_2000 = group[group["minute_et"].between(AFTER_START, MARKET_END_MINUTE)]
        rows.append(
            {
                "symbol": symbol,
                "session_date": str(session),
                "rows": int(len(group)),
                "premarket_rows": int(len(premarket)),
                "pre60_rows": int(len(pre60)),
                "rth_rows": int(len(rth)),
                "after_rows_1600_1959": int(len(after)),
                "after_rows_1600_2000": int(len(after_with_2000)),
                "first_timestamp": str(group["timestamp"].min()),
                "last_timestamp": str(group["timestamp"].max()),
            }
        )
    return pd.DataFrame(rows)


def empty_coverage(symbol: str) -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "symbol",
            "session_date",
            "rows",
            "premarket_rows",
            "pre60_rows",
            "rth_rows",
            "after_rows_1600_1959",
            "after_rows_1600_2000",
            "first_timestamp",
            "last_timestamp",
        ]
    ).assign(symbol=symbol)


def audit_manifest(path: Path, *, expected_rows: int, expected_path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"passed": False, "status": "missing"}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"passed": False, "status": f"unreadable: {exc}"}
    bars_match = int(manifest.get("bars", -1)) == int(expected_rows)
    status_ok = str(manifest.get("status", "")) in {"ok", "limited"}
    path_match = Path(str(manifest.get("output_path", ""))).resolve() == expected_path.resolve()
    return {
        "passed": bool(bars_match and status_ok and path_match),
        "status": str(manifest.get("status", "")),
        "bars": int(manifest.get("bars", -1)) if str(manifest.get("bars", "")).lstrip("-").isdigit() else manifest.get("bars", ""),
        "bars_match_csv": bars_match,
        "output_path_matches": path_match,
        "chunks_total": manifest.get("chunks_total", ""),
        "chunks_ok": manifest.get("chunks_ok", ""),
        "chunks_error": manifest.get("chunks_error", ""),
        "chunks_empty": manifest.get("chunks_empty", ""),
    }


def audit_source_map(path: Path, *, expected_rows: int) -> dict[str, Any]:
    if not path.exists():
        return {"passed": False, "status": "missing"}
    try:
        sources = pd.read_csv(path)
    except Exception as exc:
        return {"passed": False, "status": f"unreadable: {exc}"}
    has_columns = {"timestamp", "source", "source_symbol", "source_path"}.issubset(set(sources.columns))
    rows_match = int(len(sources)) == int(expected_rows)
    duplicate_timestamps = int(sources["timestamp"].duplicated().sum()) if "timestamp" in sources.columns else -1
    return {
        "passed": bool(has_columns and rows_match and duplicate_timestamps == 0),
        "rows": int(len(sources)),
        "rows_match_csv": rows_match,
        "has_required_columns": has_columns,
        "duplicate_timestamps": duplicate_timestamps,
    }


def audit_bundle_manifest(path: Path, symbol_reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not path.exists():
        return {"passed": False, "status": "missing", "path": str(path)}
    try:
        bundle = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"passed": False, "status": f"unreadable: {exc}", "path": str(path)}
    symbols = bundle.get("symbols", {})
    expected_codes = {f"US.{symbol}" for symbol in symbol_reports}
    present_codes = set(symbols.keys()) if isinstance(symbols, dict) else set()
    missing_codes = sorted(expected_codes - present_codes)
    errored = dict(bundle.get("errors", {})) if isinstance(bundle.get("errors", {}), dict) else {}
    status_ok = str(bundle.get("status", "")) == "ok"
    return {
        "passed": bool(status_ok and not missing_codes and not errored),
        "status": str(bundle.get("status", "")),
        "path": str(path),
        "missing_codes": missing_codes,
        "errors": errored,
    }


def common_sessions(coverage: pd.DataFrame) -> list[str]:
    if coverage.empty:
        return []
    good = coverage[pd.to_numeric(coverage["rth_rows"], errors="coerce").fillna(0) >= 120].copy()
    sets = [set(group["session_date"].astype(str).tolist()) for _symbol, group in good.groupby("symbol")]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def build_checks(
    *,
    symbol_reports: dict[str, dict[str, Any]],
    bundle_report: dict[str, Any],
    common_rth_sessions: list[str],
    min_common_rth_sessions: int,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for symbol, report in symbol_reports.items():
        add_check(checks, f"{symbol}:csv_exists", bool(report.get("csv_exists")), str(report.get("csv_path", "")))
        add_check(checks, f"{symbol}:source_map_exists", bool(report.get("source_map_exists")), str(report.get("source_map_path", "")))
        add_check(checks, f"{symbol}:manifest_exists", bool(report.get("manifest_exists")), str(report.get("manifest_path", "")))
        add_check(checks, f"{symbol}:timestamp_parse", int(report.get("timestamp_parse_failures", 1)) == 0, str(report.get("timestamp_parse_failures", "")))
        add_check(checks, f"{symbol}:duplicate_timestamps", int(report.get("duplicate_timestamps", 1)) == 0, str(report.get("duplicate_timestamps", "")))
        add_check(checks, f"{symbol}:invalid_ohlc", int(report.get("invalid_ohlc_rows", 1)) == 0, str(report.get("invalid_ohlc_rows", "")))
        add_check(checks, f"{symbol}:market_window_0400_2000", int(report.get("outside_market_window_rows", 1)) == 0, str(report.get("outside_market_window_rows", "")))
        add_check(checks, f"{symbol}:manifest_matches_csv", bool(report.get("manifest", {}).get("passed")), str(report.get("manifest", {})))
        add_check(checks, f"{symbol}:source_map_matches_csv", bool(report.get("source_map", {}).get("passed")), str(report.get("source_map", {})))
        add_check(checks, f"{symbol}:rth_sessions", bool(report.get("passed")), f"rth_sessions_ge_120={report.get('rth_sessions_ge_120', '')}")
    add_check(checks, "bundle_manifest_ok", bool(bundle_report.get("passed")), str(bundle_report))
    add_check(
        checks,
        "common_rth_sessions",
        len(common_rth_sessions) >= int(min_common_rth_sessions),
        f"{len(common_rth_sessions)} >= {int(min_common_rth_sessions)}",
    )
    return checks


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "status": "pass" if passed else "fail", "detail": detail})


def write_outputs(args: argparse.Namespace, audit: dict[str, Any]) -> tuple[Path, Path]:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    coverage = audit.pop("_coverage")
    json_path = out_dir / "futu_training_data_quality.json"
    md_path = out_dir / "futu_training_data_quality.md"
    coverage_path = out_dir / "futu_training_session_coverage.csv"
    coverage.to_csv(coverage_path, index=False)
    audit["artifacts"] = {"coverage": str(coverage_path)}
    json_path.write_text(json.dumps(to_jsonable(audit), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(audit), encoding="utf-8")
    return json_path, md_path


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# TQQQ Futu-Native Training Data Quality",
        "",
        f"- generated_at_utc: `{audit['generated_at_utc']}`",
        f"- decision: `{audit['decision']}`",
        f"- passed: `{audit['passed']}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in audit["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Symbols", ""])
    lines.append("| symbol | passed | rows | first | last | rth sessions | duplicate ts | invalid ohlc | outside 04:00-20:00 |")
    lines.append("|---|---:|---:|---|---|---:|---:|---:|---:|")
    for symbol, row in audit["symbols"].items():
        lines.append(
            f"| `{symbol}` | {row.get('passed')} | {row.get('rows', '')} | `{row.get('first_timestamp', '')}` | "
            f"`{row.get('last_timestamp', '')}` | {row.get('rth_sessions_ge_120', '')} | "
            f"{row.get('duplicate_timestamps', '')} | {row.get('invalid_ohlc_rows', '')} | "
            f"{row.get('outside_market_window_rows', '')} |"
        )
    failed = [check for check in audit["checks"] if check["status"] != "pass"]
    if failed:
        lines.extend(["", "## Failed Checks", ""])
        for check in failed:
            lines.append(f"- `{check['name']}`: {check['detail']}")
    lines.extend(["", "## Artifacts", ""])
    for key, value in audit.get("artifacts", {}).items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- PASS means the Futu-native CSV/source/manifest set is internally consistent and has enough common RTH sessions for retraining.",
            "- FAIL means do not rebuild research artifacts from this dataset until the failed checks are resolved.",
        ]
    )
    return "\n".join(lines) + "\n"


def safe_float(value: Any) -> float:
    try:
        if pd.isna(value):
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if pd.isna(value) if not isinstance(value, (str, bytes, bool, int)) else False:
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def main() -> int:
    args = parse_args()
    audit = build_audit(args)
    json_path, md_path = write_outputs(args, audit)
    print(json.dumps({"audit": str(json_path), "report": str(md_path), "decision": audit["decision"]}, indent=2))
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
