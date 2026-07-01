#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_OUT_ROOT = ROOT_DIR / "data/live/tqqq_paper"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check one TQQQ daily live-paper output directory.")
    parser.add_argument("--session-date", default=datetime.now(NY_TZ).date().isoformat())
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--min-bars", type=int, default=1)
    parser.add_argument("--require-live-signals", action="store_true", default=True)
    parser.add_argument("--allow-open-at-close", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def read_csv_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    try:
        return int(len(pd.read_csv(path)))
    except Exception:
        return 0


def read_jsonl_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    rows = 0
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows += 1
    except Exception:
        return 0
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    except Exception:
        return []
    return rows


def status(pass_: bool, detail: str) -> dict[str, Any]:
    return {"pass": bool(pass_), "detail": detail}


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.out_root) / str(args.session_date)
    session_date = str(args.session_date)
    paths = {
        "summary": out_dir / f"paper_summary_{session_date}.json",
        "report": out_dir / f"paper_report_{session_date}.md",
        "state": out_dir / f"paper_state_{session_date}.json",
        "bars": out_dir / f"futu_sub_1m_bars_{session_date}.csv",
        "events": out_dir / f"paper_events_{session_date}.jsonl",
        "calc": out_dir / f"calc_logs_{session_date}.jsonl",
        "signals": out_dir / f"live_signal_candidates_{session_date}.csv",
        "orders": out_dir / f"paper_orders_{session_date}.csv",
        "trades": out_dir / f"paper_trades_{session_date}.csv",
        "manifest": out_dir / f"daily_run_manifest_{session_date}.json",
    }
    summary = read_json(paths["summary"])
    state = read_json(paths["state"])
    manifest = read_json(paths["manifest"])
    calc_events = read_jsonl(paths["calc"])
    counts = {
        "bars_rows": read_csv_rows(paths["bars"]),
        "event_rows": read_jsonl_rows(paths["events"]),
        "calc_rows": read_jsonl_rows(paths["calc"]),
        "signal_rows": read_csv_rows(paths["signals"]),
        "order_rows": read_csv_rows(paths["orders"]),
        "trade_rows": read_csv_rows(paths["trades"]),
    }
    checks: dict[str, dict[str, Any]] = {}
    checks["out_dir_exists"] = status(out_dir.exists(), str(out_dir))
    for name in ("summary", "report", "state", "bars", "events", "calc", "manifest"):
        checks[f"{name}_exists"] = status(paths[name].exists(), str(paths[name]))
    checks["summary_parse"] = status(bool(summary), str(paths["summary"]))
    checks["state_parse"] = status(bool(state), str(paths["state"]))
    checks["manifest_parse"] = status(bool(manifest), str(paths["manifest"]))
    checks["manifest_mode"] = status(str(manifest.get("mode", "")) == "live", str(manifest.get("mode", "")))
    checks["manifest_session_date"] = status(
        str(manifest.get("session_date", "")) == session_date,
        str(manifest.get("session_date", "")),
    )
    checks["live_signals_enabled"] = status(
        (not args.require_live_signals) or bool(summary.get("live_signals_enabled")),
        str(summary.get("live_signals_enabled")),
    )
    checks["bars_seen"] = status(
        int(summary.get("bars_seen", 0) or 0) >= int(args.min_bars),
        str(summary.get("bars_seen", 0)),
    )
    checks["bars_file_rows"] = status(counts["bars_rows"] >= int(args.min_bars), str(counts["bars_rows"]))
    checks["calc_log_events"] = status(
        int(summary.get("calc_log_events", 0) or 0) == counts["calc_rows"] and counts["calc_rows"] > 0,
        f"summary={summary.get('calc_log_events', 0)} file={counts['calc_rows']}",
    )
    if bool(summary.get("require_live_model_bundle")):
        ready_events = [row for row in calc_events if row.get("type") == "live_signal_engine_ready"]
        loaded = bool(ready_events and ready_events[-1].get("model_bundle_loaded"))
        checks["model_bundle_loaded"] = status(
            loaded,
            f"ready_events={len(ready_events)} model_bundle_loaded={ready_events[-1].get('model_bundle_loaded') if ready_events else ''}",
        )
    checks["live_signal_rows"] = status(
        int(summary.get("live_signal_rows", 0) or 0) == counts["signal_rows"],
        f"summary={summary.get('live_signal_rows', 0)} file={counts['signal_rows']}",
    )
    checks["order_events"] = status(
        int(summary.get("order_events", 0) or 0) == counts["order_rows"],
        f"summary={summary.get('order_events', 0)} file={counts['order_rows']}",
    )
    checks["closed_trades"] = status(
        int(summary.get("closed_trades", 0) or 0) == counts["trade_rows"],
        f"summary={summary.get('closed_trades', 0)} file={counts['trade_rows']}",
    )
    open_positions = int(summary.get("open_positions", 0) or 0)
    pending_orders = int(summary.get("pending_orders", 0) or 0)
    checks["flat_at_end"] = status(
        bool(args.allow_open_at_close) or (open_positions == 0 and pending_orders == 0),
        f"open_positions={open_positions} pending_orders={pending_orders}",
    )
    checks["state_matches_summary_daily_net"] = status(
        round(float(state.get("daily_net", 0.0) or 0.0), 6) == round(float(summary.get("daily_net", 0.0) or 0.0), 6),
        f"state={state.get('daily_net')} summary={summary.get('daily_net')}",
    )

    passed = all(item["pass"] for item in checks.values())
    result = {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "session_date": session_date,
        "out_dir": str(out_dir),
        "passed": passed,
        "counts": counts,
        "summary": {
            "bars_seen": summary.get("bars_seen", 0),
            "live_signal_rows": summary.get("live_signal_rows", 0),
            "calc_log_events": summary.get("calc_log_events", 0),
            "order_events": summary.get("order_events", 0),
            "closed_trades": summary.get("closed_trades", 0),
            "daily_net": summary.get("daily_net", 0),
            "open_positions": summary.get("open_positions", 0),
            "pending_orders": summary.get("pending_orders", 0),
            "require_live_model_bundle": summary.get("require_live_model_bundle", False),
            "live_model_bundle": summary.get("live_model_bundle", ""),
            "manifest": str(paths["manifest"]),
        },
        "checks": checks,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"daily_check_{session_date}.json"
    md_path = out_dir / f"daily_check_{session_date}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# TQQQ Daily Live-Paper Check",
        "",
        f"- session_date: `{session_date}`",
        f"- out_dir: `{out_dir}`",
        f"- passed: `{passed}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in result["summary"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Checks", ""])
    for key, item in checks.items():
        mark = "PASS" if item["pass"] else "FAIL"
        lines.append(f"- {mark} `{key}`: {item['detail']}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
