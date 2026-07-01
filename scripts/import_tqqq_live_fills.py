from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROBE = ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_paper_logger_v1/paper_order_probe.csv"
DEFAULT_IMPORT = ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_paper_logger_v1/live_fill_import_template.csv"
DEFAULT_AUDIT_DIR = ROOT_DIR / "data/research/tqqq_extended_path_blend_lowdd_live_fill_import_v1"
DEFAULT_REFRESH_SCRIPT = ROOT_DIR / "scripts/refresh_tqqq_strategy_state.py"
DEFAULT_REFRESH_SUMMARY = ROOT_DIR / "data/research/tqqq_strategy_refresh_v1/refresh_summary.json"
DEFAULT_REFRESH_REPORT = ROOT_DIR / "data/research/tqqq_strategy_refresh_v1/refresh_report.md"

KEY_COLUMNS = ("paper_policy", "session_date", "signal_index")
OPTIONAL_KEY_COLUMNS = (
    "strategy_label",
    "signal_time",
    "side",
    "paper_limit_price",
    "estimated_intended_qty",
    "wf_ext_open_path_gate",
    "wf_ext_open_path_gate_downscaled",
)
LIVE_COLUMNS = (
    "live_broker_order_id",
    "live_submitted_at",
    "live_intended_qty",
    "live_submitted_qty",
    "live_submitted_limit_price",
    "live_status",
    "live_touched_observed",
    "live_filled_qty",
    "live_avg_fill_price",
    "live_first_fill_at",
    "live_last_fill_at",
    "live_cancel_at",
    "live_cancel_reason",
    "live_notes",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import broker/paper live fill updates into the TQQQ paper order probe.")
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--import-csv", type=Path, default=DEFAULT_IMPORT)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--create-template", action="store_true")
    parser.add_argument(
        "--template-policy",
        default="",
        help="When creating a template, include only this comma-separated paper_policy list.",
    )
    parser.add_argument("--write", action="store_true", help="Actually update the probe CSV. Default is dry-run.")
    parser.add_argument("--refresh", action="store_true", help="Run strategy refresh after a successful write.")
    parser.add_argument(
        "--refresh-script",
        type=Path,
        default=DEFAULT_REFRESH_SCRIPT,
        help="Refresh script to run when --refresh and --write are supplied.",
    )
    parser.add_argument("--refresh-summary", type=Path, default=DEFAULT_REFRESH_SUMMARY)
    parser.add_argument("--refresh-report", type=Path, default=DEFAULT_REFRESH_REPORT)
    parser.add_argument("--allow-overwrite", action="store_true", help="Allow nonblank live_* values to be replaced.")
    args = parser.parse_args(argv)

    args.audit_dir.mkdir(parents=True, exist_ok=True)
    if args.create_template:
        template = build_template(args.probe, args.template_policy)
        args.import_csv.parent.mkdir(parents=True, exist_ok=True)
        template.to_csv(args.import_csv, index=False)
        summary = {
            "mode": "create_template",
            "template": str(args.import_csv),
            "rows": int(len(template)),
            "columns": list(template.columns),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    probe = pd.read_csv(args.probe)
    updates = pd.read_csv(args.import_csv)
    probe = ensure_live_columns(probe)
    updates = normalize_updates(updates)
    updated_probe, row_audit = apply_updates(
        probe=probe,
        updates=updates,
        allow_overwrite=bool(args.allow_overwrite),
    )
    summary = summarize(row_audit, args)

    row_audit_path = args.audit_dir / "live_fill_import_row_audit.csv"
    summary_json_path = args.audit_dir / "live_fill_import_summary.json"
    report_path = args.audit_dir / "live_fill_import_report.md"
    row_audit.to_csv(row_audit_path, index=False)
    summary["outputs"] = {
        "row_audit": str(row_audit_path),
        "summary_json": str(summary_json_path),
        "report": str(report_path),
    }

    if args.write:
        if summary["error_rows"] > 0:
            raise RuntimeError(f"Refusing to write because {summary['error_rows']} import rows have errors.")
        backup_path = backup_probe(args.probe)
        updated_probe.to_csv(args.probe, index=False)
        summary["write_status"] = "written"
        summary["backup_path"] = str(backup_path)
    else:
        summary["write_status"] = "dry_run"
        summary["backup_path"] = ""

    if args.refresh and args.write:
        refresh_result = run_refresh(args)
        summary["refresh"] = refresh_result
    elif args.refresh:
        summary["refresh"] = {"skipped": True, "reason": "refresh requires --write"}
    else:
        summary["refresh"] = {"skipped": True, "reason": "not requested"}

    summary_json_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_template(probe_path: Path, template_policy: str = "") -> pd.DataFrame:
    probe = pd.read_csv(probe_path)
    policies = [item.strip() for item in template_policy.split(",") if item.strip()]
    if policies:
        if "paper_policy" not in probe.columns:
            raise ValueError("Probe is missing paper_policy, cannot apply --template-policy.")
        probe = probe[probe["paper_policy"].astype(str).isin(policies)].copy()
        if probe.empty:
            raise ValueError(f"No probe rows matched --template-policy={template_policy!r}.")
    columns = list(KEY_COLUMNS) + list(OPTIONAL_KEY_COLUMNS) + list(LIVE_COLUMNS)
    available = [column for column in columns if column in probe.columns or column in LIVE_COLUMNS]
    template = probe[available[: len(KEY_COLUMNS) + len(OPTIONAL_KEY_COLUMNS)]].copy()
    for column in LIVE_COLUMNS:
        template[column] = ""
    return template


def ensure_live_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in LIVE_COLUMNS:
        if column not in out.columns:
            out[column] = ""
        out[column] = out[column].astype("object")
    missing = sorted(set(KEY_COLUMNS) - set(out.columns))
    if missing:
        raise ValueError(f"Probe is missing key columns: {missing}")
    return out


def normalize_updates(updates: pd.DataFrame) -> pd.DataFrame:
    missing_keys = sorted(set(KEY_COLUMNS) - set(updates.columns))
    if missing_keys:
        raise ValueError(f"Import CSV is missing key columns: {missing_keys}")
    live_present = [column for column in LIVE_COLUMNS if column in updates.columns]
    if not live_present:
        raise ValueError(f"Import CSV must include at least one live column from: {LIVE_COLUMNS}")
    out = updates.copy()
    out["session_date"] = out["session_date"].astype(str)
    out["signal_index"] = pd.to_numeric(out["signal_index"], errors="raise").astype(int)
    out["paper_policy"] = out["paper_policy"].astype(str)
    for column in LIVE_COLUMNS:
        if column not in out.columns:
            out[column] = ""
    return out


def apply_updates(
    *,
    probe: pd.DataFrame,
    updates: pd.DataFrame,
    allow_overwrite: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = probe.copy()
    key_to_indices: dict[tuple[str, str, int], list[int]] = {}
    for idx, row in out.iterrows():
        key_to_indices.setdefault(key_tuple(row), []).append(idx)
    seen_update_keys: set[tuple[str, str, int]] = set()
    audit_rows: list[dict[str, Any]] = []

    for import_row_index, row in updates.iterrows():
        key = key_tuple(row)
        errors: list[str] = []
        warnings: list[str] = []
        changed: list[str] = []
        if key in seen_update_keys:
            errors.append("duplicate_import_key")
        seen_update_keys.add(key)
        matches = key_to_indices.get(key, [])
        if len(matches) == 0:
            errors.append("no_matching_probe_row")
        elif len(matches) > 1:
            errors.append("multiple_matching_probe_rows")
        if not any(is_nonblank(row.get(column)) for column in LIVE_COLUMNS):
            warnings.append("no_live_values_supplied")

        if not errors and matches:
            target = matches[0]
            optional_mismatches = compare_optional_fields(out.loc[target], row)
            warnings.extend(optional_mismatches)
            for column in LIVE_COLUMNS:
                new_value = row.get(column)
                if not is_nonblank(new_value):
                    continue
                old_value = out.at[target, column]
                if is_nonblank(old_value) and str(old_value) != str(new_value) and not allow_overwrite:
                    errors.append(f"overwrite_blocked:{column}")
                    continue
                out.at[target, column] = new_value
                changed.append(column)

        status = "error" if errors else ("updated" if changed else "noop")
        audit_rows.append(
            {
                "import_row_index": int(import_row_index),
                "paper_policy": key[0],
                "session_date": key[1],
                "signal_index": key[2],
                "status": status,
                "changed_columns": "|".join(changed),
                "warnings": "|".join(warnings),
                "errors": "|".join(errors),
            }
        )
    return out, pd.DataFrame(audit_rows)


def compare_optional_fields(probe_row: pd.Series, import_row: pd.Series) -> list[str]:
    warnings: list[str] = []
    for column in OPTIONAL_KEY_COLUMNS:
        if column not in import_row.index or not is_nonblank(import_row.get(column)):
            continue
        if column not in probe_row.index:
            continue
        probe_value = probe_row.get(column)
        import_value = import_row.get(column)
        if column in {"paper_limit_price", "estimated_intended_qty"}:
            try:
                if abs(float(probe_value) - float(import_value)) > 1e-6:
                    warnings.append(f"optional_mismatch:{column}")
            except Exception:
                warnings.append(f"optional_mismatch:{column}")
        elif column == "wf_ext_open_path_gate_downscaled":
            if str(probe_value).strip().lower() != str(import_value).strip().lower():
                warnings.append(f"optional_mismatch:{column}")
        elif str(probe_value) != str(import_value):
            warnings.append(f"optional_mismatch:{column}")
    return warnings


def summarize(row_audit: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    status_counts = row_audit["status"].value_counts().to_dict() if not row_audit.empty else {}
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "probe": str(args.probe),
        "import_csv": str(args.import_csv),
        "write_requested": bool(args.write),
        "allow_overwrite": bool(args.allow_overwrite),
        "import_rows": int(len(row_audit)),
        "updated_rows": int(status_counts.get("updated", 0)),
        "noop_rows": int(status_counts.get("noop", 0)),
        "error_rows": int(status_counts.get("error", 0)),
        "status_counts": status_counts,
    }


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Live Fill Import Report",
        "",
        "## Summary",
        "",
        f"- generated at: `{summary['generated_at']}`",
        f"- write status: `{summary['write_status']}`",
        f"- import rows: {summary['import_rows']}",
        f"- updated rows: {summary['updated_rows']}",
        f"- noop rows: {summary['noop_rows']}",
        f"- error rows: {summary['error_rows']}",
        f"- allow overwrite: `{summary['allow_overwrite']}`",
        f"- backup path: `{summary.get('backup_path', '')}`",
        "",
        "## Read",
        "",
        "- Default mode is dry-run. Use `--write` only after the row audit is clean.",
        "- Matching key is `paper_policy + session_date + signal_index`.",
        "- Optional fields such as `signal_time`, `side`, and `paper_limit_price` are checked as warnings, not matching keys.",
        "- Existing nonblank `live_*` values are protected unless `--allow-overwrite` is supplied.",
        "- Use `--refresh` with `--write` to immediately rebuild the live fill audit and strategy package.",
        "",
        "## Files",
        "",
        f"- row audit: `{summary['outputs']['row_audit']}`",
        f"- summary JSON: `{summary['outputs']['summary_json']}`",
        f"- report: `{summary['outputs']['report']}`",
    ]
    if isinstance(summary.get("refresh"), dict) and not summary["refresh"].get("skipped"):
        lines.append(f"- refresh summary: `{summary['refresh'].get('summary_json', '')}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def backup_probe(probe: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = probe.with_name(f"{probe.stem}.backup_{stamp}{probe.suffix}")
    shutil.copy2(probe, backup)
    return backup


def run_refresh(args: argparse.Namespace) -> dict[str, Any]:
    command = [sys.executable, str(args.refresh_script)]
    result = subprocess.run(command, cwd=ROOT_DIR, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Refresh failed: {result.stderr}")
    return {
        "cmd": command,
        "returncode": result.returncode,
        "stdout_tail": tail_text(result.stdout),
        "stderr_tail": tail_text(result.stderr),
        "summary_json": str(args.refresh_summary),
        "report": str(args.refresh_report),
    }


def key_tuple(row: pd.Series) -> tuple[str, str, int]:
    return (
        str(row["paper_policy"]),
        str(row["session_date"]),
        int(row["signal_index"]),
    )


def is_nonblank(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    return str(value).strip() != ""


def tail_text(text: str, limit: int = 4000) -> str:
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


if __name__ == "__main__":
    raise SystemExit(main())
