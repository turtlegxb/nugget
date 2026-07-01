from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.audit_tqqq_futu_training_data_quality import build_audit


SYMBOLS = ["TQQQ", "QQQ"]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sample_rows(*, outside_window: bool = False) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if outside_window:
        rows.append(
            {
                "timestamp": "2026-06-05T07:59:00+0000",
                "open": 80.0,
                "high": 80.1,
                "low": 79.9,
                "close": 80.0,
                "volume": 10,
            }
        )
    for minute in range(570, 570 + 120):
        hour = minute // 60
        minute_of_hour = minute % 60
        rows.append(
            {
                "timestamp": f"2026-06-05T{hour + 4:02d}:{minute_of_hour:02d}:00+0000",
                "open": 80.0,
                "high": 80.1,
                "low": 79.9,
                "close": 80.0,
                "volume": 100,
            }
        )
    return rows


def write_symbol_set(tmp_path: Path, *, outside_window_symbol: str = "") -> Path:
    training = tmp_path / "training"
    bundle_symbols: dict[str, object] = {}
    for symbol in SYMBOLS:
        rows = sample_rows(outside_window=symbol == outside_window_symbol)
        lower = symbol.lower()
        csv_path = training / f"{lower}_1m_730d_futu.csv"
        sources_path = training / f"{lower}_1m_730d_futu_sources.csv"
        manifest_path = training / f"{lower}_1m_730d_futu_manifest.json"
        write_csv(csv_path, rows)
        write_csv(
            sources_path,
            [
                {
                    "timestamp": row["timestamp"],
                    "source": "futu_history_1m",
                    "source_symbol": f"US.{symbol}",
                    "source_path": str(csv_path),
                }
                for row in rows
            ],
        )
        write_json(
            manifest_path,
            {
                "status": "ok",
                "bars": len(rows),
                "output_path": str(csv_path),
                "chunks_total": 1,
                "chunks_ok": 1,
                "chunks_error": 0,
                "chunks_empty": 0,
            },
        )
        bundle_symbols[f"US.{symbol}"] = {"status": "ok", "bars": len(rows), "output_path": str(csv_path)}
    bundle_path = training / "tqqq_futu_1m_730d_bundle_manifest.json"
    write_json(bundle_path, {"status": "ok", "symbols": bundle_symbols, "errors": {}})
    return training


def args_for(training: Path, tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        codes=",".join(SYMBOLS),
        training_dir=training,
        bundle_manifest=training / "tqqq_futu_1m_730d_bundle_manifest.json",
        out_dir=tmp_path / "out",
        min_rth_sessions=1,
        min_common_rth_sessions=1,
    )


def test_futu_training_data_quality_passes_consistent_sample(tmp_path: Path) -> None:
    training = write_symbol_set(tmp_path)

    audit = build_audit(args_for(training, tmp_path))

    assert audit["decision"] == "PASS"
    assert audit["summary"]["common_rth_sessions"] == 1
    assert audit["symbols"]["TQQQ"]["rth_sessions_ge_120"] == 1


def test_futu_training_data_quality_fails_outside_market_window(tmp_path: Path) -> None:
    training = write_symbol_set(tmp_path, outside_window_symbol="TQQQ")

    audit = build_audit(args_for(training, tmp_path))

    assert audit["decision"] == "FAIL"
    assert audit["symbols"]["TQQQ"]["outside_market_window_rows"] == 1
    failed = {check["name"] for check in audit["checks"] if check["status"] == "fail"}
    assert "TQQQ:market_window_0400_2000" in failed
