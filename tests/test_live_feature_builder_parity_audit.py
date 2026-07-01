from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_tqqq_live_feature_builder_parity import compare_feature_frames
from scripts import run_tqqq_futu_sub_paper_trade as live_runner


def base_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "signal_index": 35,
        "base_key": "snapback_limit|long|a",
        "variant": "a",
        "limit_price": 100.12,
        "entry_timeout_bars": 1,
        "minute": 605,
        "vwap_distance_pct": -0.01,
    }
    row.update(overrides)
    return row


def test_live_feature_builder_parity_passes_matching_frames() -> None:
    live = pd.DataFrame([base_row()])
    reference = pd.DataFrame([base_row()])

    summary, feature_rows, key_diff = compare_feature_frames(
        live,
        reference,
        ["minute", "entry_timeout_bars", "vwap_distance_pct"],
        tolerance=1e-8,
    )

    assert summary["passed"] is True
    assert summary["matched_rows"] == 1
    assert summary["key_diff_rows"] == 0
    assert key_diff.empty
    assert feature_rows["passed"].all()


def test_live_feature_builder_parity_fails_feature_drift() -> None:
    live = pd.DataFrame([base_row(vwap_distance_pct=-0.02)])
    reference = pd.DataFrame([base_row(vwap_distance_pct=-0.01)])

    summary, feature_rows, key_diff = compare_feature_frames(
        live,
        reference,
        ["minute", "entry_timeout_bars", "vwap_distance_pct"],
        tolerance=1e-8,
    )

    failed = feature_rows.set_index("feature")
    assert summary["passed"] is False
    assert summary["failed_features"] == 1
    assert key_diff.empty
    assert bool(failed.loc["vwap_distance_pct", "passed"]) is False
    assert failed.loc["vwap_distance_pct", "max_abs_diff"] == 0.01


def test_live_feature_builder_parity_fails_candidate_key_mismatch() -> None:
    live = pd.DataFrame([base_row(variant="b", base_key="snapback_limit|long|b")])
    reference = pd.DataFrame([base_row()])

    summary, feature_rows, key_diff = compare_feature_frames(
        live,
        reference,
        ["minute", "entry_timeout_bars", "vwap_distance_pct"],
        tolerance=1e-8,
    )

    assert summary["passed"] is False
    assert summary["key_diff_rows"] == 2
    assert len(key_diff) == 2
    assert feature_rows["compared_rows"].max() == 0


def live_args_for_gate(tmp_path, *, parity_passed: bool) -> argparse.Namespace:
    artifact = tmp_path / "artifact.json"
    parity = tmp_path / "parity.json"
    universe = tmp_path / "missing_universe.csv"
    artifact.write_text(json.dumps({"feature_columns": ["minute"], "allowed_universe": {}}), encoding="utf-8")
    parity.write_text(json.dumps({"passed": parity_passed, "decision": "PASS" if parity_passed else "FAIL"}), encoding="utf-8")
    return argparse.Namespace(
        session_date="2099-01-02",
        out_dir=tmp_path / "out",
        live_deployment_artifact=artifact,
        live_order_universe=universe,
        live_feature_parity_report=parity,
        require_live_feature_parity_pass=True,
        allow_unvalidated_live_feature_builder=False,
        live_bracket=live_runner.DEFAULT_LIVE_BRACKET,
        live_fill_through_cents=1.0,
        live_label_adverse_per_share=0.01,
        commission_per_share_side=0.03,
    )


def test_live_signal_engine_refuses_no_reference_when_parity_failed(tmp_path) -> None:
    args = live_args_for_gate(tmp_path, parity_passed=False)
    paths = live_runner.runtime_paths(tmp_path / "out", str(args.session_date))

    with pytest.raises(SystemExit, match="live feature parity has not passed"):
        live_runner.LiveSignalEngine(args, paths, load_models=False)

    calc_text = paths.calc_jsonl.read_text(encoding="utf-8")
    assert "live_feature_parity_gate_failed" in calc_text
    assert "parity_report_not_passed" in calc_text


def test_live_signal_engine_allows_no_reference_when_parity_passed(tmp_path) -> None:
    args = live_args_for_gate(tmp_path, parity_passed=True)
    paths = live_runner.runtime_paths(tmp_path / "out", str(args.session_date))

    engine = live_runner.LiveSignalEngine(args, paths, load_models=False)

    assert engine.live_feature_parity_gate["passed"] is True
    assert engine.live_feature_parity_gate["reason"] == "parity_report_passed"


def test_daily_paper_launchers_require_live_feature_parity_gate() -> None:
    root = Path(__file__).resolve().parents[1]
    current_strategy_dir = "tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"
    for rel_path in (
        "scripts/run_tqqq_daily_live_paper.sh",
        "scripts/run_tqqq_daily_futu_sim_paper.sh",
        "scripts/run_tqqq_daily_futu_real_trade.sh",
    ):
        text = (root / rel_path).read_text(encoding="utf-8")
        assert current_strategy_dir in text
        assert "--require-live-feature-parity-pass" in text
        assert "--live-feature-parity-report" in text
        assert "NUGGET_TQQQ_ALLOW_UNVALIDATED_LIVE_FEATURE_BUILDER" in text


def test_live_runner_defaults_use_current_futu_native_0088_strategy() -> None:
    current_strategy_dir = "tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"

    assert current_strategy_dir in str(live_runner.DEFAULT_ORDER_SHEET)
    assert current_strategy_dir in str(live_runner.DEFAULT_LIVE_ORDER_UNIVERSE)
    assert current_strategy_dir in str(live_runner.DEFAULT_LIVE_DEPLOYMENT_ARTIFACT)
    assert current_strategy_dir in str(live_runner.DEFAULT_LIVE_MODEL_BUNDLE)
    assert current_strategy_dir in str(live_runner.DEFAULT_LIVE_FEATURE_PARITY_REPORT)
    assert live_runner.DEFAULT_LIVE_HISTORY_DATA.name == "tqqq_1m_730d_futu.csv"
    assert live_runner.DEFAULT_STRATEGY_LABEL == "tqqq_smc_pctclip0088_baseline"
    assert live_runner.DEFAULT_LIVE_PROFILE == {
        "score_q": 0.882,
        "win_q": 0.300,
        "ev_q": 0.300,
        "mfe_q": 0.400,
        "mae_q": 0.520,
    }
    assert live_runner.DEFAULT_LIVE_LABEL_ADVERSE_PER_SHARE == 0.08
