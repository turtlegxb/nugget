from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from scripts.run_tqqq_futu_sim_executor import (
    BROKER_MUTATION_CSV_COLUMNS,
    DEFAULT_PAPER_POLICY,
    DEFAULT_STRATEGY_LABEL,
    append_ledger,
    build_plan,
    current_ny_date,
    enforce_environment_safety,
    frame_with_columns,
    plan_submit_block_count,
    plan_submit_block_reasons,
)


def test_append_ledger_writes_stable_header_when_no_mutation_rows(tmp_path):
    ledger = tmp_path / "futu_real_local_ledger.csv"

    append_ledger(ledger, [], [], [])

    frame = pd.read_csv(ledger)
    assert list(frame.columns) == BROKER_MUTATION_CSV_COLUMNS
    assert frame.empty


def test_frame_with_columns_preserves_required_order_and_extra_fields():
    frame = frame_with_columns(
        [{"action": "place_order", "ret": 0, "futu_order_id": "123"}],
        BROKER_MUTATION_CSV_COLUMNS,
    )

    assert list(frame.columns[: len(BROKER_MUTATION_CSV_COLUMNS)]) == BROKER_MUTATION_CSV_COLUMNS
    assert frame.loc[0, "action"] == "place_order"
    assert frame.loc[0, "futu_order_id"] == "123"


def test_real_entry_mutation_requires_positive_max_submit_orders():
    args = argparse.Namespace(
        trd_env="REAL",
        real_preflight=False,
        allow_non_today_submit=False,
        include_future_signals=False,
        allow_multiple_active_orders=False,
        place_orders=True,
        cancel_open=False,
        cancel_stale_entries=False,
        place_exit_orders=False,
        max_submit_orders=0,
        i_understand_real_money=True,
        real_trading_confirmation="I_ACCEPT_REAL_TQQQ_TRADING",
        acc_id=12345,
    )

    with pytest.raises(SystemExit, match="REAL entry mutation requires --max-submit-orders greater than 0"):
        enforce_environment_safety(args)


def test_build_plan_applies_max_submit_orders_after_expiry_filter(tmp_path):
    now = datetime.now(UTC)
    probe = tmp_path / "candidates.csv"
    pd.DataFrame(
        [
            {
                "strategy_label": DEFAULT_STRATEGY_LABEL,
                "paper_policy": DEFAULT_PAPER_POLICY,
                "session_date": current_ny_date(),
                "signal_time": (now - timedelta(minutes=30)).isoformat(),
                "signal_index": 10,
                "side": "long",
                "paper_limit_price": 50.0,
                "estimated_intended_qty": 100,
                "entry_timeout_bars": 1,
            },
            {
                "strategy_label": DEFAULT_STRATEGY_LABEL,
                "paper_policy": DEFAULT_PAPER_POLICY,
                "session_date": current_ny_date(),
                "signal_time": (now - timedelta(seconds=30)).isoformat(),
                "signal_index": 20,
                "side": "long",
                "paper_limit_price": 51.0,
                "estimated_intended_qty": 100,
                "entry_timeout_bars": 10,
            },
        ]
    ).to_csv(probe, index=False)
    args = argparse.Namespace(
        probe=probe,
        strategy_label=DEFAULT_STRATEGY_LABEL,
        paper_policy=DEFAULT_PAPER_POLICY,
        session_date=current_ny_date(),
        include_future_signals=False,
        code="US.TQQQ",
        order_session="RTH",
        max_submit_orders=1,
        commission_per_share_side=0.03,
        daily_loss_limit=500.0,
        initial_capital=20000.0,
        execution_policy="best-score-per-signal",
    )

    plan = build_plan(args)

    assert plan_submit_block_count(plan, "blocked_by_entry_timeout_elapsed") == 1
    assert plan_submit_block_count(plan, "blocked_by_max_submit_orders") == 0
    assert plan_submit_block_reasons(plan) == {"blocked_by_entry_timeout_elapsed": 1}
    eligible = plan[plan["submit_eligible"].astype(bool)]
    assert eligible["signal_index"].tolist() == [20]
