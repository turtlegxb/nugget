from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from scripts.audit_limit_order_context_stability import select_candidates, stability_metrics


def trade(session_date: str, net_pnl: float) -> SimpleNamespace:
    return SimpleNamespace(session_date=session_date, net_pnl=net_pnl)


def candidate(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "filter_key": "candidate-a",
        "filter_spec": "base",
        "target_points": 20.0,
        "stop_points": 24.0,
        "max_hold_minutes": 5,
        "signal_count": 100,
        "positive_all_scenarios": True,
        "full_conservative_formal_pass": True,
        "full_conservative_all_trades": 100,
        "full_conservative_all_win_rate": 0.62,
        "full_conservative_all_avg_net_pnl": 1.5,
        "full_conservative_validation_win_rate": 0.65,
        "full_conservative_validation_avg_net_pnl": 2.0,
        "full_conservative_recent_total_net_pnl": 42.0,
        "min_all_scenario_avg_net_pnl": 1.0,
    }
    base.update(overrides)
    return base


def test_stability_metrics_scores_monthly_path() -> None:
    metrics, monthly = stability_metrics(
        candidate(),
        [
            trade("2026-01-02", 42.7),
            trade("2026-01-03", -53.3),
            trade("2026-02-04", 42.7),
            trade("2026-03-05", 42.7),
        ],
    )

    assert metrics["trades"] == 4
    assert metrics["wins"] == 3
    assert metrics["win_rate"] == 0.75
    assert metrics["active_months"] == 3
    assert metrics["positive_months"] == 2
    assert metrics["negative_months"] == 1
    assert metrics["worst_month_net_pnl"] == -10.6
    assert metrics["best_month_net_pnl"] == 42.7
    assert metrics["median_month_net_pnl"] == 42.7
    assert metrics["largest_positive_month_share"] == 0.5

    assert [row["month"] for row in monthly] == ["2026-01", "2026-02", "2026-03"]
    assert monthly[0]["trades"] == 2
    assert monthly[0]["net_pnl"] == -10.6


def test_select_candidates_keeps_positive_or_formal_rows_and_sorts() -> None:
    frame = pd.DataFrame(
        [
            candidate(
                filter_key="low-trade",
                full_conservative_all_trades=79,
                full_conservative_all_avg_net_pnl=99.0,
            ),
            candidate(
                filter_key="positive-all",
                positive_all_scenarios=True,
                full_conservative_formal_pass=False,
                full_conservative_all_avg_net_pnl=1.0,
            ),
            candidate(
                filter_key="formal",
                positive_all_scenarios=False,
                full_conservative_formal_pass=True,
                full_conservative_all_avg_net_pnl=0.5,
            ),
            candidate(
                filter_key="avg-only",
                positive_all_scenarios=False,
                full_conservative_formal_pass=False,
                full_conservative_all_avg_net_pnl=3.0,
            ),
            candidate(
                filter_key="negative",
                positive_all_scenarios=False,
                full_conservative_formal_pass=False,
                full_conservative_all_avg_net_pnl=-1.0,
            ),
        ]
    )

    selected = select_candidates(frame, max_candidates=10, min_trades=80)

    assert [row["filter_key"] for row in selected] == ["formal", "positive-all", "avg-only"]
