from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from scripts.build_tqqq_aux_context_orders import (
    build_aux_rth_features,
    build_tqqq_rth_features,
    enrich_order_chunk,
)


def write_bars(path: Path, closes: list[float]) -> None:
    rows = []
    for index, close in enumerate(closes):
        minute = 30 + index
        rows.append(
            {
                "timestamp": f"2026-06-05T13:{minute:02d}:00+0000",
                "open": 100.0,
                "high": [101.0, 120.0, 200.0][index],
                "low": [99.0, 90.0, 50.0][index],
                "close": close,
                "volume": 1000 + index,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_aux_context_uses_running_rth_close_position(tmp_path: Path) -> None:
    qqq_path = tmp_path / "qqq.csv"
    write_bars(qqq_path, [100.0, 110.0, 150.0])

    features = build_aux_rth_features("qqq", qqq_path)

    second = features.iloc[1]
    assert second["_signal_dt"].isoformat() == "2026-06-05T13:31:00+00:00"
    assert math.isclose(second["qqq_close_pos"], (110.0 - 90.0) / (120.0 - 90.0))
    assert not math.isclose(second["qqq_close_pos"], (110.0 - 50.0) / (200.0 - 50.0))


def test_enrich_order_chunk_merges_asof_backward_and_keeps_self_features(tmp_path: Path) -> None:
    tqqq_path = tmp_path / "tqqq.csv"
    qqq_path = tmp_path / "qqq.csv"
    uvxy_path = tmp_path / "uvxy.csv"
    write_bars(tqqq_path, [100.0, 110.0, 120.0])
    write_bars(qqq_path, [100.0, 105.0, 130.0])
    write_bars(uvxy_path, [50.0, 49.0, 80.0])

    orders = pd.DataFrame(
        [
            {
                "session_date": "2026-06-05",
                "signal_time": "2026-06-05T13:31:30+0000",
                "entry_limit": 109.0,
            }
        ]
    )

    enriched = enrich_order_chunk(
        orders,
        self_context=build_tqqq_rth_features(tqqq_path),
        aux_by_symbol={
            "qqq": build_aux_rth_features("qqq", qqq_path),
            "uvxy": build_aux_rth_features("uvxy", uvxy_path),
        },
        tolerance_seconds=120,
    )

    row = enriched.iloc[0]
    assert math.isclose(row["tqqq_asof_lag_seconds"], 30.0)
    assert math.isclose(row["qqq_asof_lag_seconds"], 30.0)
    assert math.isclose(row["uvxy_asof_lag_seconds"], 30.0)
    assert math.isclose(row["session_move_pct"], 0.10)
    assert math.isclose(row["prev_5_move_pct"], 0.10)
    assert math.isclose(row["qqq_session_move_pct"], 0.05)
    assert math.isclose(row["uvxy_session_move_pct"], -0.51)
    assert math.isclose(row["x_risk_on_session"], 0.56)
