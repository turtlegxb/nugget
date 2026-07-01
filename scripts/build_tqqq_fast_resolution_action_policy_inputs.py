from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SIGNALS = (
    ROOT_DIR
    / "data/research/tqqq_fast_resolution_ml_extended_retrain_focus_20260628_v1"
    / "selected_signals.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_fast_resolution_action_policy_inputs_20260628_v1"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a limit-order action universe from fast-resolution selected signals."
    )
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--selection", default="top1_floor0.55")
    parser.add_argument("--bracket", default="t1.00_s0.30_h55")
    parser.add_argument("--offset-cents", default="3,4,5,6")
    parser.add_argument("--entry-timeout-bars", default="1,2,3,4")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    signals = pd.read_csv(args.signals)
    signals["session_date"] = signals["session_date"].astype(str)
    signals = signals[
        signals["selection"].astype(str).eq(args.selection)
        & signals["bracket"].astype(str).eq(args.bracket)
    ].copy()
    if signals.empty:
        raise RuntimeError("No signals matched the requested selection and bracket.")

    offsets = parse_int_csv(args.offset_cents)
    timeouts = parse_int_csv(args.entry_timeout_bars)
    rows: list[dict[str, object]] = []
    base_key = f"fast_resolution_limit|long|{args.selection}|{args.bracket}"
    motif = "fast_resolution_limit"

    for signal in signals.to_dict("records"):
        side = str(signal.get("side", "long"))
        if side != "long":
            continue
        close = float(signal["close"])
        for offset in offsets:
            limit_price = round_cent(close - float(offset) / 100.0)
            for timeout in timeouts:
                variant = f"fastres_{args.selection.replace('.', 'p')}_off{offset:02d}c_to{timeout}"
                row = dict(signal)
                row.update(
                    {
                        "motif": motif,
                        "side": side,
                        "variant": variant,
                        "base_key": base_key,
                        "limit_price": limit_price,
                        "entry_timeout_bars": int(timeout),
                        "source_selection": str(signal["selection"]),
                        "source_bracket": str(signal["bracket"]),
                        "source_close": close,
                    }
                )
                rows.append(row)

    orders = pd.DataFrame(rows)
    orders = orders.sort_values(["session_date", "signal_index", "limit_price", "entry_timeout_bars"])
    orders_path = args.out_dir / "fast_resolution_action_policy_orders.csv"
    orders.to_csv(orders_path, index=False)

    seed = pd.DataFrame(
        [
            {
                "base_key": base_key,
                "motif": motif,
                "side": "long",
                "variant": "all_offsets_timeouts",
                "window_name": "all",
                "entry_start_minute": int(pd.to_numeric(signals["minute"], errors="coerce").min()),
                "entry_cutoff_minute": int(pd.to_numeric(signals["minute"], errors="coerce").max()) + 1,
                "base_train_signal_count": int(len(signals)),
                "filter_key": "all",
                "filter_feature": "all",
                "filter_op": "all",
                "filter_quantile": 0.5,
                "threshold_train_count": int(len(signals)),
            }
        ]
    )
    seed_path = args.out_dir / "fast_resolution_action_policy_seed_universe.csv"
    seed.to_csv(seed_path, index=False)

    summary = pd.DataFrame(
        [
            {
                "signals": str(args.signals),
                "selection": args.selection,
                "bracket": args.bracket,
                "source_signals": int(len(signals)),
                "orders": int(len(orders)),
                "offset_cents": ",".join(str(value) for value in offsets),
                "entry_timeout_bars": ",".join(str(value) for value in timeouts),
                "orders_csv": str(orders_path),
                "seed_universe_csv": str(seed_path),
            }
        ]
    )
    summary_path = args.out_dir / "fast_resolution_action_policy_input_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    return 0


def parse_int_csv(raw: str) -> list[int]:
    return [int(float(item.strip())) for item in raw.split(",") if item.strip()]


def round_cent(value: float) -> float:
    return round(round(value * 100.0) / 100.0, 2)


if __name__ == "__main__":
    raise SystemExit(main())
