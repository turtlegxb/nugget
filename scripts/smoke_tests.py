from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tests.test_strategy import (
    test_generate_flat_after_new_entry_cutoff,
    test_generate_flat_when_opening_range_incomplete,
    test_generate_long_breakout_plan,
)
from tests.test_composite_training_data import test_uncovered_ranges_ignores_sub_minute_edges
from tests.test_training_data import (
    test_build_manifest_shape,
    test_dataset_slug,
    test_iter_time_chunks_splits_range,
    test_normalize_schwab_candles,
)


def main() -> int:
    test_generate_long_breakout_plan()
    test_generate_flat_when_opening_range_incomplete()
    test_generate_flat_after_new_entry_cutoff()
    test_uncovered_ranges_ignores_sub_minute_edges()
    test_iter_time_chunks_splits_range()
    test_normalize_schwab_candles()
    test_build_manifest_shape()
    test_dataset_slug()
    print("smoke tests ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
