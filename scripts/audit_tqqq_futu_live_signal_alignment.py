#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_FROZEN_ORDERS = (
    REPO_ROOT
    / "data/research/tqqq_snapback_smc_pct_native_ml_fill_q050_frozen_candidate_20260629_v1"
    / "frozen_ml_fill_q050_s025_orders.csv"
)
DEFAULT_LIVE_SIGNALS = (
    REPO_ROOT
    / "data/tmp/tqqq_futu_live_signal_full_replay_run_20260605_rerun"
    / "live_signal_candidates_2026-06-05.csv"
)
DEFAULT_OUT_DIR = (
    REPO_ROOT / "data/research/tqqq_futu_live_signal_alignment_20260629_v1"
)


ML_COLUMNS = {
    "ml_score",
    "ml_fill_probability",
    "ml_win_probability",
    "ml_stressed_ev",
    "ml_mfe",
    "ml_mae",
    "ml_mfe_mae_margin",
    "ml_threshold",
}

WF_COLUMNS = {
    "wf_target_per_share",
    "wf_stop_per_share",
    "wf_max_hold_minutes",
    "wf_position_scale",
    "soft_throttle_key",
    "soft_throttle_reason",
}

ORDER_COLUMNS = {
    "session_date",
    "signal_index",
    "signal_time",
    "source_signal_time_utc",
    "signal_time_utc",
    "signal_time_et",
    "minute",
    "motif",
    "side",
    "variant",
    "base_key",
    "limit_price",
    "paper_limit_price",
    "entry_timeout_bars",
    "strategy_label",
    "paper_policy",
    "estimated_intended_qty",
    "code",
    "qty",
    "price",
    "exec_order_key",
    "remark",
}

LABEL_PREFIXES = ("label_",)
TRAINING_PREFIXES = ("wf_train_", "wf_test_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit whether Futu-sub live signal replay reproduces the frozen "
            "TQQQ research order stream for one historical session."
        )
    )
    parser.add_argument("--session-date", default="2026-06-05")
    parser.add_argument("--frozen-orders", type=Path, default=DEFAULT_FROZEN_ORDERS)
    parser.add_argument("--live-signals", type=Path, default=DEFAULT_LIVE_SIGNALS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def read_orders(path: Path, session_date: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if "session_date" not in df.columns:
        raise ValueError(f"{path} has no session_date column")
    df["session_date"] = df["session_date"].astype(str)
    df = df[df["session_date"] == session_date].copy()
    if "signal_index" in df.columns:
        df["signal_index"] = pd.to_numeric(df["signal_index"], errors="coerce").astype("Int64")
    return df


def price_column(df: pd.DataFrame) -> str:
    if "paper_limit_price" in df.columns and df["paper_limit_price"].notna().any():
        return "paper_limit_price"
    if "limit_price" in df.columns:
        return "limit_price"
    raise ValueError("order sheet has neither paper_limit_price nor limit_price")


def source_time_series(df: pd.DataFrame, live: bool) -> pd.Series:
    if live and "source_signal_time_utc" in df.columns:
        return pd.to_datetime(df["source_signal_time_utc"], utc=True, errors="coerce")
    if "signal_time" in df.columns:
        return pd.to_datetime(df["signal_time"], utc=True, errors="coerce")
    return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")


def submit_time_series(df: pd.DataFrame, live: bool) -> pd.Series:
    if live and "signal_time_utc" in df.columns:
        return pd.to_datetime(df["signal_time_utc"], utc=True, errors="coerce")
    if "signal_time" in df.columns:
        return pd.to_datetime(df["signal_time"], utc=True, errors="coerce")
    return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")


def enrich_times(df: pd.DataFrame, live: bool) -> pd.DataFrame:
    out = df.copy()
    out["_source_time"] = source_time_series(out, live)
    out["_submit_time"] = submit_time_series(out, live)
    return out


def row_key_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "row_key",
                "source",
                "session_date",
                "signal_index",
                "variant",
                "limit_price_cmp",
                "entry_timeout_bars",
                "source_time",
                "submit_time",
                "ml_score",
                "ml_fill_probability",
            ]
        )
    px_col = price_column(df)
    work = df.copy()
    work["limit_price_cmp"] = pd.to_numeric(work[px_col], errors="coerce").round(2)
    work["entry_timeout_bars_cmp"] = pd.to_numeric(
        work.get("entry_timeout_bars"), errors="coerce"
    ).astype("Int64")
    work["row_key"] = (
        work["session_date"].astype(str)
        + "|"
        + work["signal_index"].astype(str)
        + "|"
        + work.get("variant", "").astype(str)
        + "|"
        + work["limit_price_cmp"].astype(str)
        + "|to"
        + work["entry_timeout_bars_cmp"].astype(str)
    )
    cols = [
        "row_key",
        "session_date",
        "signal_index",
        "variant",
        "limit_price_cmp",
        "entry_timeout_bars",
        "_source_time",
        "_submit_time",
        "ml_score",
        "ml_fill_probability",
    ]
    for col in cols:
        if col not in work.columns:
            work[col] = np.nan
    out = work[cols].copy()
    out.insert(1, "source", source)
    out = out.rename(columns={"_source_time": "source_time", "_submit_time": "submit_time"})
    return out


def best_per_signal(df: pd.DataFrame, live: bool) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    px_col = price_column(df)
    work = df.copy()
    work["_best_price"] = pd.to_numeric(work[px_col], errors="coerce")
    sort_cols = ["session_date", "signal_index"]
    ascending = [True, True]
    for col in ["ml_score", "ml_fill_probability", "ml_win_probability", "ml_stressed_ev"]:
        if col in work.columns:
            sort_cols.append(col)
            ascending.append(False)
    sort_cols.extend(["_best_price"])
    ascending.extend([True])
    if "entry_timeout_bars" in work.columns:
        sort_cols.append("entry_timeout_bars")
        ascending.append(True)
    work = work.sort_values(sort_cols, ascending=ascending, kind="mergesort")
    best = work.drop_duplicates(["session_date", "signal_index"], keep="first").copy()
    best["_source_time"] = source_time_series(best, live)
    best["_submit_time"] = submit_time_series(best, live)
    best["_limit_price_cmp"] = pd.to_numeric(best[px_col], errors="coerce")
    return best


def first_or_none(values: Iterable) -> object:
    values = list(values)
    if not values:
        return None
    return values[0]


def signal_index_compare(frozen: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    exact = row_overlap(frozen, live)
    exact_by_signal = exact[exact["alignment_status"] == "both"].groupby("signal_index").size()
    frozen_group = (
        frozen.groupby("signal_index")
        .agg(
            frozen_rows=("signal_index", "size"),
            frozen_source_time=("_source_time", "min"),
            frozen_first_variant=("variant", lambda s: first_or_none(s.astype(str).tolist())),
        )
        .reset_index()
    )
    live_group = (
        live.groupby("signal_index")
        .agg(
            live_rows=("signal_index", "size"),
            live_source_time=("_source_time", "min"),
            live_submit_time=("_submit_time", "min"),
            live_first_variant=("variant", lambda s: first_or_none(s.astype(str).tolist())),
        )
        .reset_index()
    )
    comp = frozen_group.merge(live_group, on="signal_index", how="outer")
    comp["presence"] = np.select(
        [comp["frozen_rows"].notna() & comp["live_rows"].notna(), comp["frozen_rows"].notna()],
        ["both", "frozen_only"],
        default="live_only",
    )
    comp["exact_row_overlap"] = comp["signal_index"].map(exact_by_signal).fillna(0).astype(int)
    comp["live_submit_lag_minutes"] = (
        (comp["live_submit_time"] - comp["live_source_time"]).dt.total_seconds() / 60.0
    )
    comp["source_time_diff_minutes"] = (
        (comp["live_source_time"] - comp["frozen_source_time"]).dt.total_seconds() / 60.0
    )
    return comp.sort_values("signal_index").reset_index(drop=True)


def row_overlap(frozen: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    frozen_keys = row_key_frame(frozen, "frozen")
    live_keys = row_key_frame(live, "live")
    merged = frozen_keys.merge(
        live_keys,
        on="row_key",
        how="outer",
        suffixes=("_frozen", "_live"),
        indicator=True,
    )
    merged["alignment_status"] = merged["_merge"].map(
        {"both": "both", "left_only": "frozen_only", "right_only": "live_only"}
    )
    if "signal_index_frozen" in merged.columns and "signal_index_live" in merged.columns:
        merged["signal_index"] = merged["signal_index_frozen"].combine_first(
            merged["signal_index_live"]
        )
    elif "signal_index_frozen" in merged.columns:
        merged["signal_index"] = merged["signal_index_frozen"]
    elif "signal_index_live" in merged.columns:
        merged["signal_index"] = merged["signal_index_live"]
    else:
        merged["signal_index"] = pd.NA
    return merged.sort_values(["alignment_status", "signal_index", "row_key"]).reset_index(
        drop=True
    )


def best_signal_compare(frozen: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    frozen_best = best_per_signal(frozen, live=False)
    live_best = best_per_signal(live, live=True)
    keep = [
        "session_date",
        "signal_index",
        "variant",
        "base_key",
        "limit_price",
        "paper_limit_price",
        "entry_timeout_bars",
        "_source_time",
        "_submit_time",
        "_limit_price_cmp",
        "ml_score",
        "ml_fill_probability",
        "ml_win_probability",
        "ml_stressed_ev",
        "ml_mfe",
        "ml_mae",
        "ml_mfe_mae_margin",
        "wf_target_per_share",
        "wf_stop_per_share",
        "wf_max_hold_minutes",
        "wf_position_scale",
        "soft_throttle_key",
    ]
    frozen_keep = [c for c in keep if c in frozen_best.columns]
    live_keep = [c for c in keep if c in live_best.columns]
    merged = frozen_best[frozen_keep].merge(
        live_best[live_keep],
        on=["session_date", "signal_index"],
        how="outer",
        suffixes=("_frozen", "_live"),
        indicator=True,
    )
    merged["presence"] = merged["_merge"].map(
        {"both": "both", "left_only": "frozen_only", "right_only": "live_only"}
    )
    for col in [
        "_limit_price_cmp",
        "entry_timeout_bars",
        "ml_score",
        "ml_fill_probability",
        "ml_win_probability",
        "ml_stressed_ev",
        "ml_mfe",
        "ml_mae",
        "ml_mfe_mae_margin",
        "wf_target_per_share",
        "wf_stop_per_share",
        "wf_max_hold_minutes",
        "wf_position_scale",
    ]:
        left = f"{col}_frozen"
        right = f"{col}_live"
        if left in merged.columns and right in merged.columns:
            merged[f"{col}_diff_live_minus_frozen"] = pd.to_numeric(
                merged[right], errors="coerce"
            ) - pd.to_numeric(merged[left], errors="coerce")
    if "variant_frozen" in merged.columns and "variant_live" in merged.columns:
        merged["variant_match"] = merged["variant_frozen"].astype(str) == merged[
            "variant_live"
        ].astype(str)
    if "_source_time_frozen" in merged.columns and "_source_time_live" in merged.columns:
        merged["source_time_diff_minutes"] = (
            (merged["_source_time_live"] - merged["_source_time_frozen"]).dt.total_seconds()
            / 60.0
        )
    if "_submit_time_live" in merged.columns and "_source_time_live" in merged.columns:
        merged["live_submit_lag_minutes"] = (
            (merged["_submit_time_live"] - merged["_source_time_live"]).dt.total_seconds()
            / 60.0
        )
    return merged.sort_values(["presence", "signal_index"]).reset_index(drop=True)


def is_feature_column(col: str) -> bool:
    if col.startswith("_"):
        return False
    if col in ORDER_COLUMNS or col in ML_COLUMNS or col in WF_COLUMNS:
        return False
    if any(col.startswith(prefix) for prefix in LABEL_PREFIXES + TRAINING_PREFIXES):
        return False
    if col in {
        "position_scale",
        "ml_selection_source",
        "ml_fill_through_cents",
        "wf_exit_mode",
        "wf_target_pct",
        "wf_stop_pct",
        "wf_target_min_per_share",
        "wf_target_max_per_share",
        "wf_stop_min_per_share",
        "wf_stop_max_per_share",
        "multiobjective_profile",
        "wf_fold",
        "date_ord",
        "close",
    }:
        return False
    return True


def feature_diffs(frozen: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    frozen_best = best_per_signal(frozen, live=False)
    live_best = best_per_signal(live, live=True)
    common = [c for c in frozen_best.columns if c in live_best.columns and is_feature_column(c)]
    numeric_common = []
    for col in common:
        f = pd.to_numeric(frozen_best[col], errors="coerce")
        l = pd.to_numeric(live_best[col], errors="coerce")
        if f.notna().any() or l.notna().any():
            numeric_common.append(col)
    rows = []
    overlap = sorted(set(frozen_best["signal_index"].dropna()) & set(live_best["signal_index"].dropna()))
    f_idx = frozen_best.set_index("signal_index")
    l_idx = live_best.set_index("signal_index")
    for signal_index in overlap:
        frow = f_idx.loc[signal_index]
        lrow = l_idx.loc[signal_index]
        if isinstance(frow, pd.DataFrame):
            frow = frow.iloc[0]
        if isinstance(lrow, pd.DataFrame):
            lrow = lrow.iloc[0]
        for col in numeric_common:
            fv = pd.to_numeric(pd.Series([frow.get(col)]), errors="coerce").iloc[0]
            lv = pd.to_numeric(pd.Series([lrow.get(col)]), errors="coerce").iloc[0]
            if pd.isna(fv) and pd.isna(lv):
                continue
            abs_diff = np.nan
            rel_diff = np.nan
            if pd.notna(fv) and pd.notna(lv):
                abs_diff = float(lv - fv)
                denom = max(abs(float(fv)), 1e-12)
                rel_diff = float(abs_diff / denom)
            rows.append(
                {
                    "signal_index": int(signal_index),
                    "feature": col,
                    "frozen_value": fv,
                    "live_value": lv,
                    "diff_live_minus_frozen": abs_diff,
                    "abs_diff": abs(abs_diff) if pd.notna(abs_diff) else np.nan,
                    "rel_diff": rel_diff,
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "signal_index",
                "feature",
                "frozen_value",
                "live_value",
                "diff_live_minus_frozen",
                "abs_diff",
                "rel_diff",
            ]
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["signal_index", "abs_diff"], ascending=[True, False]).reset_index(
        drop=True
    )


def iso_list(values: Iterable) -> list[str]:
    out = []
    for value in values:
        if pd.isna(value):
            continue
        if hasattr(value, "isoformat"):
            out.append(value.isoformat())
        else:
            out.append(str(value))
    return out


def build_summary(
    frozen: pd.DataFrame,
    live: pd.DataFrame,
    signal_comp: pd.DataFrame,
    row_comp: pd.DataFrame,
    best_comp: pd.DataFrame,
) -> dict:
    frozen_signals = set(frozen["signal_index"].dropna().astype(int).tolist())
    live_signals = set(live["signal_index"].dropna().astype(int).tolist())
    overlap_signals = sorted(frozen_signals & live_signals)
    exact_both = row_comp[row_comp["alignment_status"] == "both"]
    variant_match_count = (
        int(best_comp.loc[best_comp["presence"] == "both", "variant_match"].fillna(False).sum())
        if "variant_match" in best_comp.columns
        else 0
    )
    source_match_count = (
        int(
            (
                best_comp.loc[best_comp["presence"] == "both", "source_time_diff_minutes"]
                .fillna(np.inf)
                .abs()
                < 1e-9
            ).sum()
        )
        if "source_time_diff_minutes" in best_comp.columns
        else 0
    )
    missing = sorted(frozen_signals - live_signals)
    extra = sorted(live_signals - frozen_signals)
    return {
        "frozen_rows": int(len(frozen)),
        "live_rows": int(len(live)),
        "frozen_signal_count": int(len(frozen_signals)),
        "live_signal_count": int(len(live_signals)),
        "signal_index_overlap_count": int(len(overlap_signals)),
        "signal_index_recall_vs_frozen": float(len(overlap_signals) / len(frozen_signals))
        if frozen_signals
        else None,
        "signal_index_precision_vs_live": float(len(overlap_signals) / len(live_signals))
        if live_signals
        else None,
        "exact_row_overlap_count": int(len(exact_both)),
        "exact_row_recall_vs_frozen": float(len(exact_both) / len(frozen)) if len(frozen) else None,
        "exact_row_precision_vs_live": float(len(exact_both) / len(live)) if len(live) else None,
        "best_signal_variant_match_count": variant_match_count,
        "best_signal_source_time_match_count": source_match_count,
        "overlap_signal_indexes": overlap_signals,
        "missing_frozen_signal_indexes": missing,
        "extra_live_signal_indexes": extra,
        "frozen_source_time_min": first_or_none(iso_list([frozen["_source_time"].min()])),
        "frozen_source_time_max": first_or_none(iso_list([frozen["_source_time"].max()])),
        "live_source_time_min": first_or_none(iso_list([live["_source_time"].min()])),
        "live_source_time_max": first_or_none(iso_list([live["_source_time"].max()])),
        "live_submit_time_min": first_or_none(iso_list([live["_submit_time"].min()])),
        "live_submit_time_max": first_or_none(iso_list([live["_submit_time"].max()])),
    }


def pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:.2%}"


def money_or_float(value: object, decimals: int = 6) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.{decimals}f}"
    return str(value)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_empty_"
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_datetime64_any_dtype(display[col]):
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else x.isoformat())
        elif pd.api.types.is_numeric_dtype(display[col]):
            display[col] = display[col].map(
                lambda x: "" if pd.isna(x) else (f"{float(x):.6f}".rstrip("0").rstrip("."))
            )
        else:
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else str(x))
    header = "| " + " | ".join(display.columns.astype(str)) + " |"
    sep = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.astype(str).to_numpy()]
    return "\n".join([header, sep, *rows])


def write_report(
    out_path: Path,
    args: argparse.Namespace,
    summary: dict,
    signal_comp: pd.DataFrame,
    row_comp: pd.DataFrame,
    best_comp: pd.DataFrame,
    feat_diff: pd.DataFrame,
) -> None:
    overlap = summary["overlap_signal_indexes"]
    missing_preview = summary["missing_frozen_signal_indexes"][:20]
    extra_preview = summary["extra_live_signal_indexes"][:20]
    aligned = (
        summary.get("frozen_rows") == summary.get("live_rows")
        and summary.get("frozen_signal_count") == summary.get("live_signal_count")
        and summary.get("signal_index_recall_vs_frozen") == 1.0
        and summary.get("signal_index_precision_vs_live") == 1.0
        and summary.get("exact_row_recall_vs_frozen") == 1.0
        and summary.get("exact_row_precision_vs_live") == 1.0
        and summary.get("best_signal_variant_match_count") == summary.get("frozen_signal_count")
        and summary.get("best_signal_source_time_match_count") == summary.get("frozen_signal_count")
    )
    if aligned:
        conclusion = (
            "本次 replay 已按 selected-order 层面精确复现 frozen 策略输出："
            "signal_index、订单行 key、best row variant、source signal time 均完全一致。"
        )
        interpretation = (
            "这说明 live signal runner 在历史 replay/reference-universe 模式下已经对齐到 frozen "
            "candidate universe、fold-local model thresholds、feature schema 和 soft-throttle threshold。"
            "注意：实际未来 live 仍需要继续验证实时 feature builder 与 reference-universe 口径一致。"
        )
    else:
        conclusion = (
            "当前 Futu sub runner 的 live signal MVP 已经能完成 "
            "`bars -> as-of features -> snapback candidates -> ML gate -> paper lifecycle` "
            "闭环，但这次 replay 还不能视为 frozen 策略的精确复现。"
        )
        interpretation = (
            "主要分叉点在 candidate universe / seed 选择和部署 artifact：live MVP 目前直接从 "
            "`add_snapback_orders` 的实时候选流中重新训练并打分；frozen 结果则来自研究阶段已筛过的 "
            "`multiobjective_order_universe`、fold-local 阈值和 selected-order 流。"
            "因此 live replay 目前证明的是执行链路可跑，不证明它已经严格等价于 frozen candidate。"
        )

    lines = [
        "# TQQQ Futu Live Signal Alignment Audit",
        "",
        f"日期：2026-06-29",
        f"审计 session：`{args.session_date}`",
        "",
        "## 输入",
        "",
        f"- frozen orders: `{args.frozen_orders}`",
        f"- live replay signals: `{args.live_signals}`",
        "",
        "## 核心结果",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| frozen rows | {summary['frozen_rows']} |",
        f"| live rows | {summary['live_rows']} |",
        f"| frozen signal_index count | {summary['frozen_signal_count']} |",
        f"| live signal_index count | {summary['live_signal_count']} |",
        f"| signal_index overlap | {summary['signal_index_overlap_count']} |",
        f"| signal recall vs frozen | {pct(summary['signal_index_recall_vs_frozen'])} |",
        f"| signal precision vs live | {pct(summary['signal_index_precision_vs_live'])} |",
        f"| exact row overlap | {summary['exact_row_overlap_count']} |",
        f"| exact row recall vs frozen | {pct(summary['exact_row_recall_vs_frozen'])} |",
        f"| exact row precision vs live | {pct(summary['exact_row_precision_vs_live'])} |",
        f"| best-row variant match | {summary['best_signal_variant_match_count']} |",
        f"| best-row source-time match | {summary['best_signal_source_time_match_count']} |",
        "",
        "## 结论",
        "",
        conclusion,
        "",
        (
            f"在 `{args.session_date}`，研究侧 frozen 文件有 "
            f"`{summary['frozen_rows']}` 行、`{summary['frozen_signal_count']}` 个 "
            "signal_index；live replay 生成 "
            f"`{summary['live_rows']}` 行、`{summary['live_signal_count']}` 个 signal_index。"
            f"二者 signal_index 交集为 `{summary['signal_index_overlap_count']}`，"
            f"精确订单行交集为 `{summary['exact_row_overlap_count']}`。"
        ),
        "",
        interpretation,
        "",
        "## Signal 覆盖",
        "",
        f"- overlap signal_index: `{overlap}`",
        f"- frozen-only signal_index 前 20 个: `{missing_preview}`",
        f"- live-only signal_index 前 20 个: `{extra_preview}`",
        "",
    ]

    both_best = best_comp[best_comp["presence"] == "both"].copy()
    if not both_best.empty:
        lines.extend(["## 重合 Signal 的 Best Row 差异", ""])
        display_cols = [
            "signal_index",
            "variant_frozen",
            "variant_live",
            "_limit_price_cmp_frozen",
            "_limit_price_cmp_live",
            "ml_score_frozen",
            "ml_score_live",
            "ml_fill_probability_frozen",
            "ml_fill_probability_live",
            "wf_position_scale_frozen",
            "wf_position_scale_live",
            "source_time_diff_minutes",
            "live_submit_lag_minutes",
        ]
        display_cols = [c for c in display_cols if c in both_best.columns]
        lines.append(markdown_table(both_best[display_cols]))
        lines.append("")

    if not feat_diff.empty:
        top = feat_diff.head(20)
        lines.extend(
            [
                "## 特征差异 Top 20",
                "",
                markdown_table(
                    top[
                        [
                            "signal_index",
                            "feature",
                            "frozen_value",
                            "live_value",
                            "diff_live_minus_frozen",
                            "abs_diff",
                        ]
                    ]
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## 输出文件",
            "",
            f"- `alignment_summary.json`",
            f"- `alignment_signal_index_compare.csv`",
            f"- `alignment_overlap_row_compare.csv`",
            f"- `alignment_best_signal_compare.csv`",
            f"- `alignment_feature_diff.csv`",
            "",
            "## 下一步修复",
            "",
            "1. 固化 frozen deployment artifact：feature schema、模型、训练窗口、profile thresholds、soft-throttle threshold。",
            "2. live candidate 生成时先约束到 frozen seed universe / selected base specs，再做实时 as-of 特征和打分。",
            "3. 对同一历史日重新 replay，要求 signal_index 覆盖、row-level key、source_time、score/price/scale 达到可解释一致，再进入真实盘中 paper。",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen = enrich_times(read_orders(args.frozen_orders, args.session_date), live=False)
    live = enrich_times(read_orders(args.live_signals, args.session_date), live=True)
    if frozen.empty:
        raise ValueError(f"No frozen rows for session_date={args.session_date}")
    if live.empty:
        raise ValueError(f"No live rows for session_date={args.session_date}")

    row_comp = row_overlap(frozen, live)
    signal_comp = signal_index_compare(frozen, live)
    best_comp = best_signal_compare(frozen, live)
    feat_diff = feature_diffs(frozen, live)
    summary = build_summary(frozen, live, signal_comp, row_comp, best_comp)

    (out_dir / "alignment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    signal_comp.to_csv(out_dir / "alignment_signal_index_compare.csv", index=False)
    row_comp.to_csv(out_dir / "alignment_overlap_row_compare.csv", index=False)
    best_comp.to_csv(out_dir / "alignment_best_signal_compare.csv", index=False)
    feat_diff.to_csv(out_dir / "alignment_feature_diff.csv", index=False)
    write_report(
        out_dir / "alignment_report.md",
        args,
        summary,
        signal_comp,
        row_comp,
        best_comp,
        feat_diff,
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
