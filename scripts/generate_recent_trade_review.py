from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = ROOT_DIR / "data/research/event_goal/mnq_strategy_best_trades.csv"
DEFAULT_CANDLES = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT = ROOT_DIR / "data/research/event_goal/mnq_recent_30d_trade_review.html"
DEFAULT_SUMMARY_OUT = ROOT_DIR / "data/research/event_goal/mnq_recent_30d_trade_review.csv"

WINDOW_DAYS = 30
PRE_ENTRY_MINUTES = 30
POST_EXIT_MINUTES = 15
POINT_VALUE = 2.0
COMMISSION = 5.3


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate an HTML K-line review deck for recent trades.")
    parser.add_argument("trades", nargs="?", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("candles", nargs="?", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scenario", help="Optional scenario filter when the trades CSV has a scenario column.")
    parser.add_argument("--description", help="Override the strategy description shown in the HTML.")
    parser.add_argument("--title", default="Recent 30d Trade Review")
    parser.add_argument("--case-prefix", default="trade")
    parser.add_argument("--download-name", default="recent_30d_trade_review_export.csv")
    parser.add_argument("--window-days", type=int, default=WINDOW_DAYS)
    parser.add_argument("--pre-entry-minutes", type=int, default=PRE_ENTRY_MINUTES)
    parser.add_argument("--post-exit-minutes", type=int, default=POST_EXIT_MINUTES)
    args = parser.parse_args()

    trades = pd.read_csv(args.trades, parse_dates=["entry_time", "exit_time"])
    if args.scenario:
        if "scenario" not in trades.columns:
            raise ValueError(f"--scenario was provided, but {args.trades} has no scenario column")
        trades = trades[trades["scenario"] == args.scenario].copy()
    candles = pd.read_csv(args.candles, parse_dates=["timestamp"])
    candles = candles.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    candles["et"] = candles["timestamp"].dt.tz_convert("America/New_York")

    data_end = candles["timestamp"].max()
    end_date = data_end.tz_convert("America/New_York").date()
    start_date = end_date - pd.Timedelta(days=args.window_days)
    review_start = pd.Timestamp(start_date, tz="America/New_York")
    recent = trades[pd.to_datetime(trades["session_date"]) >= pd.Timestamp(start_date)].copy()
    recent = recent.sort_values(["entry_time", "exit_time"]).reset_index(drop=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = DEFAULT_SUMMARY_OUT if args.output == DEFAULT_OUT else args.output.with_suffix(".csv")
    write_summary_csv(summary_path, recent, case_prefix=args.case_prefix)
    strategy_description = args.description or describe_strategy(trades)
    html_text = build_html(
        recent,
        candles,
        args.trades,
        args.candles,
        data_end,
        review_start,
        summary_path,
        strategy_description,
        title=args.title,
        case_prefix=args.case_prefix,
        download_name=args.download_name,
        pre_entry_minutes=args.pre_entry_minutes,
        post_exit_minutes=args.post_exit_minutes,
        scenario=args.scenario,
    )
    args.output.write_text(html_text, encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "summary_csv": str(summary_path),
                "review_start": review_start.isoformat(),
                "data_end": data_end.isoformat(),
                "trades": int(len(recent)),
                "scenario": args.scenario,
            },
            indent=2,
        )
    )
    return 0


def write_summary_csv(path: Path, trades: pd.DataFrame, *, case_prefix: str = "trade") -> None:
    fields = [
        "review_id",
        "session_date",
        "signal_time",
        "entry_time",
        "exit_time",
        "side",
        "limit_price",
        "fill_mode",
        "ttl_bars",
        "fill_wait_minutes",
        "entry",
        "exit",
        "stop",
        "target",
        "points",
        "gross_per_share",
        "net_per_share",
        "shares",
        "net_pnl",
        "outcome",
        "hold_minutes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in trades.iterrows():
            writer.writerow(
                {
                    "review_id": f"{case_prefix}_{index + 1:04d}",
                    "session_date": row["session_date"],
                    "signal_time": row.get("signal_time", ""),
                    "entry_time": row["entry_time"].isoformat(),
                    "exit_time": row["exit_time"].isoformat(),
                    "side": row["side"],
                    "limit_price": row.get("limit_price", ""),
                    "fill_mode": row.get("fill_mode", ""),
                    "ttl_bars": row.get("ttl_bars", ""),
                    "fill_wait_minutes": row.get("fill_wait_minutes", ""),
                    "entry": row["entry"],
                    "exit": row["exit"],
                    "stop": row.get("stop", ""),
                    "target": row.get("target", ""),
                    "points": optional_number(row, "points"),
                    "gross_per_share": optional_number(row, "gross_per_share"),
                    "net_per_share": optional_number(row, "net_per_share"),
                    "shares": optional_number(row, "shares"),
                    "net_pnl": row["net_pnl"],
                    "outcome": row.get("outcome", ""),
                    "hold_minutes": row["hold_minutes"],
                }
            )


def build_html(
    trades: pd.DataFrame,
    candles: pd.DataFrame,
    trades_path: Path,
    candles_path: Path,
    data_end: pd.Timestamp,
    review_start: pd.Timestamp,
    summary_path: Path,
    strategy_description: str,
    *,
    title: str,
    case_prefix: str,
    download_name: str,
    pre_entry_minutes: int,
    post_exit_minutes: int,
    scenario: str | None,
) -> str:
    sections = []
    total_net = trades["net_pnl"].sum() if len(trades) else 0.0
    win_rate = (trades["net_pnl"] > 0).mean() if len(trades) else 0.0
    for index, row in trades.iterrows():
        case_id = f"{case_prefix}_{index + 1:04d}"
        window_start = row["entry_time"] - pd.Timedelta(minutes=pre_entry_minutes)
        window_end = row["exit_time"] + pd.Timedelta(minutes=post_exit_minutes)
        bars = candles[(candles["timestamp"] >= window_start) & (candles["timestamp"] <= window_end)].copy()
        svg = render_trade_svg(bars, row)
        sections.append(render_case(case_id, row, svg))

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #1f2933; background: #ffffff; }}
    h1 {{ font-size: 22px; margin-bottom: 6px; }}
    .subtitle {{ color: #5b6472; font-size: 13px; margin-bottom: 12px; }}
    .case {{ border: 1px solid #d8dee4; border-radius: 8px; padding: 12px; margin: 14px 0; break-inside: avoid; }}
    .case[data-status="confirmed"] {{ border-color: #2da44e; }}
    .case[data-status="question"] {{ border-color: #bf8700; }}
    .case[data-status="rejected"] {{ border-color: #cf222e; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 13px; align-items: center; }}
    .label {{ background: #e7f0ff; padding: 2px 6px; border-radius: 4px; }}
    .pnl-win {{ background: #dafbe1; color: #116329; }}
    .pnl-loss {{ background: #ffebe9; color: #82071e; }}
    .coverage-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
    .coverage {{ background: #f3f4f6; border: 1px solid #d1d5db; border-radius: 4px; padding: 2px 6px; font-size: 12px; color: #374151; }}
    .toolbar {{ position: sticky; top: 0; background: #fff; border-bottom: 1px solid #d8dee4; padding: 10px 0; z-index: 2; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
    button {{ border: 1px solid #9aa4b2; background: #f8fafc; border-radius: 6px; padding: 6px 10px; cursor: pointer; }}
    .review-grid {{ display: grid; grid-template-columns: repeat(4, minmax(130px, 1fr)); gap: 8px; margin-top: 10px; }}
    label {{ display: flex; flex-direction: column; gap: 3px; font-size: 12px; color: #4b5563; }}
    select, textarea {{ border: 1px solid #cfd7e3; border-radius: 5px; padding: 5px; font: inherit; }}
    textarea {{ resize: vertical; }}
    .notes {{ margin-top: 8px; }}
    svg {{ max-width: 100%; height: auto; margin-top: 8px; border: 1px solid #eef2f7; background: #fff; }}
    .small {{ font-size: 12px; color: #5b6472; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">
    Strategy: {html.escape(strategy_description)}
  </div>
  <div class="toolbar">
    <button id="exportCsv">Export reviewed CSV</button>
    <button id="clearSaved">Clear saved review state</button>
    <span id="summary"></span>
  </div>
    <p class="small">
    Window: {fmt_ts(review_start)} to {fmt_ts(data_end)}.
    Scenario: {html.escape(scenario or "all")}. Trades: {len(trades)}. Win rate: {win_rate:.2%}. Total net: ${total_net:,.2f}.
    Input trades: {html.escape(str(trades_path))}. Candles: {html.escape(str(candles_path))}.
    Summary CSV: {html.escape(str(summary_path))}.
  </p>
  {''.join(sections)}
  <script>
    const storageKey = "mnq_recent_30d_trade_review_v1";
    const saved = JSON.parse(localStorage.getItem(storageKey) || "{{}}");
    const cases = [...document.querySelectorAll(".case")];

    function applySaved() {{
      cases.forEach((section) => {{
        const id = section.dataset.caseId;
        const row = saved[id] || {{}};
        section.querySelectorAll("[data-field]").forEach((input) => {{
          if (row[input.dataset.field] !== undefined) input.value = row[input.dataset.field];
          input.addEventListener("input", () => {{
            saved[id] = saved[id] || {{}};
            saved[id][input.dataset.field] = input.value;
            localStorage.setItem(storageKey, JSON.stringify(saved));
            if (input.dataset.field === "review_status") section.dataset.status = input.value;
            updateSummary();
          }});
        }});
        const status = section.querySelector('[data-field="review_status"]');
        if (status) section.dataset.status = status.value;
      }});
      updateSummary();
    }}

    function updateSummary() {{
      const counts = {{}};
      cases.forEach((section) => {{
        const status = section.querySelector('[data-field="review_status"]').value || "needs_review";
        counts[status] = (counts[status] || 0) + 1;
      }});
      document.getElementById("summary").textContent = Object.entries(counts).map(([k, v]) => `${{k}}: ${{v}}`).join(" | ");
    }}

    document.getElementById("clearSaved").addEventListener("click", () => {{
      localStorage.removeItem(storageKey);
      location.reload();
    }});

    document.getElementById("exportCsv").addEventListener("click", () => {{
      const fields = ["case_id", "scenario", "session_date", "entry_time", "exit_time", "side", "entry", "exit", "stop", "target", "points", "gross_per_share", "net_per_share", "shares", "net_pnl", "outcome", "review_status", "review_context", "review_quality", "review_notes"];
      const rows = [fields.join(",")];
      cases.forEach((section) => {{
        const row = JSON.parse(section.dataset.row);
        section.querySelectorAll("[data-field]").forEach((input) => row[input.dataset.field] = input.value);
        rows.push(fields.map((field) => csvCell(row[field] ?? "")).join(","));
      }});
      const blob = new Blob([rows.join("\\n") + "\\n"], {{ type: "text/csv" }});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "{html.escape(download_name)}";
      link.click();
      URL.revokeObjectURL(url);
    }});

    function csvCell(value) {{
      const text = String(value).replaceAll('"', '""');
      return `"${{text}}"`;
    }}

    applySaved();
  </script>
</body>
</html>
"""


def describe_strategy(trades: pd.DataFrame) -> str:
    if trades.empty or "strategy_key" not in trades.columns:
        return "unknown strategy"
    params = parse_strategy_key(str(trades.iloc[0]["strategy_key"]))
    family = params.get("family", str(trades.iloc[0].get("family", "unknown")))
    if family == "barrier_momentum_composite":
        return (
            "barrier_momentum_composite LONG, B-first: "
            f"{minute_label(params.get('branch_entry_start_minute'))}-{minute_label(params.get('branch_entry_cutoff_minute'))} ET "
            f"{params.get('branch_momentum_lookback', '?')}m move >= {params.get('branch_momentum_threshold', '?')} points; "
            "else filtered trailing branch: "
            f"{minute_label(params.get('entry_start_minute'))}-{minute_label(params.get('entry_cutoff_minute'))} ET "
            f"{params.get('momentum_lookback', '?')}m move >= {params.get('momentum_threshold', '?')} points, "
            f"OR >= {params.get('min_or_points', '?')}, first-hour <= {params.get('first_hour_move_max', '?')}, "
            f"trail {params.get('trail_trigger_points', '?')}/{params.get('trail_distance_points', '?')}/{params.get('trail_lock_points', '?')}, "
            f"max concurrent {params.get('max_concurrent_positions', '?')}, daily float cap ${params.get('max_daily_floating_loss', '?')}"
        )
    side = params.get("side_mode", str(trades.iloc[0].get("side", "unknown"))).upper()
    start = minute_label(params.get("entry_start_minute"))
    cutoff = minute_label(params.get("entry_cutoff_minute"))
    lookback = params.get("momentum_lookback", "?")
    threshold = params.get("momentum_threshold", "?")
    mode = params.get("momentum_mode", "momentum")
    hold = params.get("max_hold_minutes", "?")
    max_concurrent = params.get("max_concurrent_positions", "?")
    vwap_filter = params.get("vwap_filter", "False") == "True"
    ema_filter = params.get("ema_filter", "False") == "True"
    filters = []
    if vwap_filter:
        filters.append("VWAP filter")
    if ema_filter:
        filters.append("EMA filter")
    filter_text = f", {' + '.join(filters)}" if filters else ""
    overlap = "overlap allowed" if params.get("allow_overlap", "False") == "True" else "no overlap"
    return (
        f"{family} {side}, {start}-{cutoff} ET signal window, "
        f"{lookback}m {mode} move >= {threshold} points, next 1m open entry, "
        f"fixed {hold}m exit{filter_text}, max concurrent {max_concurrent}, {overlap}"
    )


def parse_strategy_key(strategy_key: str) -> dict[str, str]:
    params: dict[str, str] = {}
    for part in strategy_key.split("|"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        params[key] = value
    return params


def minute_label(value: str | None) -> str:
    if value is None:
        return "?"
    minute = int(float(value))
    return f"{minute // 60:02d}:{minute % 60:02d}"


def render_case(case_id: str, row: pd.Series, svg: str) -> str:
    pnl_class = "pnl-win" if row["net_pnl"] > 0 else "pnl-loss"
    move_label, move_text = trade_move_display(row)
    row_data = {
        "case_id": case_id,
        "scenario": row.get("scenario", ""),
        "session_date": row["session_date"],
        "signal_time": fmt_ts(row["signal_time"]) if "signal_time" in row and pd.notna(row["signal_time"]) and row["signal_time"] != "" else "",
        "entry_time": fmt_ts(row["entry_time"]),
        "exit_time": fmt_ts(row["exit_time"]),
        "side": row["side"],
        "limit_price": format_optional(row, "limit_price"),
        "fill_mode": str(row.get("fill_mode", "")),
        "ttl_bars": format_optional(row, "ttl_bars", decimals=0),
        "fill_wait_minutes": format_optional(row, "fill_wait_minutes", decimals=0),
        "entry": f"{row['entry']:.2f}",
        "exit": f"{row['exit']:.2f}",
        "stop": f"{row['stop']:.2f}" if "stop" in row and pd.notna(row["stop"]) else "",
        "target": f"{row['target']:.2f}" if "target" in row and pd.notna(row["target"]) else "",
        "points": format_optional(row, "points"),
        "gross_per_share": format_optional(row, "gross_per_share"),
        "net_per_share": format_optional(row, "net_per_share"),
        "shares": format_optional(row, "shares", decimals=0),
        "net_pnl": f"{row['net_pnl']:.2f}",
        "outcome": str(row.get("outcome", "")),
        "review_status": "needs_review",
        "review_context": "",
        "review_quality": "",
        "review_notes": "",
    }
    coverage = [
        ("signal", fmt_ts(row["signal_time"]) if "signal_time" in row and pd.notna(row["signal_time"]) and row["signal_time"] != "" else ""),
        ("limit", format_optional(row, "limit_price")),
        ("fill", str(row.get("fill_mode", ""))),
        ("ttl", f"{format_optional(row, 'ttl_bars', decimals=0)}m" if format_optional(row, "ttl_bars", decimals=0) else ""),
        ("wait", f"{format_optional(row, 'fill_wait_minutes', decimals=0)}m" if format_optional(row, "fill_wait_minutes", decimals=0) else ""),
        ("entry", f"{fmt_ts(row['entry_time'])} @ {row['entry']:.2f}"),
        ("exit", f"{fmt_ts(row['exit_time'])} @ {row['exit']:.2f}"),
        ("stop", f"{row['stop']:.2f}" if "stop" in row and pd.notna(row["stop"]) else ""),
        ("target", f"{row['target']:.2f}" if "target" in row and pd.notna(row["target"]) else ""),
        (move_label, move_text),
        ("shares", format_optional(row, "shares", decimals=0)),
        ("net", f"${row['net_pnl']:.2f}"),
        ("outcome", str(row.get("outcome", ""))),
        ("hold", f"{int(row['hold_minutes'])}m"),
    ]
    coverage = [(name, value) for name, value in coverage if value != ""]
    coverage_html = "".join(
        f'<span class="coverage">{html.escape(name)}: {html.escape(value)}</span>' for name, value in coverage
    )
    return f"""
    <section class="case" data-case-id="{case_id}" data-row="{html.escape(json.dumps(row_data))}">
      <div class="meta">
        <strong>{case_id}</strong>
        <span>{html.escape(str(row.get("scenario", "all")))}</span>
        <span>{html.escape(str(row["session_date"]))}</span>
        <span class="label">{html.escape(str(row["side"]).upper())}</span>
        <span class="label {pnl_class}">${row["net_pnl"]:.2f}</span>
        <span>{html.escape(str(row.get("outcome", "")))}</span>
        <span>entry {html.escape(fmt_ts(row["entry_time"]))}</span>
        <span>exit {html.escape(fmt_ts(row["exit_time"]))}</span>
      </div>
      <div class="coverage-row">{coverage_html}</div>
      {svg}
      <div class="review-grid">
        <label>status
          <select data-field="review_status">
            <option value="needs_review">needs_review</option>
            <option value="confirmed">confirmed</option>
            <option value="question">question</option>
            <option value="rejected">rejected</option>
          </select>
        </label>
        <label>context
          <select data-field="review_context">
            <option value=""></option>
            <option value="clean_momentum">clean_momentum</option>
            <option value="late_chase">late_chase</option>
            <option value="range_noise">range_noise</option>
            <option value="overlap_risk">overlap_risk</option>
            <option value="news_like_move">news_like_move</option>
            <option value="unclear">unclear</option>
          </select>
        </label>
        <label>quality
          <select data-field="review_quality">
            <option value=""></option>
            <option value="strong">strong</option>
            <option value="medium">medium</option>
            <option value="weak">weak</option>
            <option value="avoid">avoid</option>
          </select>
        </label>
      </div>
      <label class="notes">review notes
        <textarea data-field="review_notes" rows="2"></textarea>
      </label>
    </section>
"""


def render_trade_svg(bars: pd.DataFrame, trade: pd.Series) -> str:
    if bars.empty:
        return '<svg viewBox="0 0 960 320" width="960" height="320"><text x="20" y="40">No candle data</text></svg>'

    width = 960
    height = 320
    left = 64
    right = 24
    top = 22
    bottom = 42
    plot_w = width - left - right
    plot_h = height - top - bottom
    lows = bars["low"].astype(float)
    highs = bars["high"].astype(float)
    reference_prices = [float(lows.min()), float(highs.max()), float(trade["entry"]), float(trade["exit"])]
    for key in ("stop", "target"):
        if key in trade and pd.notna(trade[key]):
            reference_prices.append(float(trade[key]))
    y_min = min(reference_prices)
    y_max = max(reference_prices)
    pad = max((y_max - y_min) * 0.08, 2.0)
    y_min -= pad
    y_max += pad

    timestamps = list(bars["timestamp"])
    n = len(bars)
    step = plot_w / max(n - 1, 1)
    candle_w = max(2.0, min(6.0, step * 0.58))

    def x_at_index(i: int) -> float:
        return left + i * step

    def y_at(price: float) -> float:
        return top + (y_max - price) / (y_max - y_min) * plot_h

    entry_idx = nearest_index(timestamps, trade["entry_time"])
    exit_idx = nearest_index(timestamps, trade["exit_time"])
    entry_x = x_at_index(entry_idx)
    exit_x = x_at_index(exit_idx)
    entry_y = y_at(float(trade["entry"]))
    exit_y = y_at(float(trade["exit"]))

    pieces = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfdff"/>',
    ]

    # Price grid.
    for i in range(5):
        price = y_min + (y_max - y_min) * i / 4
        y = y_at(price)
        pieces.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" stroke="#eef2f7" stroke-width="1"/>')
        pieces.append(f'<text x="8" y="{y + 4:.2f}" font-size="11" fill="#5b6472">{price:.2f}</text>')

    # Bracket levels.
    if "target" in trade and pd.notna(trade["target"]):
        target_y = y_at(float(trade["target"]))
        pieces.append(
            f'<line x1="{left}" y1="{target_y:.2f}" x2="{width - right}" y2="{target_y:.2f}" stroke="#16a34a" stroke-width="1.2" stroke-dasharray="6 4"/>'
        )
        pieces.append(label_box(width - right - 92, target_y - 22, f"T {float(trade['target']):.2f}", "#16a34a"))
    if "stop" in trade and pd.notna(trade["stop"]):
        stop_y = y_at(float(trade["stop"]))
        pieces.append(
            f'<line x1="{left}" y1="{stop_y:.2f}" x2="{width - right}" y2="{stop_y:.2f}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="6 4"/>'
        )
        pieces.append(label_box(width - right - 92, stop_y + 4, f"S {float(trade['stop']):.2f}", "#dc2626"))

    # Holding window.
    hold_x = min(entry_x, exit_x)
    hold_w = abs(exit_x - entry_x)
    pieces.append(f'<rect x="{hold_x:.2f}" y="{top}" width="{hold_w:.2f}" height="{plot_h}" fill="#dcfce7" opacity="0.32"/>')

    # Candles.
    for i, bar in enumerate(bars.itertuples(index=False)):
        x = x_at_index(i)
        open_price = float(bar.open)
        close_price = float(bar.close)
        high_price = float(bar.high)
        low_price = float(bar.low)
        color = "#137b43" if close_price >= open_price else "#b42318"
        y_high = y_at(high_price)
        y_low = y_at(low_price)
        y_open = y_at(open_price)
        y_close = y_at(close_price)
        body_y = min(y_open, y_close)
        body_h = max(abs(y_close - y_open), 1.0)
        pieces.append(f'<line x1="{x:.2f}" y1="{y_high:.2f}" x2="{x:.2f}" y2="{y_low:.2f}" stroke="{color}" stroke-width="1"/>')
        pieces.append(
            f'<rect x="{x - candle_w / 2:.2f}" y="{body_y:.2f}" width="{candle_w:.2f}" height="{body_h:.2f}" fill="{color}" opacity="0.88"/>'
        )

    # Entry/exit lines and markers.
    pieces.extend(
        [
            f'<line x1="{entry_x:.2f}" y1="{top}" x2="{entry_x:.2f}" y2="{top + plot_h}" stroke="#2563eb" stroke-width="1.4" stroke-dasharray="4 3"/>',
            f'<line x1="{exit_x:.2f}" y1="{top}" x2="{exit_x:.2f}" y2="{top + plot_h}" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="4 3"/>',
            f'<line x1="{entry_x:.2f}" y1="{entry_y:.2f}" x2="{exit_x:.2f}" y2="{exit_y:.2f}" stroke="#111827" stroke-width="1.2" opacity="0.55"/>',
            triangle(entry_x, entry_y, "#2563eb", up=True),
            diamond(exit_x, exit_y, "#7c3aed"),
            label_box(entry_x + 6, entry_y - 24, f"E {float(trade['entry']):.2f}", "#2563eb"),
            label_box(exit_x + 6, exit_y + 8, f"X {float(trade['exit']):.2f}", "#7c3aed"),
        ]
    )

    # Time labels.
    tick_indices = sorted(set([0, entry_idx, exit_idx, n - 1]))
    for idx in tick_indices:
        tick_ts = timestamps[idx].tz_convert("America/New_York")
        x = x_at_index(idx)
        pieces.append(f'<text x="{x - 35:.2f}" y="{height - 16}" font-size="11" fill="#5b6472">{tick_ts.strftime("%m-%d %H:%M")}</text>')
    title = (
        f"{fmt_ts(trade['entry_time'])} -> {fmt_ts(trade['exit_time'])} | "
        f"{trade['side'].upper()} {trade_move_display(trade)[1]} | ${float(trade['net_pnl']):.2f}"
    )
    pieces.append(f'<text x="{left}" y="15" font-size="12" fill="#1f2933">{html.escape(title)}</text>')
    pieces.append("</svg>")
    return "".join(pieces)


def optional_number(row: pd.Series, key: str) -> str:
    if key not in row or pd.isna(row[key]):
        return ""
    return row[key]


def format_optional(row: pd.Series, key: str, *, decimals: int = 2) -> str:
    if key not in row or pd.isna(row[key]):
        return ""
    return f"{float(row[key]):.{decimals}f}"


def trade_move_display(row: pd.Series) -> tuple[str, str]:
    if "points" in row and pd.notna(row["points"]):
        return "points", f"{float(row['points']):.2f} pts"
    if "gross_per_share" in row and pd.notna(row["gross_per_share"]):
        return "gross/share", f"{float(row['gross_per_share']):.4f}/share"
    if "net_per_share" in row and pd.notna(row["net_per_share"]):
        return "net/share", f"{float(row['net_per_share']):.4f}/share"
    return "move", f"{float(row['exit']) - float(row['entry']):.4f}"


def nearest_index(timestamps: list[pd.Timestamp], target: pd.Timestamp) -> int:
    if target in timestamps:
        return timestamps.index(target)
    diffs = [abs((ts - target).total_seconds()) for ts in timestamps]
    return int(min(range(len(diffs)), key=diffs.__getitem__))


def triangle(x: float, y: float, color: str, *, up: bool) -> str:
    if up:
        points = [(x, y - 8), (x - 7, y + 7), (x + 7, y + 7)]
    else:
        points = [(x, y + 8), (x - 7, y - 7), (x + 7, y - 7)]
    point_text = " ".join(f"{px:.2f},{py:.2f}" for px, py in points)
    return f'<polygon points="{point_text}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'


def diamond(x: float, y: float, color: str) -> str:
    points = [(x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y)]
    point_text = " ".join(f"{px:.2f},{py:.2f}" for px, py in points)
    return f'<polygon points="{point_text}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'


def label_box(x: float, y: float, text: str, color: str) -> str:
    safe = html.escape(text)
    width = max(58, len(text) * 6.5)
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="18" rx="4" fill="{color}" opacity="0.92"/>'
        f'<text x="{x + 5:.2f}" y="{y + 13:.2f}" font-size="11" fill="#ffffff">{safe}</text>'
    )


def fmt_ts(value: Any) -> str:
    ts = pd.Timestamp(value)
    return ts.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M ET")


if __name__ == "__main__":
    raise SystemExit(main())
