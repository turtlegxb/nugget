from __future__ import annotations

import argparse
import csv
import html
import json
import math
from datetime import date, time
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_extended_composite_meta_gate_lower_thresholds_v1/composite_meta_gate_pre60_risk_on_q0.35_trades.csv"
)
DEFAULT_CANDLES = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_FEATURES = ROOT_DIR / "data/research/tqqq_extended_hours_features_v1/extended_hours_features.csv"
DEFAULT_OUT = (
    ROOT_DIR
    / "data/research/tqqq_extended_composite_meta_gate_lower_thresholds_v1/pre60_risk_on_q035_extended_context_review.html"
)

ET_TZ = "America/New_York"
WINDOW_DAYS = 30
POST_EXIT_MINUTES = 20


def main() -> int:
    parser = argparse.ArgumentParser(description="Render extended-hours K-line context for recent TQQQ trades.")
    parser.add_argument("trades", nargs="?", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("candles", nargs="?", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("features", nargs="?", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--window-days", type=int, default=WINDOW_DAYS)
    parser.add_argument("--post-exit-minutes", type=int, default=POST_EXIT_MINUTES)
    parser.add_argument("--title", default="TQQQ Extended-Hours Context Review")
    args = parser.parse_args()

    candles = pd.read_csv(args.candles, parse_dates=["timestamp"])
    candles = candles.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    candles["et"] = candles["timestamp"].dt.tz_convert(ET_TZ)
    candles["session_date"] = candles["et"].dt.date
    candles["et_time"] = candles["et"].dt.time

    trades = pd.read_csv(args.trades, parse_dates=["entry_time", "exit_time"])
    trades["session_date_obj"] = pd.to_datetime(trades["session_date"]).dt.date
    data_end = candles["timestamp"].max()
    end_date = data_end.tz_convert(ET_TZ).date()
    start_date = end_date - pd.Timedelta(days=args.window_days)
    recent = trades[trades["session_date_obj"] >= start_date].copy()
    recent = recent.sort_values(["entry_time", "exit_time"]).reset_index(drop=True)

    features = pd.read_csv(args.features)
    features_by_date = {
        date.fromisoformat(str(row["session_date"])): row for row in features.to_dict("records")
    }

    summary_path = args.output.with_suffix(".csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_summary(summary_path, recent, features_by_date)
    args.output.write_text(
        build_html(
            recent=recent,
            candles=candles,
            features_by_date=features_by_date,
            trades_path=args.trades,
            candles_path=args.candles,
            features_path=args.features,
            summary_path=summary_path,
            data_end=data_end,
            start_date=start_date,
            post_exit_minutes=args.post_exit_minutes,
            title=args.title,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "summary_csv": str(summary_path),
                "review_start": str(start_date),
                "data_end": data_end.isoformat(),
                "trades": int(len(recent)),
            },
            indent=2,
        )
    )
    return 0


def write_summary(path: Path, trades: pd.DataFrame, features_by_date: dict[date, dict[str, Any]]) -> None:
    fields = [
        "review_id",
        "session_date",
        "entry_time",
        "exit_time",
        "side",
        "entry",
        "exit",
        "net_pnl",
        "outcome",
        "tqqq_pre60_return_pct",
        "qqq_pre60_return_pct",
        "uvxy_pre60_return_pct",
        "x_pre60_risk_on_pct",
        "tqqq_pre60_range_pct",
        "tqqq_open_930_gap_pct",
        "tqqq_pre60_close_pos",
        "tqqq_prior_after_return_pct",
        "tqqq_prior_after_range_pct",
        "tqqq_pre60_rows",
        "qqq_pre60_rows",
        "uvxy_pre60_rows",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for idx, row in enumerate(trades.to_dict("records"), start=1):
            session = row["session_date_obj"]
            feat = features_by_date.get(session, {})
            writer.writerow(
                {
                    "review_id": f"extctx_{idx:04d}",
                    "session_date": row.get("session_date", ""),
                    "entry_time": row.get("entry_time", ""),
                    "exit_time": row.get("exit_time", ""),
                    "side": row.get("side", ""),
                    "entry": row.get("entry", ""),
                    "exit": row.get("exit", ""),
                    "net_pnl": row.get("net_pnl", ""),
                    "outcome": row.get("outcome", ""),
                    **{name: clean_value(feat.get(name)) for name in fields[9:]},
                }
            )


def build_html(
    *,
    recent: pd.DataFrame,
    candles: pd.DataFrame,
    features_by_date: dict[date, dict[str, Any]],
    trades_path: Path,
    candles_path: Path,
    features_path: Path,
    summary_path: Path,
    data_end: pd.Timestamp,
    start_date: date,
    post_exit_minutes: int,
    title: str,
) -> str:
    total_pnl = float(recent["net_pnl"].sum()) if not recent.empty else 0.0
    wins = int((recent["net_pnl"] > 0).sum()) if not recent.empty else 0
    win_rate = wins / len(recent) if len(recent) else 0.0
    sections = []
    for idx, row in recent.iterrows():
        session = row["session_date_obj"]
        feat = features_by_date.get(session, {})
        bars = trade_context_bars(candles, row, feat, post_exit_minutes)
        sections.append(render_case(idx + 1, row, feat, render_context_svg(bars, row, feat)))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{
  color-scheme: light;
  --bg: #f7fafc;
  --panel: #ffffff;
  --ink: #172033;
  --muted: #637083;
  --line: #d8e0e8;
  --green: #15803d;
  --red: #b42318;
  --blue: #1d4ed8;
  --purple: #6d28d9;
}}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}}
header {{
  padding: 22px 28px 14px;
  border-bottom: 1px solid var(--line);
  background: #fff;
  position: sticky;
  top: 0;
  z-index: 5;
}}
h1 {{
  font-size: 22px;
  margin: 0 0 10px;
  letter-spacing: 0;
}}
.meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
  color: var(--muted);
  font-size: 13px;
}}
main {{
  max-width: 1180px;
  margin: 0 auto;
  padding: 18px 18px 42px;
}}
.case {{
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  margin: 0 0 16px;
  overflow: hidden;
}}
.case-head {{
  display: grid;
  grid-template-columns: minmax(180px, 1.2fr) repeat(4, minmax(92px, .65fr));
  gap: 8px;
  align-items: center;
  padding: 12px 14px;
  border-bottom: 1px solid var(--line);
}}
.case-id {{
  font-size: 15px;
  font-weight: 700;
}}
.metric {{
  font-size: 12px;
  color: var(--muted);
}}
.metric strong {{
  display: block;
  color: var(--ink);
  font-size: 14px;
  margin-top: 2px;
}}
.metrics {{
  display: grid;
  grid-template-columns: repeat(7, minmax(120px, 1fr));
  gap: 8px;
  padding: 10px 14px 0;
}}
.chart {{
  overflow-x: auto;
  padding: 8px 10px 14px;
}}
svg {{
  max-width: 100%;
  height: auto;
}}
a {{
  color: var(--blue);
}}
@media (max-width: 820px) {{
  header {{ position: static; }}
  .case-head {{ grid-template-columns: 1fr 1fr; }}
  .metrics {{ grid-template-columns: 1fr 1fr; }}
}}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <div class="meta">
    <span>Window: {html.escape(str(start_date))} to {html.escape(str(data_end.tz_convert(ET_TZ).date()))}</span>
    <span>Trades: {len(recent)}</span>
    <span>Win rate: {win_rate:.1%}</span>
    <span>Net PnL: ${total_pnl:,.2f}</span>
    <span><a href="{html.escape(summary_path.name)}">CSV export</a></span>
  </div>
  <div class="meta">
    <span>Trades: {html.escape(str(trades_path))}</span>
    <span>Candles: {html.escape(str(candles_path))}</span>
    <span>Features: {html.escape(str(features_path))}</span>
  </div>
</header>
<main>
{''.join(sections)}
</main>
</body>
</html>
"""


def trade_context_bars(
    candles: pd.DataFrame,
    trade: pd.Series,
    feat: dict[str, Any],
    post_exit_minutes: int,
) -> pd.DataFrame:
    session = trade["session_date_obj"]
    prev_session = parse_date(feat.get("tqqq_prev_session_date"))
    exit_end = pd.Timestamp(trade["exit_time"]) + pd.Timedelta(minutes=post_exit_minutes)
    current_mask = (
        (candles["session_date"] == session)
        & (candles["et_time"] >= time(4, 0))
        & (candles["timestamp"] <= exit_end)
    )
    if prev_session:
        prior_mask = (
            (candles["session_date"] == prev_session)
            & (candles["et_time"] >= time(16, 0))
            & (candles["et_time"] <= time(19, 59))
        )
        mask = prior_mask | current_mask
    else:
        mask = current_mask
    return candles[mask].copy().reset_index(drop=True)


def render_case(idx: int, row: pd.Series, feat: dict[str, Any], svg: str) -> str:
    pnl = float(row.get("net_pnl", 0.0))
    pnl_color = "var(--green)" if pnl >= 0 else "var(--red)"
    side = str(row.get("side", "")).upper()
    entry_et = pd.Timestamp(row["entry_time"]).tz_convert(ET_TZ).strftime("%Y-%m-%d %H:%M")
    exit_et = pd.Timestamp(row["exit_time"]).tz_convert(ET_TZ).strftime("%H:%M")
    return f"""
<section class="case">
  <div class="case-head">
    <div class="case-id">#{idx:02d} {html.escape(str(row.get('session_date', '')))} {side}</div>
    <div class="metric">Entry ET<strong>{html.escape(entry_et)}</strong></div>
    <div class="metric">Exit ET<strong>{html.escape(exit_et)}</strong></div>
    <div class="metric">Entry / Exit<strong>{fmt_price(row.get('entry'))} / {fmt_price(row.get('exit'))}</strong></div>
    <div class="metric">Net PnL<strong style="color:{pnl_color}">${pnl:,.2f}</strong></div>
  </div>
  <div class="metrics">
    {metric_block("TQQQ pre60", pct(feat.get("tqqq_pre60_return_pct")))}
    {metric_block("QQQ pre60", pct(feat.get("qqq_pre60_return_pct")))}
    {metric_block("UVXY pre60", pct(feat.get("uvxy_pre60_return_pct")))}
    {metric_block("Risk-on pre60", pct(feat.get("x_pre60_risk_on_pct")))}
    {metric_block("TQQQ pre60 range", pct(feat.get("tqqq_pre60_range_pct")))}
    {metric_block("Open gap", pct(feat.get("tqqq_open_930_gap_pct")))}
    {metric_block("Pre60 close pos", ratio(feat.get("tqqq_pre60_close_pos")))}
  </div>
  <div class="chart">{svg}</div>
</section>
"""


def render_context_svg(bars: pd.DataFrame, trade: pd.Series, feat: dict[str, Any]) -> str:
    width, height = 1120, 390
    left, right, top, bottom = 58, 24, 28, 48
    plot_w = width - left - right
    plot_h = height - top - bottom
    if bars.empty:
        return f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}"><text x="24" y="48">No extended-hours candle data</text></svg>'

    prices = list(bars["high"].astype(float)) + list(bars["low"].astype(float))
    for key in ("tqqq_prev_rth_close", "tqqq_open_930", "tqqq_pre_high", "tqqq_pre_low"):
        value = to_float(feat.get(key))
        if value is not None:
            prices.append(value)
    entry = to_float(trade.get("entry"))
    exit_price = to_float(trade.get("exit"))
    if entry is not None:
        prices.append(entry)
    if exit_price is not None:
        prices.append(exit_price)
    y_min, y_max = min(prices), max(prices)
    pad = max((y_max - y_min) * 0.08, 0.05)
    y_min -= pad
    y_max += pad

    def y(price: float) -> float:
        return top + (y_max - price) / (y_max - y_min) * plot_h

    def x_for_index(index: int) -> float:
        return left + index * plot_w / max(len(bars) - 1, 1)

    def x_for_time(ts: Any) -> float | None:
        target = pd.Timestamp(ts)
        if target.tzinfo is None:
            target = target.tz_localize("UTC")
        diffs = (bars["timestamp"] - target).abs()
        if diffs.empty:
            return None
        index = int(diffs.idxmin())
        return x_for_index(index)

    pieces = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfdff"/>',
    ]
    pieces.extend(segment_backgrounds(bars, left, top, plot_w, plot_h))

    for i in range(5):
        price = y_min + (y_max - y_min) * i / 4
        yy = y(price)
        pieces.append(f'<line x1="{left}" y1="{yy:.2f}" x2="{left + plot_w}" y2="{yy:.2f}" stroke="#e8eef5" stroke-width="1"/>')
        pieces.append(f'<text x="{left - 8}" y="{yy + 4:.2f}" text-anchor="end" fill="#637083" font-size="11">{price:.2f}</text>')

    draw_level(pieces, feat.get("tqqq_prev_rth_close"), y, left, left + plot_w, "#64748b", "prev close")
    draw_level(pieces, feat.get("tqqq_open_930"), y, left, left + plot_w, "#0f766e", "09:30")
    draw_level(pieces, feat.get("tqqq_pre_high"), y, left, left + plot_w, "#ea580c", "pre high")
    draw_level(pieces, feat.get("tqqq_pre_low"), y, left, left + plot_w, "#ea580c", "pre low")

    step = plot_w / max(len(bars) - 1, 1)
    candle_w = max(1.6, min(5.0, step * 0.55))
    for idx, bar in enumerate(bars.itertuples(index=False)):
        x = x_for_index(idx)
        open_price = float(bar.open)
        high_price = float(bar.high)
        low_price = float(bar.low)
        close_price = float(bar.close)
        color = "#15803d" if close_price >= open_price else "#b42318"
        y_high = y(high_price)
        y_low = y(low_price)
        y_open = y(open_price)
        y_close = y(close_price)
        body_y = min(y_open, y_close)
        body_h = max(abs(y_close - y_open), 1.0)
        pieces.append(f'<line x1="{x:.2f}" y1="{y_high:.2f}" x2="{x:.2f}" y2="{y_low:.2f}" stroke="{color}" stroke-width="1"/>')
        pieces.append(
            f'<rect x="{x - candle_w / 2:.2f}" y="{body_y:.2f}" width="{candle_w:.2f}" height="{body_h:.2f}" fill="{color}" opacity="0.84"/>'
        )

    mark_time(pieces, bars, pd.Timestamp(trade["entry_time"]), x_for_time, top, plot_h, "#1d4ed8", "entry")
    mark_time(pieces, bars, pd.Timestamp(trade["exit_time"]), x_for_time, top, plot_h, "#6d28d9", "exit")

    open_ts = pd.Timestamp(f"{trade['session_date_obj']} 09:30", tz=ET_TZ).tz_convert("UTC")
    mark_time(pieces, bars, open_ts, x_for_time, top, plot_h, "#0f766e", "open")

    tick_indices = choose_time_ticks(bars)
    for idx in tick_indices:
        x = x_for_index(idx)
        label = bars.iloc[idx]["et"].strftime("%m-%d %H:%M")
        pieces.append(f'<line x1="{x:.2f}" y1="{top + plot_h}" x2="{x:.2f}" y2="{top + plot_h + 4}" stroke="#94a3b8"/>')
        pieces.append(f'<text x="{x:.2f}" y="{top + plot_h + 20}" text-anchor="middle" fill="#637083" font-size="11">{html.escape(label)}</text>')

    pieces.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#cbd5e1"/>')
    pieces.append("</svg>")
    return "".join(pieces)


def segment_backgrounds(
    bars: pd.DataFrame,
    left: float,
    top: float,
    plot_w: float,
    plot_h: float,
) -> list[str]:
    labels = [segment_label(value) for value in bars["et"]]
    colors = {
        "prior after": "#f1f5f9",
        "premarket": "#fff7ed",
        "rth": "#ecfdf5",
    }
    pieces: list[str] = []
    start = 0
    while start < len(labels):
        label = labels[start]
        end = start
        while end + 1 < len(labels) and labels[end + 1] == label:
            end += 1
        if label in colors:
            x0 = left + start * plot_w / max(len(labels) - 1, 1)
            x1 = left + end * plot_w / max(len(labels) - 1, 1)
            width = max(x1 - x0, 2)
            pieces.append(
                f'<rect x="{x0:.2f}" y="{top}" width="{width:.2f}" height="{plot_h}" fill="{colors[label]}" opacity="0.72"/>'
            )
            pieces.append(f'<text x="{x0 + 6:.2f}" y="{top + 15}" fill="#64748b" font-size="11">{label}</text>')
        start = end + 1
    return pieces


def segment_label(ts: pd.Timestamp) -> str:
    local_time = ts.time()
    if time(16, 0) <= local_time <= time(19, 59):
        return "prior after"
    if time(4, 0) <= local_time <= time(9, 29):
        return "premarket"
    if time(9, 30) <= local_time <= time(16, 0):
        return "rth"
    return "other"


def draw_level(
    pieces: list[str],
    value: Any,
    y_func: Any,
    x0: float,
    x1: float,
    color: str,
    label: str,
) -> None:
    price = to_float(value)
    if price is None:
        return
    yy = y_func(price)
    pieces.append(f'<line x1="{x0}" y1="{yy:.2f}" x2="{x1}" y2="{yy:.2f}" stroke="{color}" stroke-width="1.1" stroke-dasharray="5 4"/>')
    pieces.append(f'<text x="{x1 - 6}" y="{yy - 4:.2f}" text-anchor="end" fill="{color}" font-size="11">{html.escape(label)} {price:.2f}</text>')


def mark_time(
    pieces: list[str],
    bars: pd.DataFrame,
    ts: pd.Timestamp,
    x_func: Any,
    top: float,
    plot_h: float,
    color: str,
    label: str,
) -> None:
    if bars.empty:
        return
    x = x_func(ts)
    if x is None:
        return
    pieces.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}" stroke="{color}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    pieces.append(f'<text x="{x + 5:.2f}" y="{top + 30}" fill="{color}" font-size="12" font-weight="700">{html.escape(label)}</text>')


def choose_time_ticks(bars: pd.DataFrame) -> list[int]:
    if len(bars) <= 8:
        return list(range(len(bars)))
    anchors: list[int] = []
    seen_labels: set[str] = set()
    for idx, ts in enumerate(bars["et"]):
        label = ts.strftime("%m-%d %H:%M")
        if ts.minute == 0 and label not in seen_labels:
            anchors.append(idx)
            seen_labels.add(label)
    if len(anchors) < 5:
        anchors = [round(i * (len(bars) - 1) / 5) for i in range(6)]
    return sorted(set(int(i) for i in anchors[:10]))


def metric_block(label: str, value: str) -> str:
    return f'<div class="metric">{html.escape(label)}<strong>{html.escape(value)}</strong></div>'


def pct(value: Any) -> str:
    number = to_float(value)
    return "n/a" if number is None else f"{number * 100:.2f}%"


def ratio(value: Any) -> str:
    number = to_float(value)
    return "n/a" if number is None else f"{number:.2f}"


def fmt_price(value: Any) -> str:
    number = to_float(value)
    return "n/a" if number is None else f"{number:.2f}"


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def clean_value(value: Any) -> Any:
    number = to_float(value)
    if number is None:
        return ""
    return number


def parse_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value)
    if not text or text == "nan":
        return None
    return date.fromisoformat(text)


if __name__ == "__main__":
    raise SystemExit(main())
