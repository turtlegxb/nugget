from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_extended_session_klines_v1"
DEFAULT_SYMBOL_PATHS = {
    "TQQQ": ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv",
    "QQQ": ROOT_DIR / "data/training/qqq_1m_730d_polygon.csv",
    "SPY": ROOT_DIR / "data/training/spy_1m_730d_polygon.csv",
    "UVXY": ROOT_DIR / "data/training/uvxy_1m_730d_polygon.csv",
}

ET_TZ = "America/New_York"
PREMARKET_START = 4 * 60
PREMARKET_END = 9 * 60 + 29
PRE60_START = 8 * 60 + 30
RTH_START = 9 * 60 + 30
RTH_END = 15 * 60 + 59
AFTER_START = 16 * 60
AFTER_END = 19 * 60 + 59


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export leak-safe extended-hours 1m K-lines for open-session TQQQ research. "
            "Prior after-hours bars are assigned to the next RTH decision session."
        )
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--recent-days", type=int, default=30)
    parser.add_argument("--symbol-path", action="append", default=[])
    args = parser.parse_args(argv)

    symbol_paths = dict(DEFAULT_SYMBOL_PATHS)
    for item in args.symbol_path:
        symbol, raw_path = parse_symbol_path(item)
        symbol_paths[symbol] = Path(raw_path)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    coverage_frames: list[pd.DataFrame] = []
    source_summaries: dict[str, Any] = {}

    for symbol, path in symbol_paths.items():
        bars = load_bars(path)
        rth_sessions = rth_session_dates(bars)
        exported = build_symbol_extended_rows(symbol, bars, rth_sessions)
        coverage = build_coverage(symbol, exported, rth_sessions)
        frames.append(exported)
        coverage_frames.append(coverage)
        source_summaries[symbol] = source_summary(symbol, path, bars, exported, coverage)

    klines = pd.concat(frames, ignore_index=True).sort_values(
        ["session_date", "symbol", "segment_order", "timestamp"]
    )
    coverage = pd.concat(coverage_frames, ignore_index=True).sort_values(["symbol", "session_date"])

    klines_path = args.out_dir / "extended_session_1m_klines.csv"
    coverage_path = args.out_dir / "extended_session_coverage.csv"
    recent_summary_path = args.out_dir / "recent_30d_extended_session_summary.csv"
    review_path = args.out_dir / "recent_30d_extended_session_review.html"
    report_path = args.out_dir / "extended_session_klines_report.md"
    summary_path = args.out_dir / "extended_session_klines_summary.json"

    klines.to_csv(klines_path, index=False)
    coverage.to_csv(coverage_path, index=False)

    tqqq = klines[klines["symbol"] == "TQQQ"].copy()
    recent_sessions = sorted(tqqq["session_date"].unique())[-max(args.recent_days, 1) :]
    recent_summary = build_recent_summary(tqqq, recent_sessions)
    recent_summary.to_csv(recent_summary_path, index=False)
    review_path.write_text(render_review_html(tqqq, recent_summary, review_path.name), encoding="utf-8")

    summary = {
        "output_dir": str(args.out_dir),
        "klines": str(klines_path),
        "coverage": str(coverage_path),
        "recent_summary": str(recent_summary_path),
        "recent_review": str(review_path),
        "report": str(report_path),
        "symbols": source_summaries,
        "rows": int(len(klines)),
        "sessions": int(coverage["session_date"].nunique()),
        "first_session": str(coverage["session_date"].min()),
        "last_session": str(coverage["session_date"].max()),
        "leak_safety": {
            "premarket_assigned_to_same_rth_session": True,
            "afterhours_assigned_to_next_rth_session": True,
            "afterhours_current_session_not_used_for_same_day_open": True,
        },
    }
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, coverage)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def parse_symbol_path(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise ValueError("--symbol-path must use SYMBOL=/path/to/file.csv")
    symbol, path = item.split("=", 1)
    symbol = symbol.strip().upper()
    if not symbol:
        raise ValueError("--symbol-path symbol cannot be empty")
    return symbol, path.strip()


def load_bars(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    frame["et"] = frame["timestamp"].dt.tz_convert(ET_TZ)
    frame["source_date"] = frame["et"].dt.date.astype(str)
    frame["minute_et"] = frame["et"].dt.hour * 60 + frame["et"].dt.minute
    frame["time_et"] = frame["et"].dt.strftime("%H:%M")
    frame["timestamp_et"] = frame["et"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


def rth_session_dates(bars: pd.DataFrame) -> list[str]:
    counts = (
        bars[bars["minute_et"].between(RTH_START, RTH_END)]
        .groupby("source_date")
        .size()
        .sort_index()
    )
    return [str(session) for session, count in counts.items() if int(count) >= 120]


def build_symbol_extended_rows(symbol: str, bars: pd.DataFrame, rth_sessions: list[str]) -> pd.DataFrame:
    session_index = {session: idx for idx, session in enumerate(rth_sessions)}
    next_session = {
        session: rth_sessions[idx + 1]
        for session, idx in session_index.items()
        if idx + 1 < len(rth_sessions)
    }

    pre = bars[bars["minute_et"].between(PREMARKET_START, PREMARKET_END)].copy()
    pre["symbol"] = symbol
    pre["segment"] = "premarket"
    pre["segment_order"] = 2
    pre["session_date"] = pre["source_date"]

    after = bars[bars["minute_et"].between(AFTER_START, AFTER_END)].copy()
    after["session_date"] = after["source_date"].map(next_session)
    after = after.dropna(subset=["session_date"]).copy()
    after["symbol"] = symbol
    after["segment"] = "prior_after"
    after["segment_order"] = 1

    out = pd.concat([after, pre], ignore_index=True)
    out = out[out["session_date"].isin(set(rth_sessions))].copy()
    out["minutes_before_open"] = out.apply(minutes_before_open, axis=1)
    return out[
        [
            "symbol",
            "session_date",
            "segment",
            "segment_order",
            "source_date",
            "timestamp",
            "timestamp_et",
            "time_et",
            "minute_et",
            "minutes_before_open",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
    ]


def minutes_before_open(row: pd.Series) -> int:
    minute = int(row["minute_et"])
    if row["segment"] == "premarket":
        return RTH_START - minute
    if row["segment"] == "prior_after":
        return RTH_START + (24 * 60 - minute)
    return 0


def build_coverage(symbol: str, rows: pd.DataFrame, rth_sessions: list[str]) -> pd.DataFrame:
    records = []
    grouped = {key: group for key, group in rows.groupby("session_date", sort=True)}
    for session in rth_sessions:
        group = grouped.get(session, pd.DataFrame())
        pre = group[group["segment"] == "premarket"] if not group.empty else group
        after = group[group["segment"] == "prior_after"] if not group.empty else group
        pre60 = pre[pre["minute_et"].between(PRE60_START, PREMARKET_END)] if not pre.empty else pre
        records.append(
            {
                "symbol": symbol,
                "session_date": session,
                "premarket_rows": int(len(pre)),
                "pre60_rows": int(len(pre60)),
                "prior_after_rows": int(len(after)),
                "premarket_complete_ratio": len(pre) / (PREMARKET_END - PREMARKET_START + 1),
                "pre60_complete_ratio": len(pre60) / (PREMARKET_END - PRE60_START + 1),
                "prior_after_complete_ratio": len(after) / (AFTER_END - AFTER_START + 1),
                "first_premarket_et": safe_min(pre, "timestamp_et"),
                "last_premarket_et": safe_max(pre, "timestamp_et"),
                "first_prior_after_et": safe_min(after, "timestamp_et"),
                "last_prior_after_et": safe_max(after, "timestamp_et"),
            }
        )
    return pd.DataFrame(records)


def safe_min(frame: pd.DataFrame, column: str) -> str:
    if frame.empty:
        return ""
    return str(frame[column].min())


def safe_max(frame: pd.DataFrame, column: str) -> str:
    if frame.empty:
        return ""
    return str(frame[column].max())


def source_summary(
    symbol: str,
    path: Path,
    bars: pd.DataFrame,
    exported: pd.DataFrame,
    coverage: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "path": str(path),
        "source_rows": int(len(bars)),
        "exported_rows": int(len(exported)),
        "sessions": int(coverage["session_date"].nunique()),
        "first_timestamp": bars["timestamp"].min().isoformat() if not bars.empty else "",
        "last_timestamp": bars["timestamp"].max().isoformat() if not bars.empty else "",
        "avg_premarket_rows": float(coverage["premarket_rows"].mean()),
        "avg_pre60_rows": float(coverage["pre60_rows"].mean()),
        "avg_prior_after_rows": float(coverage["prior_after_rows"].mean()),
        "pre60_sessions_ge_55": int((coverage["pre60_rows"] >= 55).sum()),
        "premarket_sessions_ge_300": int((coverage["premarket_rows"] >= 300).sum()),
        "prior_after_sessions_ge_180": int((coverage["prior_after_rows"] >= 180).sum()),
    }


def build_recent_summary(tqqq: pd.DataFrame, sessions: list[str]) -> pd.DataFrame:
    records = []
    for session in sessions:
        group = tqqq[tqqq["session_date"] == session].copy()
        pre = group[group["segment"] == "premarket"].sort_values("timestamp")
        after = group[group["segment"] == "prior_after"].sort_values("timestamp")
        pre60 = pre[pre["minute_et"].between(PRE60_START, PREMARKET_END)]
        records.append(
            {
                "session_date": session,
                "prior_after_rows": int(len(after)),
                "premarket_rows": int(len(pre)),
                "pre60_rows": int(len(pre60)),
                "prior_after_return_pct": window_return(after),
                "prior_after_range_pct": window_range(after),
                "premarket_return_pct": window_return(pre),
                "premarket_range_pct": window_range(pre),
                "pre60_return_pct": window_return(pre60),
                "pre60_range_pct": window_range(pre60),
                "premarket_close_pos": close_pos(pre),
                "pre_high": safe_float(pre["high"].max()) if not pre.empty else math.nan,
                "pre_low": safe_float(pre["low"].min()) if not pre.empty else math.nan,
                "pre_close": safe_float(pre.iloc[-1]["close"]) if not pre.empty else math.nan,
            }
        )
    return pd.DataFrame(records)


def window_return(frame: pd.DataFrame) -> float:
    if frame.empty:
        return math.nan
    open_price = safe_float(frame.iloc[0]["open"])
    close = safe_float(frame.iloc[-1]["close"])
    if not math.isfinite(open_price) or abs(open_price) < 1e-12:
        return math.nan
    return (close - open_price) / open_price


def window_range(frame: pd.DataFrame) -> float:
    if frame.empty:
        return math.nan
    open_price = safe_float(frame.iloc[0]["open"])
    high = safe_float(frame["high"].max())
    low = safe_float(frame["low"].min())
    if not math.isfinite(open_price) or abs(open_price) < 1e-12:
        return math.nan
    return (high - low) / open_price


def close_pos(frame: pd.DataFrame) -> float:
    if frame.empty:
        return math.nan
    high = safe_float(frame["high"].max())
    low = safe_float(frame["low"].min())
    close = safe_float(frame.iloc[-1]["close"])
    if not all(math.isfinite(value) for value in (high, low, close)) or high <= low:
        return math.nan
    return (close - low) / (high - low)


def safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def render_review_html(tqqq: pd.DataFrame, recent_summary: pd.DataFrame, file_name: str) -> str:
    cases = []
    for index, row in enumerate(recent_summary.to_dict("records"), start=1):
        bars = tqqq[tqqq["session_date"] == row["session_date"]].copy()
        cases.append(render_case(index, row, bars))
    first = str(recent_summary["session_date"].min()) if not recent_summary.empty else ""
    last = str(recent_summary["session_date"].max()) if not recent_summary.empty else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TQQQ Extended-Time K-Line Review</title>
<style>
:root {{
  --bg: #f6f8fb;
  --panel: #ffffff;
  --ink: #172033;
  --muted: #64748b;
  --line: #d9e1ea;
  --green: #15803d;
  --red: #b42318;
  --blue: #1d4ed8;
}}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}}
header {{
  position: sticky;
  top: 0;
  z-index: 5;
  background: #fff;
  border-bottom: 1px solid var(--line);
  padding: 18px 24px 12px;
}}
h1 {{
  margin: 0 0 8px;
  font-size: 22px;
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
  padding: 18px;
}}
.case {{
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  margin-bottom: 16px;
  overflow: hidden;
}}
.case-head {{
  display: grid;
  grid-template-columns: minmax(160px, 1fr) repeat(6, minmax(104px, .65fr));
  gap: 8px;
  padding: 12px 14px;
  border-bottom: 1px solid var(--line);
  align-items: center;
}}
.case-id {{
  font-size: 15px;
  font-weight: 700;
}}
.metric {{
  color: var(--muted);
  font-size: 12px;
}}
.metric strong {{
  display: block;
  color: var(--ink);
  font-size: 14px;
  margin-top: 2px;
}}
.chart {{
  overflow-x: auto;
  padding: 10px 12px 16px;
}}
svg {{
  max-width: 100%;
  height: auto;
}}
@media (max-width: 860px) {{
  header {{ position: static; }}
  .case-head {{ grid-template-columns: 1fr 1fr; }}
}}
</style>
</head>
<body>
<header>
  <h1>TQQQ Extended-Time K-Line Review</h1>
  <div class="meta">
    <span>Window: {html.escape(first)} to {html.escape(last)}</span>
    <span>Sessions: {len(recent_summary)}</span>
    <span>Source: {html.escape(file_name)}</span>
  </div>
  <div class="meta">
    <span>prior_after is previous RTH session 16:00-19:59 ET</span>
    <span>premarket is current session 04:00-09:29 ET</span>
    <span>both are known before the 09:30 open</span>
  </div>
</header>
<main>
{''.join(cases)}
</main>
</body>
</html>
"""


def render_case(index: int, row: dict[str, Any], bars: pd.DataFrame) -> str:
    return f"""
<section class="case">
  <div class="case-head">
    <div class="case-id">#{index:02d} {html.escape(str(row["session_date"]))}</div>
    {metric_block("Prior after", pct(row.get("prior_after_return_pct")))}
    {metric_block("Premarket", pct(row.get("premarket_return_pct")))}
    {metric_block("Pre60", pct(row.get("pre60_return_pct")))}
    {metric_block("Pre range", pct(row.get("premarket_range_pct")))}
    {metric_block("Pre close pos", ratio(row.get("premarket_close_pos")))}
    {metric_block("Rows", f'{int(row.get("prior_after_rows") or 0)} / {int(row.get("premarket_rows") or 0)}')}
  </div>
  <div class="chart">{render_svg(bars, row)}</div>
</section>
"""


def render_svg(bars: pd.DataFrame, row: dict[str, Any]) -> str:
    width, height = 1120, 340
    left, right, top, bottom = 58, 24, 28, 42
    plot_w = width - left - right
    plot_h = height - top - bottom
    if bars.empty:
        return f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}"><text x="24" y="48">No bars</text></svg>'

    bars = bars.sort_values(["segment_order", "timestamp"]).reset_index(drop=True)
    prices = list(bars["high"].astype(float)) + list(bars["low"].astype(float))
    y_min, y_max = min(prices), max(prices)
    pad = max((y_max - y_min) * 0.08, 0.03)
    y_min -= pad
    y_max += pad

    def y(price: float) -> float:
        return top + (y_max - price) / (y_max - y_min) * plot_h

    def x(idx: int) -> float:
        return left + idx * plot_w / max(len(bars) - 1, 1)

    pieces = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfdff"/>',
    ]
    pieces.extend(segment_backgrounds(bars, left, top, plot_w, plot_h))
    for i in range(5):
        price = y_min + (y_max - y_min) * i / 4
        yy = y(price)
        pieces.append(f'<line x1="{left}" y1="{yy:.2f}" x2="{left + plot_w}" y2="{yy:.2f}" stroke="#e7edf5"/>')
        pieces.append(f'<text x="{left - 8}" y="{yy + 4:.2f}" text-anchor="end" fill="#64748b" font-size="11">{price:.2f}</text>')

    draw_level(pieces, row.get("pre_high"), y, left, left + plot_w, "#ea580c", "pre high")
    draw_level(pieces, row.get("pre_low"), y, left, left + plot_w, "#ea580c", "pre low")
    draw_level(pieces, row.get("pre_close"), y, left, left + plot_w, "#1d4ed8", "pre close")

    step = plot_w / max(len(bars) - 1, 1)
    candle_w = max(1.4, min(5.0, step * 0.55))
    for idx, bar in enumerate(bars.itertuples(index=False)):
        xx = x(idx)
        open_price = float(bar.open)
        high_price = float(bar.high)
        low_price = float(bar.low)
        close_price = float(bar.close)
        color = "#15803d" if close_price >= open_price else "#b42318"
        y_open = y(open_price)
        y_close = y(close_price)
        pieces.append(f'<line x1="{xx:.2f}" y1="{y(high_price):.2f}" x2="{xx:.2f}" y2="{y(low_price):.2f}" stroke="{color}" stroke-width="1"/>')
        pieces.append(
            f'<rect x="{xx - candle_w / 2:.2f}" y="{min(y_open, y_close):.2f}" width="{candle_w:.2f}" height="{max(abs(y_close - y_open), 1.0):.2f}" fill="{color}" opacity="0.84"/>'
        )

    for idx in choose_ticks(bars):
        xx = x(idx)
        label = str(bars.iloc[idx]["timestamp_et"])[5:16].replace("T", " ")
        pieces.append(f'<line x1="{xx:.2f}" y1="{top + plot_h}" x2="{xx:.2f}" y2="{top + plot_h + 4}" stroke="#94a3b8"/>')
        pieces.append(f'<text x="{xx:.2f}" y="{top + plot_h + 19}" text-anchor="middle" fill="#64748b" font-size="11">{html.escape(label)}</text>')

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
    colors = {"prior_after": "#f1f5f9", "premarket": "#fff7ed"}
    pieces: list[str] = []
    labels = list(bars["segment"])
    start = 0
    while start < len(labels):
        label = labels[start]
        end = start
        while end + 1 < len(labels) and labels[end + 1] == label:
            end += 1
        x0 = left + start * plot_w / max(len(labels) - 1, 1)
        x1 = left + end * plot_w / max(len(labels) - 1, 1)
        width = max(x1 - x0, 2)
        pieces.append(
            f'<rect x="{x0:.2f}" y="{top}" width="{width:.2f}" height="{plot_h}" fill="{colors.get(label, "#ffffff")}" opacity="0.72"/>'
        )
        pieces.append(f'<text x="{x0 + 6:.2f}" y="{top + 15}" fill="#64748b" font-size="11">{html.escape(str(label))}</text>')
        start = end + 1
    return pieces


def draw_level(
    pieces: list[str],
    value: Any,
    y_func: Any,
    x0: float,
    x1: float,
    color: str,
    label: str,
) -> None:
    price = safe_float(value)
    if not math.isfinite(price):
        return
    yy = y_func(price)
    pieces.append(f'<line x1="{x0}" y1="{yy:.2f}" x2="{x1}" y2="{yy:.2f}" stroke="{color}" stroke-width="1.1" stroke-dasharray="5 4"/>')
    pieces.append(f'<text x="{x1 - 6}" y="{yy - 4:.2f}" text-anchor="end" fill="{color}" font-size="11">{html.escape(label)} {price:.2f}</text>')


def choose_ticks(bars: pd.DataFrame) -> list[int]:
    if len(bars) <= 8:
        return list(range(len(bars)))
    anchors = []
    seen = set()
    for idx, text in enumerate(bars["timestamp_et"]):
        if str(text)[14:16] == "00":
            label = str(text)[:16]
            if label not in seen:
                anchors.append(idx)
                seen.add(label)
    if len(anchors) < 5:
        anchors = [round(i * (len(bars) - 1) / 5) for i in range(6)]
    return sorted(set(int(idx) for idx in anchors[:10]))


def metric_block(label: str, value: str) -> str:
    return f'<div class="metric">{html.escape(label)}<strong>{html.escape(value)}</strong></div>'


def pct(value: Any) -> str:
    number = safe_float(value)
    return "n/a" if not math.isfinite(number) else f"{number * 100:.2f}%"


def ratio(value: Any) -> str:
    number = safe_float(value)
    return "n/a" if not math.isfinite(number) else f"{number:.2f}"


def write_report(path: Path, summary: dict[str, Any], coverage: pd.DataFrame) -> None:
    lines = [
        "# TQQQ Extended-Session K-Lines",
        "",
        "## Scope",
        "",
        "- `prior_after`: previous RTH session `16:00-19:59 ET`, assigned to the next RTH session.",
        "- `premarket`: current RTH session `04:00-09:29 ET`.",
        "- The exported `session_date` is the decision session for open-session models.",
        "- This avoids using same-day after-hours information for a post-open decision.",
        "",
        "## Outputs",
        "",
        f"- K-lines: `{summary['klines']}`",
        f"- Coverage: `{summary['coverage']}`",
        f"- Recent daily review: `{summary['recent_review']}`",
        f"- Recent summary: `{summary['recent_summary']}`",
        "",
        "## Coverage",
        "",
        "| symbol | sessions | rows | avg pre | avg pre60 | avg prior after | pre60 >=55 | pre >=300 | prior after >=180 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for symbol, item in summary["symbols"].items():
        lines.append(
            f"| {symbol} | {item['sessions']} | {item['exported_rows']} | "
            f"{item['avg_premarket_rows']:.1f} | {item['avg_pre60_rows']:.1f} | "
            f"{item['avg_prior_after_rows']:.1f} | {item['pre60_sessions_ge_55']} | "
            f"{item['premarket_sessions_ge_300']} | {item['prior_after_sessions_ge_180']} |"
        )
    weak = coverage[
        (coverage["symbol"] == "TQQQ")
        & ((coverage["pre60_rows"] < 55) | (coverage["premarket_rows"] < 250) | (coverage["prior_after_rows"] < 120))
    ]
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- rows: {summary['rows']}",
            f"- sessions: {summary['sessions']} ({summary['first_session']} -> {summary['last_session']})",
            "- leak safety: prior after-hours is shifted to next RTH session; premarket stays same session.",
            f"- TQQQ weak-coverage sessions under simple thresholds: {len(weak)}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
