from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RECENT_TRADES = (
    ROOT_DIR
    / "data/research/barrier_composite_float300_cap3_wr_gt60/mnq_recent_30d_trade_review.csv"
)
DEFAULT_CANDLES = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT = (
    ROOT_DIR
    / "data/research/barrier_composite_float300_cap3_wr_gt60/mnq_recent_30d_daily_pnl.svg"
)
WINDOW_DAYS = 30


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a recent daily net-PnL bar chart.")
    parser.add_argument("recent_trades", nargs="?", type=Path, default=DEFAULT_RECENT_TRADES)
    parser.add_argument("candles", nargs="?", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("output_svg", nargs="?", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--title", default="MNQ Recent 30d Daily Net PnL")
    parser.add_argument("--window-days", type=int, default=WINDOW_DAYS)
    parser.add_argument("--scenario", help="Optional scenario filter when the trades CSV has a scenario column.")
    args = parser.parse_args()

    data_end = read_last_timestamp(args.candles)
    start_date = (data_end - timedelta(days=args.window_days)).date()
    end_date = data_end.date()
    rows = build_daily_rows(args.recent_trades, start_date, end_date, scenario=args.scenario)

    args.output_svg.parent.mkdir(parents=True, exist_ok=True)
    args.output_svg.write_text(render_svg(rows, start_date, end_date, args.title), encoding="utf-8")

    output_csv = args.output_csv or args.output_svg.with_suffix(".csv")
    write_daily_csv(output_csv, rows)

    traded_rows = [row for row in rows if row["trade_count"] > 0]
    total_net = sum(row["net_pnl"] for row in rows)
    print(
        json.dumps(
            {
                "output_svg": str(args.output_svg),
                "output_csv": str(output_csv),
                "window_start": start_date.isoformat(),
                "window_end": end_date.isoformat(),
                "days": len(rows),
                "trading_days_with_trades": len(traded_rows),
                "trades": sum(row["trade_count"] for row in rows),
                "total_net_pnl": round(total_net, 2),
                "title": args.title,
            },
            indent=2,
        )
    )
    return 0


def read_last_timestamp(candles_path: Path) -> datetime:
    last_line = ""
    with candles_path.open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell()
        buffer = bytearray()
        while position > 0:
            position -= 1
            handle.seek(position)
            char = handle.read(1)
            if char == b"\n" and buffer:
                break
            buffer.extend(char)
        last_line = bytes(reversed(buffer)).decode("utf-8").strip()
    if not last_line:
        raise ValueError(f"No candle rows found in {candles_path}")
    timestamp = last_line.split(",", 1)[0]
    return datetime.fromisoformat(timestamp.replace("+0000", "+00:00"))


def build_daily_rows(
    recent_trades_path: Path,
    start_date: date,
    end_date: date,
    *,
    scenario: str | None = None,
) -> list[dict[str, object]]:
    pnl_by_date: dict[date, float] = defaultdict(float)
    count_by_date: dict[date, int] = defaultdict(int)
    with recent_trades_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if scenario and row.get("scenario") != scenario:
                continue
            session_date = date.fromisoformat(row["session_date"])
            if start_date <= session_date <= end_date:
                pnl_by_date[session_date] += float(row["net_pnl"])
                count_by_date[session_date] += 1

    rows: list[dict[str, object]] = []
    cumulative = 0.0
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:
            net_pnl = round(pnl_by_date[current], 2)
            cumulative = round(cumulative + net_pnl, 2)
            rows.append(
                {
                    "date": current,
                    "trade_count": count_by_date[current],
                    "net_pnl": net_pnl,
                    "cumulative_net_pnl": cumulative,
                }
            )
        current += timedelta(days=1)
    return rows


def write_daily_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["date", "trade_count", "net_pnl", "cumulative_net_pnl"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "date": row["date"].isoformat(),
                    "trade_count": row["trade_count"],
                    "net_pnl": f"{row['net_pnl']:.2f}",
                    "cumulative_net_pnl": f"{row['cumulative_net_pnl']:.2f}",
                }
            )


def render_svg(rows: list[dict[str, object]], start_date: date, end_date: date, title: str) -> str:
    width = 1180
    height = 660
    margin_left = 86
    margin_right = 50
    margin_top = 108
    margin_bottom = 112
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom
    values = [float(row["net_pnl"]) for row in rows]
    y_min = nice_floor(min(values + [0.0]))
    y_max = nice_ceiling(max(values + [0.0]))
    zero_y = value_to_y(0.0, y_min, y_max, margin_top, chart_height)
    bar_gap = 5
    bar_width = max(12, (chart_width - bar_gap * (len(rows) - 1)) / max(1, len(rows)))
    total_net = sum(values)
    traded_days = sum(1 for row in rows if int(row["trade_count"]) > 0)
    positive_days = sum(1 for row in rows if float(row["net_pnl"]) > 0)
    negative_days = sum(1 for row in rows if float(row["net_pnl"]) < 0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        "<style>",
        "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;fill:#172033}",
        ".title{font-size:24px;font-weight:700}.sub{font-size:13px;fill:#526071}.axis{font-size:12px;fill:#607083}.small{font-size:11px;fill:#607083}.label{font-size:11px;font-weight:600}",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text class="title" x="42" y="42">{html.escape(title)}</text>',
        f'<text class="sub" x="42" y="68">Window {start_date.isoformat()} to {end_date.isoformat()} | total {format_money(total_net)} | days with trades {traded_days} | positive/negative days {positive_days}/{negative_days}</text>',
    ]

    for tick_value in tick_values(y_min, y_max):
        y = value_to_y(tick_value, y_min, y_max, margin_top, chart_height)
        stroke = "#93a1b2" if tick_value == 0 else "#e6ebf1"
        width_line = "1.4" if tick_value == 0 else "1"
        parts.append(
            f'<line x1="{margin_left}" x2="{width - margin_right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{width_line}"/>'
        )
        parts.append(
            f'<text class="axis" x="{margin_left - 12}" y="{y + 4:.1f}" text-anchor="end">{html.escape(format_money(tick_value))}</text>'
        )

    parts.append(
        f'<line x1="{margin_left}" x2="{margin_left}" y1="{margin_top}" y2="{margin_top + chart_height}" stroke="#cbd5e1"/>'
    )
    parts.append(
        f'<line x1="{margin_left}" x2="{width - margin_right}" y1="{margin_top + chart_height}" y2="{margin_top + chart_height}" stroke="#cbd5e1"/>'
    )

    for index, row in enumerate(rows):
        value = float(row["net_pnl"])
        x = margin_left + index * (bar_width + bar_gap)
        y_value = value_to_y(value, y_min, y_max, margin_top, chart_height)
        if value >= 0:
            y = y_value
            height_value = max(1.0, zero_y - y_value)
        else:
            y = zero_y
            height_value = max(1.0, y_value - zero_y)
        color = "#15803d" if value > 0 else "#b91c1c" if value < 0 else "#cbd5e1"
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{height_value:.1f}" fill="{color}" rx="2">'
            f'<title>{row["date"].isoformat()}: {format_money(value)} ({row["trade_count"]} trades)</title></rect>'
        )
        label_y = y - 7 if value >= 0 else y + height_value + 14
        if abs(value) >= 1:
            parts.append(
                f'<text class="label" x="{x + bar_width / 2:.1f}" y="{label_y:.1f}" text-anchor="middle" fill="{color}">{html.escape(short_money(value))}</text>'
            )
        date_label = row["date"].strftime("%m-%d")
        parts.append(
            f'<text class="axis" transform="translate({x + bar_width / 2:.1f},{margin_top + chart_height + 22}) rotate(-45)" text-anchor="end">{date_label}</text>'
        )
        if int(row["trade_count"]) > 0:
            parts.append(
                f'<text class="small" x="{x + bar_width / 2:.1f}" y="{margin_top + chart_height + 56}" text-anchor="middle">{row["trade_count"]}x</text>'
            )

    parts.extend(
        [
            f'<text class="axis" x="{margin_left + chart_width / 2:.1f}" y="{height - 18}" text-anchor="middle">ET session date | green positive | red negative | gray no trade</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts)


def nice_ceiling(value: float) -> float:
    if value <= 0:
        return 100.0
    if value <= 250:
        return 250.0
    if value <= 500:
        return 500.0
    if value <= 1000:
        return 1000.0
    return ((int(value) // 500) + 1) * 500.0


def nice_floor(value: float) -> float:
    if value >= 0:
        return 0.0
    return -nice_ceiling(abs(value))


def tick_values(y_min: float, y_max: float) -> list[float]:
    if y_min == 0 and y_max <= 3000:
        return [0.0, y_max / 3, y_max * 2 / 3, y_max]
    if y_min < 0 < y_max:
        return [y_min, y_min / 2, 0.0, y_max / 2, y_max]
    return [y_min, y_min / 2, 0.0, y_max / 2, y_max]


def value_to_y(value: float, y_min: float, y_max: float, margin_top: int, chart_height: int) -> float:
    return margin_top + (y_max - value) / (y_max - y_min) * chart_height


def format_money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def short_money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):.0f}"


if __name__ == "__main__":
    raise SystemExit(main())
