from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from nugget.config import load_config
from nugget.market_data import history_summary, load_history, write_json
from nugget.strategy import generate_plan


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    config = load_config(normalize_config_args(args.config_args))

    if args.command == "probe":
        history = load_history(config.data, refresh=args.refresh)
        print(json.dumps(history_summary(history), indent=2, sort_keys=True))
        return 0

    if args.command in {"scan", "plan"}:
        history = load_history(config.data, refresh=args.refresh)
        plan = generate_plan(history, config)
        output_path = config.data.output_dir / "latest_plan.json"
        write_json(output_path, plan)
        print(render_plan_summary(plan, output_path=output_path))
        return 0

    parser.print_help()
    return 2


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Nugget MNQ intraday system.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command, help_text in (
        ("probe", "Fetch/cache history and print data coverage."),
        ("scan", "Fetch/cache history, generate a plan, and write latest_plan.json."),
        ("plan", "Alias for scan, using cache unless --refresh is passed."),
    ):
        subparser = subparsers.add_parser(command, help=help_text, add_help=True)
        subparser.add_argument("--refresh", action="store_true", help="Refresh provider data instead of using cache.")
        subparser.add_argument(
            "config_args",
            nargs=argparse.REMAINDER,
            help="Additional config args after --, e.g. -- --history-provider schwab.",
        )

    return parser


def normalize_config_args(args: list[str]) -> list[str]:
    if args and args[0] == "--":
        return args[1:]
    return args


def render_plan_summary(plan: dict[str, Any], *, output_path: Path) -> str:
    data = plan["data"]
    session = plan["session"]
    context = plan["context"]
    signal = plan["signal"]
    risk = plan["risk"]

    lines = [
        "Nugget MNQ plan",
        f"- data: {data['provider']} {data['candles']} candles {data['first']} -> {data['last']}",
        f"- session: {session['date_et']} bars={session['bar_count']} latest_et={session['latest_et']}",
        "- opening range: "
        f"high={fmt(context['opening_range']['high'])} "
        f"low={fmt(context['opening_range']['low'])} "
        f"complete={context['opening_range']['complete']}",
        f"- context: vwap={fmt(context['vwap'])} ema_fast={fmt(context['ema_fast'])} "
        f"ema_slow={fmt(context['ema_slow'])} atr={fmt(context['atr_points'])}",
        f"- signal: {signal['side']} {signal['status']} {signal['setup'] or ''}".rstrip(),
        f"- risk: {risk['status']} contracts={risk.get('contracts', 0)} "
        f"stop={fmt(risk.get('stop'))} target={fmt(risk.get('target'))}",
        f"- wrote: {output_path}",
    ]
    if signal.get("reasons"):
        lines.append("- reasons: " + " | ".join(signal["reasons"]))
    if data.get("fallback_from"):
        lines.append(f"- fallback: {data['fallback_from']} -> {data['provider']} ({data.get('fallback_reason')})")
    if data.get("error"):
        lines.append(f"- data error: {data['error']} {data.get('error_detail') or ''}".rstrip())
    return "\n".join(lines)


def fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
