from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from scripts.tqqq_live_config import (
        CURRENT_STRATEGY_DIR,
        CURRENT_STRATEGY_LABEL,
        broker_remark_prefix_from_env,
        normalize_broker_remark_prefix,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution path.
    from tqqq_live_config import (  # type: ignore
        CURRENT_STRATEGY_DIR,
        CURRENT_STRATEGY_LABEL,
        broker_remark_prefix_from_env,
        normalize_broker_remark_prefix,
    )

DEFAULT_ORDER_SHEET = CURRENT_STRATEGY_DIR / "multiobjective_top_orders.csv"
DEFAULT_OUT_DIR = CURRENT_STRATEGY_DIR / "futu_sim_executor"
DEFAULT_STRATEGY_LABEL = CURRENT_STRATEGY_LABEL
DEFAULT_PAPER_POLICY = "original_limit"
DEFAULT_CODE = "US.TQQQ"
ORDER_REMARK_PREFIX = broker_remark_prefix_from_env()
EXIT_REMARK_TOKEN = "exit"
REAL_CONFIRMATION_PHRASE = "I_ACCEPT_REAL_TQQQ_TRADING"
NY_TZ = ZoneInfo("America/New_York")
OPEN_ORDER_STATUSES = {
    "SUBMITTING",
    "SUBMITTED",
    "WAITING_SUBMIT",
    "FILLED_PART",
}
BROKER_MUTATION_CSV_COLUMNS = [
    "submitted_at_utc",
    "order_id",
    "exec_order_key",
    "remark",
    "session_date",
    "signal_index",
    "code",
    "side",
    "qty",
    "price",
    "action",
    "ret",
    "message",
]
BROKER_EXIT_DECISION_CSV_COLUMNS = [
    "decided_at_utc",
    "exec_order_key",
    "remark",
    "session_date",
    "signal_index",
    "code",
    "entry_dealt_qty",
    "fill_price",
    "target_distance",
    "stop_distance",
    "target_price",
    "stop_price",
    "hold_minutes",
    "fill_time_et",
    "timeout_at_et",
    "exit_reason",
    "exit_qty",
    "exit_price",
    "exit_remark",
    "action",
    "message",
]


@dataclass(frozen=True)
class FutuEnv:
    host: str
    port: int
    acc_id: int
    security_firm: str
    trd_env: str


def main(argv: list[str] | None = None) -> int:
    global ORDER_REMARK_PREFIX
    parser = argparse.ArgumentParser(
        description=(
            "Submit and reconcile the current TQQQ pct0088 candidate through a Futu OpenD account. "
            "Default mode is SIMULATE dry-run sync; no order is sent unless --place-orders, "
            "--cancel-open, or --monitor-exits --place-exit-orders is supplied. REAL is guarded "
            "by explicit preflight / confirmation flags."
        )
    )
    parser.add_argument("--probe", type=Path, default=DEFAULT_ORDER_SHEET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--session-date", default=current_ny_date())
    parser.add_argument("--strategy-label", default=DEFAULT_STRATEGY_LABEL)
    parser.add_argument("--paper-policy", default=DEFAULT_PAPER_POLICY)
    parser.add_argument("--code", default=DEFAULT_CODE)
    parser.add_argument(
        "--order-remark-prefix",
        default=ORDER_REMARK_PREFIX,
        help="Broker order remark prefix used for strategy attribution.",
    )
    parser.add_argument(
        "--execution-policy",
        choices=("none", "best-score-per-signal", "most-patient-per-signal", "least-patient-per-signal"),
        default="best-score-per-signal",
        help="Collapse historical same-signal variants into executable live tickets.",
    )
    parser.add_argument("--include-future-signals", action="store_true")
    parser.add_argument("--allow-non-today-submit", action="store_true")
    parser.add_argument("--max-submit-orders", type=int, default=0, help="0 means no cap.")
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--place-orders", action="store_true")
    parser.add_argument("--cancel-open", action="store_true")
    parser.add_argument(
        "--allow-multiple-active-orders",
        action="store_true",
        help="Disable the default one-active-entry/position guard. Keep off for the current main strategy.",
    )
    parser.add_argument("--monitor-exits", action="store_true", help="Scan filled strategy entries and decide target/stop/timeout exits.")
    parser.add_argument(
        "--place-exit-orders",
        action="store_true",
        help="Submit SELL exit orders for triggered exits. Requires --monitor-exits; REAL requires safety gates.",
    )
    parser.add_argument("--monitor-seconds", type=int, default=0, help="0 means one exit-monitor pass; positive values poll until elapsed.")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument(
        "--cancel-stale-entries",
        action="store_true",
        help="Cancel open strategy entry orders after signal_time + entry_timeout_bars.",
    )
    parser.add_argument("--exit-price-offset-cents", type=float, default=1.0)
    parser.add_argument(
        "--exit-price-mode",
        choices=("marketable", "trigger"),
        default="marketable",
        help="marketable uses bid/last minus offset for SELL exits; trigger uses target/stop/last reference prices.",
    )
    parser.add_argument("--order-session", choices=("RTH", "ALL", "ETH"), default="RTH")
    parser.add_argument(
        "--trd-env",
        choices=("SIMULATE", "REAL"),
        default=os.environ.get("FUTU_TRD_ENV", "SIMULATE").upper(),
        help="Futu trading environment. Defaults to SIMULATE. REAL requires explicit safety gates.",
    )
    parser.add_argument(
        "--real-preflight",
        action="store_true",
        help="REAL-account read-only preflight. Cannot be combined with order/cancel mutation flags.",
    )
    parser.add_argument(
        "--i-understand-real-money",
        action="store_true",
        help="Required for any REAL order/cancel mutation.",
    )
    parser.add_argument(
        "--real-trading-confirmation",
        default=os.environ.get("NUGGET_REAL_TRADING_CONFIRMATION", ""),
        help=f"Required exact phrase for REAL mutation: {REAL_CONFIRMATION_PHRASE}",
    )
    parser.add_argument("--host", default=os.environ.get("FUTU_OPEND_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FUTU_OPEND_PORT", "11111")))
    parser.add_argument("--acc-id", type=int, default=int(os.environ.get("FUTU_ACC_ID", "0") or "0"))
    parser.add_argument("--security-firm", default=os.environ.get("FUTU_SECURITY_FIRM", "N/A"))
    args = parser.parse_args(argv)
    ORDER_REMARK_PREFIX = normalize_broker_remark_prefix(args.order_remark_prefix)

    if int(args.max_submit_orders) < 0:
        raise SystemExit("--max-submit-orders must be a non-negative integer; 0 means no cap outside REAL entry mutation.")
    if args.place_orders and args.cancel_open:
        raise SystemExit("Use either --place-orders or --cancel-open, not both.")
    if args.cancel_open and args.monitor_exits:
        raise SystemExit("Use either --cancel-open or --monitor-exits, not both.")
    if args.place_exit_orders and not args.monitor_exits:
        raise SystemExit("--place-exit-orders requires --monitor-exits.")
    if not args.code.startswith("US."):
        raise SystemExit("This executor is intentionally scoped to US equities. Expected code like US.TQQQ.")
    enforce_environment_safety(args)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    futu = import_futu()
    env, accounts = resolve_account(futu, args)
    plan = build_plan(args)

    trade_ctx = create_trade_context(futu, args, env)
    quote_ctx = create_quote_context(futu, args, env) if args.monitor_exits else None
    try:
        broker_orders = query_orders(futu, trade_ctx, env)
        positions = query_positions(futu, trade_ctx, env)
        accinfo = query_accinfo(futu, trade_ctx, env)
        exit_decisions: list[dict[str, Any]] = []
        exit_submit_results: list[dict[str, Any]] = []
        if args.cancel_open:
            cancel_results = cancel_open_strategy_orders(
                futu,
                trade_ctx,
                env,
                broker_orders,
                session_date=str(args.session_date),
            )
            broker_orders = query_orders(futu, trade_ctx, env)
            submit_results: list[dict[str, Any]] = []
        else:
            cancel_results = []
            if args.cancel_stale_entries:
                stale_cancel_results = cancel_stale_entry_orders(futu, trade_ctx, env, plan, broker_orders)
                cancel_results.extend(stale_cancel_results)
                if stale_cancel_results:
                    broker_orders = query_orders(futu, trade_ctx, env)
                    positions = query_positions(futu, trade_ctx, env)
            if args.place_orders:
                submit_results = submit_plan_orders(futu, trade_ctx, env, args, plan, broker_orders, positions)
                broker_orders = query_orders(futu, trade_ctx, env)
                positions = query_positions(futu, trade_ctx, env)
            else:
                submit_results = []
        if args.monitor_exits:
            assert quote_ctx is not None
            monitor_decisions, monitor_results = monitor_exits(
                futu=futu,
                trade_ctx=trade_ctx,
                quote_ctx=quote_ctx,
                env=env,
                args=args,
                plan=plan,
            )
            exit_decisions.extend(monitor_decisions)
            exit_submit_results.extend(monitor_results)
            broker_orders = query_orders(futu, trade_ctx, env)
            positions = query_positions(futu, trade_ctx, env)
            accinfo = query_accinfo(futu, trade_ctx, env)
    finally:
        if quote_ctx is not None:
            quote_ctx.close()
        trade_ctx.close()

    outputs = write_outputs(
        args=args,
        env=env,
        accounts=accounts,
        plan=plan,
        broker_orders=broker_orders,
        positions=positions,
        accinfo=accinfo,
        submit_results=submit_results,
        cancel_results=cancel_results,
        exit_decisions=exit_decisions,
        exit_submit_results=exit_submit_results,
    )
    print(json.dumps(outputs["summary"], indent=2, sort_keys=True))
    return 0


def import_futu() -> Any:
    try:
        import futu
        from futu import (  # noqa: F401
            ModifyOrderOp,
            OpenSecTradeContext,
            OrderStatus,
            OrderType,
            RET_OK,
            SecurityFirm,
            Session,
            TimeInForce,
            TrdEnv,
            TrdMarket,
            TrdSide,
        )
    except ImportError as exc:
        raise SystemExit(f"futu-api is unavailable in this environment: {exc}") from exc
    return futu


def enforce_environment_safety(args: argparse.Namespace) -> None:
    mutating = has_mutating_action(args)
    if args.trd_env == "SIMULATE":
        if args.real_preflight:
            raise SystemExit("--real-preflight is only valid with --trd-env REAL.")
        return

    if args.trd_env != "REAL":
        raise SystemExit(f"Unsupported --trd-env: {args.trd_env}")
    if args.real_preflight and mutating:
        raise SystemExit("--real-preflight cannot be combined with order/cancel mutation flags.")
    if args.allow_non_today_submit:
        raise SystemExit("REAL mode refuses --allow-non-today-submit.")
    if args.include_future_signals:
        raise SystemExit("REAL mode refuses --include-future-signals.")
    if args.allow_multiple_active_orders:
        raise SystemExit("REAL mode refuses --allow-multiple-active-orders for this strategy.")
    if not mutating:
        return
    if args.place_orders and int(args.max_submit_orders) <= 0:
        raise SystemExit("REAL entry mutation requires --max-submit-orders greater than 0.")
    if os.environ.get("NUGGET_ALLOW_REAL_TRADING", "") != "1":
        raise SystemExit("REAL mutation requires NUGGET_ALLOW_REAL_TRADING=1.")
    if not args.i_understand_real_money:
        raise SystemExit("REAL mutation requires --i-understand-real-money.")
    if str(args.real_trading_confirmation) != REAL_CONFIRMATION_PHRASE:
        raise SystemExit(f"REAL mutation requires --real-trading-confirmation {REAL_CONFIRMATION_PHRASE!r}.")
    if not int(args.acc_id or 0):
        raise SystemExit("REAL mutation requires an explicit --acc-id / FUTU_ACC_ID.")


def has_mutating_action(args: argparse.Namespace) -> bool:
    return bool(args.place_orders or args.cancel_open or args.cancel_stale_entries or args.place_exit_orders)


def resolve_account(futu: Any, args: argparse.Namespace) -> tuple[FutuEnv, pd.DataFrame]:
    ctx = create_trade_context_for_accounts(futu, args)
    try:
        ret, data = ctx.get_acc_list()
    finally:
        ctx.close()
    if ret != futu.RET_OK:
        raise SystemExit(f"Unable to query Futu accounts from OpenD: {data}")
    accounts = data.copy()
    if args.acc_id:
        matched = accounts[accounts["acc_id"].astype(str) == str(args.acc_id)]
        if matched.empty:
            raise SystemExit(f"FUTU_ACC_ID/--acc-id {args.acc_id} was not found in OpenD account list.")
        selected = matched.iloc[0]
        validate_selected_account(selected, args)
    elif args.trd_env == "REAL":
        selected = select_us_real_account(accounts, args)
    else:
        selected = select_us_sim_account(accounts)
    acc_id = int(selected["acc_id"])
    security_firm = str(args.security_firm or "N/A")
    if security_firm == "N/A":
        firm_value = str(selected.get("security_firm", "N/A"))
        security_firm = firm_value if firm_value and firm_value != "nan" else "N/A"
    return FutuEnv(args.host, int(args.port), acc_id, security_firm, args.trd_env), accounts


def select_us_sim_account(accounts: pd.DataFrame) -> pd.Series:
    if accounts.empty:
        raise SystemExit("OpenD returned no accounts.")
    frame = accounts.copy()
    sim = frame[frame["trd_env"].astype(str).str.upper() == "SIMULATE"].copy()
    sim = sim[sim.apply(lambda row: market_auth_contains(row.get("trdmarket_auth"), "US"), axis=1)]
    active = sim[sim.get("acc_status", "").astype(str).str.upper().eq("ACTIVE")] if "acc_status" in sim.columns else sim
    if active.empty:
        raise SystemExit("No active US SIMULATE account found in OpenD. Open Futu and enable a US paper account first.")
    stock_option = active[active.get("sim_acc_type", "").astype(str).str.contains("STOCK_AND_OPTION", na=False)]
    if not stock_option.empty:
        return stock_option.iloc[0]
    return active.iloc[0]


def select_us_real_account(accounts: pd.DataFrame, args: argparse.Namespace) -> pd.Series:
    eligible = eligible_real_accounts(accounts)
    if eligible.empty:
        raise SystemExit("No active US REAL non-MASTER account found in OpenD.")
    if len(eligible) > 1:
        preview = eligible[[column for column in ["acc_id", "uni_card_num", "acc_role", "trdmarket_auth", "security_firm"] if column in eligible.columns]]
        raise SystemExit(
            "Multiple US REAL non-MASTER accounts found. Re-run with explicit --acc-id. "
            f"Candidates: {preview.to_dict('records')}"
        )
    return eligible.iloc[0]


def eligible_real_accounts(accounts: pd.DataFrame) -> pd.DataFrame:
    if accounts.empty:
        return accounts.head(0).copy()
    frame = accounts.copy()
    frame = frame[frame["trd_env"].astype(str).str.upper() == "REAL"].copy()
    frame = frame[frame.apply(lambda row: market_auth_contains(row.get("trdmarket_auth"), "US"), axis=1)]
    if "acc_role" in frame.columns:
        frame = frame[~frame["acc_role"].astype(str).str.upper().eq("MASTER")].copy()
    if "acc_status" in frame.columns:
        frame = frame[frame["acc_status"].astype(str).str.upper().eq("ACTIVE")].copy()
    return frame


def validate_selected_account(selected: pd.Series, args: argparse.Namespace) -> None:
    selected_env = str(selected.get("trd_env", "")).upper()
    if selected_env and selected_env != args.trd_env:
        raise SystemExit(f"--acc-id {args.acc_id} is {selected_env}, but --trd-env is {args.trd_env}.")
    if not market_auth_contains(selected.get("trdmarket_auth"), "US"):
        raise SystemExit(f"--acc-id {args.acc_id} does not advertise US trading auth.")
    if args.trd_env == "REAL" and str(selected.get("acc_role", "")).upper() == "MASTER":
        raise SystemExit("--acc-id points to a REAL MASTER account; refusing to use it for strategy orders.")


def market_auth_contains(value: Any, market: str) -> bool:
    if isinstance(value, (list, tuple, set)):
        return market in {str(item) for item in value}
    return market in str(value).replace("[", "").replace("]", "").replace("'", "").split(", ")


def create_trade_context_for_accounts(futu: Any, args: argparse.Namespace) -> Any:
    security_firm = to_security_firm(futu, args.security_firm)
    return futu.OpenSecTradeContext(
        filter_trdmarket=futu.TrdMarket.NONE,
        host=args.host,
        port=int(args.port),
        security_firm=security_firm,
    )


def create_trade_context(futu: Any, args: argparse.Namespace, env: FutuEnv) -> Any:
    return futu.OpenSecTradeContext(
        filter_trdmarket=futu.TrdMarket.NONE,
        host=env.host,
        port=env.port,
        security_firm=to_security_firm(futu, env.security_firm),
    )


def create_quote_context(futu: Any, args: argparse.Namespace, env: FutuEnv) -> Any:
    return futu.OpenQuoteContext(host=env.host, port=env.port)


def to_security_firm(futu: Any, value: str) -> Any:
    value = str(value or "N/A")
    if value in ("", "N/A", "NONE", "nan"):
        return futu.SecurityFirm.NONE
    return getattr(futu.SecurityFirm, value, value)


def build_plan(args: argparse.Namespace) -> pd.DataFrame:
    if not args.probe.exists():
        raise SystemExit(f"Probe/order sheet not found: {args.probe}")
    frame = pd.read_csv(args.probe)
    frame = normalize_order_sheet(frame, args)
    required = {
        "strategy_label",
        "paper_policy",
        "session_date",
        "signal_time",
        "signal_index",
        "side",
        "paper_limit_price",
        "estimated_intended_qty",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"Probe/order sheet missing required columns: {missing}")
    frame["session_date"] = frame["session_date"].astype(str)
    frame = frame[
        (frame["strategy_label"].astype(str) == args.strategy_label)
        & (frame["paper_policy"].astype(str) == args.paper_policy)
        & (frame["session_date"] == str(args.session_date))
    ].copy()
    if frame.empty:
        return empty_plan()

    frame["signal_time_utc"] = pd.to_datetime(frame["signal_time"], utc=True, errors="coerce")
    frame["signal_time_et"] = frame["signal_time_utc"].dt.tz_convert(NY_TZ)
    if not args.include_future_signals:
        now_et = datetime.now(NY_TZ)
        frame = frame[frame["signal_time_et"] <= now_et].copy()
    if frame.empty:
        return empty_plan()

    frame["paper_limit_price"] = pd.to_numeric(frame["paper_limit_price"], errors="coerce")
    frame["estimated_intended_qty"] = pd.to_numeric(frame["estimated_intended_qty"], errors="coerce").fillna(0).astype(int)
    frame["ml_score"] = pd.to_numeric(frame.get("ml_score"), errors="coerce") if "ml_score" in frame else math.nan
    frame["ml_fill_probability"] = (
        pd.to_numeric(frame.get("ml_fill_probability"), errors="coerce")
        if "ml_fill_probability" in frame
        else math.nan
    )
    frame = frame[(frame["paper_limit_price"].notna()) & (frame["estimated_intended_qty"] > 0)].copy()
    if frame.empty:
        return empty_plan()

    signal_counts = (
        frame.groupby(["session_date", "signal_index"], dropna=False).size().rename("source_candidate_rows_for_signal")
    )
    frame = frame.merge(signal_counts, on=["session_date", "signal_index"], how="left")
    signal_groups_before = frame[["session_date", "signal_index"]].drop_duplicates().shape[0]
    frame = collapse_execution_policy(frame, args.execution_policy)
    frame["source_signal_groups"] = signal_groups_before
    frame["code"] = args.code
    frame["trd_side"] = frame["side"].map(lambda side: "BUY" if str(side).lower() == "long" else "SELL")
    frame["qty"] = frame["estimated_intended_qty"].astype(int)
    frame["price"] = frame["paper_limit_price"].round(2)
    frame["order_session"] = args.order_session
    frame["fill_outside_rth"] = args.order_session in {"ALL", "ETH"}
    frame["exec_order_key"] = frame.apply(exec_order_key, axis=1)
    frame["remark"] = frame["exec_order_key"].map(lambda key: f"{ORDER_REMARK_PREFIX}:{key}")
    frame["submit_eligible"] = True
    frame["submit_block_reason"] = ""
    frame = frame.sort_values(["session_date", "signal_index", "price"]).reset_index(drop=True)
    now_et = datetime.now(NY_TZ)
    if "entry_timeout_bars" in frame.columns:
        entry_timeout = pd.to_numeric(frame["entry_timeout_bars"], errors="coerce").fillna(1)
    else:
        entry_timeout = pd.Series(1, index=frame.index, dtype=float)
    timeout_at = frame["signal_time_et"] + pd.to_timedelta(entry_timeout, unit="m")
    expired = timeout_at < now_et
    frame.loc[expired, "submit_eligible"] = False
    frame.loc[expired, "submit_block_reason"] = "blocked_by_entry_timeout_elapsed"
    if args.max_submit_orders and args.max_submit_orders > 0:
        eligible_index = frame.index[frame["submit_eligible"].astype(bool)]
        over_index = eligible_index[int(args.max_submit_orders) :]
        frame.loc[over_index, "submit_eligible"] = False
        frame.loc[over_index, "submit_block_reason"] = "blocked_by_max_submit_orders"
    keep = [
        "exec_order_key",
        "remark",
        "strategy_label",
        "paper_policy",
        "session_date",
        "signal_time",
        "signal_time_et",
        "signal_index",
        "minute",
        "side",
        "code",
        "trd_side",
        "qty",
        "price",
        "paper_limit_price",
        "original_limit_price",
        "entry_timeout_bars",
        "estimated_intended_qty",
        "wf_position_scale",
        "ml_score",
        "ml_fill_probability",
        "touch_hit",
        "through_1c_hit",
        "through_2c_hit",
        "through_3c_hit",
        "wf_target_per_share",
        "wf_stop_per_share",
        "wf_max_hold_minutes",
        "order_session",
        "fill_outside_rth",
        "source_candidate_rows_for_signal",
        "source_signal_groups",
        "submit_eligible",
        "submit_block_reason",
    ]
    return frame[[column for column in keep if column in frame.columns]].sort_values(
        ["session_date", "signal_index", "price"]
    )


def normalize_order_sheet(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    if "strategy_label" not in out.columns:
        out["strategy_label"] = args.strategy_label
    if "paper_policy" not in out.columns:
        out["paper_policy"] = args.paper_policy
    if "paper_limit_price" not in out.columns and "limit_price" in out.columns:
        out["paper_limit_price"] = out["limit_price"]
    if "original_limit_price" not in out.columns:
        out["original_limit_price"] = out.get("paper_limit_price", out.get("limit_price", math.nan))
    if "estimated_intended_qty" not in out.columns:
        out["estimated_intended_qty"] = out.apply(lambda row: estimate_order_qty(row, args), axis=1)
    return out


def estimate_order_qty(row: pd.Series, args: argparse.Namespace) -> int:
    price = finite_float(row.get("paper_limit_price", row.get("limit_price")), default=math.nan)
    stop = finite_float(row.get("wf_stop_per_share"), default=math.nan)
    if not math.isfinite(price) or not math.isfinite(stop) or price <= 0 or stop <= 0:
        return 0
    commission_side = float(args.commission_per_share_side)
    max_risk = math.floor(float(args.daily_loss_limit) / max(stop + 2.0 * commission_side, 1e-9))
    max_capital = math.floor(float(args.initial_capital) / max(price + commission_side, 1e-9))
    scale = finite_float(row.get("wf_position_scale", row.get("position_scale", 1.0)), default=1.0)
    return int(math.floor(max(0, min(max_risk, max_capital)) * max(0.0, scale)))


def finite_float(value: Any, *, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def empty_plan() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "exec_order_key",
            "remark",
            "strategy_label",
            "paper_policy",
            "session_date",
            "signal_time",
            "signal_time_et",
            "signal_index",
            "side",
            "code",
            "trd_side",
            "qty",
            "price",
            "submit_eligible",
            "submit_block_reason",
        ]
    )


def collapse_execution_policy(frame: pd.DataFrame, policy: str) -> pd.DataFrame:
    if policy == "none":
        return frame.sort_values(["session_date", "signal_index", "paper_limit_price"]).copy()
    sort_columns: list[str]
    ascending: list[bool]
    if policy == "best-score-per-signal":
        sort_columns = ["session_date", "signal_index", "ml_score", "ml_fill_probability", "paper_limit_price"]
        ascending = [True, True, False, False, True]
    elif policy == "most-patient-per-signal":
        sort_columns = ["session_date", "signal_index", "paper_limit_price", "entry_timeout_bars"]
        ascending = [True, True, True, False]
    elif policy == "least-patient-per-signal":
        sort_columns = ["session_date", "signal_index", "paper_limit_price", "entry_timeout_bars"]
        ascending = [True, True, False, False]
    else:
        raise ValueError(f"Unknown execution policy: {policy}")
    return (
        frame.sort_values(sort_columns, ascending=ascending)
        .drop_duplicates(["session_date", "signal_index"], keep="first")
        .reset_index(drop=True)
    )


def exec_order_key(row: pd.Series) -> str:
    raw = "|".join(
        [
            str(row.get("strategy_label", "")),
            str(row.get("paper_policy", "")),
            str(row.get("session_date", "")),
            str(row.get("signal_index", "")),
            str(row.get("side", "")),
            f"{float(row.get('paper_limit_price', 0.0)):.2f}",
            str(row.get("entry_timeout_bars", "")),
        ]
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def query_orders(futu: Any, ctx: Any, env: FutuEnv) -> pd.DataFrame:
    ret, data = ctx.order_list_query(
        trd_env=trd_env_value(futu, env),
        acc_id=env.acc_id,
        refresh_cache=True,
        order_market=futu.TrdMarket.US,
    )
    if ret != futu.RET_OK:
        raise SystemExit(f"Futu order_list_query failed: {data}")
    return data.copy()


def query_positions(futu: Any, ctx: Any, env: FutuEnv) -> pd.DataFrame:
    ret, data = ctx.position_list_query(
        trd_env=trd_env_value(futu, env),
        acc_id=env.acc_id,
        refresh_cache=True,
        position_market=futu.TrdMarket.US,
    )
    if ret != futu.RET_OK:
        return pd.DataFrame([{"query_error": str(data)}])
    return data.copy()


def query_accinfo(futu: Any, ctx: Any, env: FutuEnv) -> pd.DataFrame:
    ret, data = ctx.accinfo_query(
        trd_env=trd_env_value(futu, env),
        acc_id=env.acc_id,
        refresh_cache=True,
        currency="USD",
    )
    if ret != futu.RET_OK:
        return pd.DataFrame([{"query_error": str(data)}])
    return data.copy()


def query_snapshot(futu: Any, quote_ctx: Any, code: str) -> pd.DataFrame:
    ret, data = quote_ctx.get_market_snapshot([code])
    if ret != futu.RET_OK:
        return pd.DataFrame([{"code": code, "query_error": str(data)}])
    return data.copy()


def submit_plan_orders(
    futu: Any,
    ctx: Any,
    env: FutuEnv,
    args: argparse.Namespace,
    plan: pd.DataFrame,
    broker_orders: pd.DataFrame,
    positions: pd.DataFrame,
) -> list[dict[str, Any]]:
    today_et = current_ny_date()
    if str(args.session_date) != today_et and not args.allow_non_today_submit:
        raise SystemExit(
            f"Refusing to submit non-today orders: session_date={args.session_date}, today_et={today_et}. "
            "Pass --allow-non-today-submit only for deliberate simulation tests."
        )
    if args.execution_policy == "none":
        duplicated = int((plan.groupby(["session_date", "signal_index"]).size() > 1).sum()) if not plan.empty else 0
        if duplicated:
            raise SystemExit("Refusing to submit non-collapsed same-signal variants. Choose an execution policy.")

    existing_remarks = set()
    if not broker_orders.empty and "remark" in broker_orders.columns:
        existing_remarks = set(broker_orders["remark"].dropna().astype(str))
    rows = plan[plan["submit_eligible"].astype(bool)].copy()
    results: list[dict[str, Any]] = []
    active_guard = not bool(args.allow_multiple_active_orders)
    has_active = has_active_strategy_exposure(broker_orders, positions, args.code)
    submitted_this_run = False
    for row in rows.to_dict("records"):
        remark = str(row["remark"])
        if remark in existing_remarks:
            results.append({**base_result(row), "action": "skip_duplicate_remark", "ret": "", "message": ""})
            continue
        if str(row.get("side", "")).lower() != "long":
            results.append({**base_result(row), "action": "skip_unsupported_side", "ret": "", "message": row.get("side", "")})
            continue
        if active_guard and (has_active or submitted_this_run):
            reason = "existing_active_strategy_exposure" if has_active else "submitted_one_entry_this_run"
            results.append({**base_result(row), "action": "skip_single_active_guard", "ret": "", "message": reason})
            continue
        session = getattr(futu.Session, str(row.get("order_session", "RTH")), futu.Session.RTH)
        ret, data = ctx.place_order(
            price=float(row["price"]),
            qty=int(row["qty"]),
            code=str(row["code"]),
            trd_side=futu.TrdSide.BUY,
            order_type=futu.OrderType.NORMAL,
            trd_env=trd_env_value(futu, env),
            acc_id=env.acc_id,
            remark=remark,
            time_in_force=futu.TimeInForce.DAY,
            fill_outside_rth=bool(row.get("fill_outside_rth", False)),
            session=session,
        )
        result = {**base_result(row), "action": "place_order", "ret": int(ret), "message": ""}
        if ret == futu.RET_OK and hasattr(data, "to_dict"):
            records = data.to_dict("records")
            if records:
                result.update({f"futu_{key}": value for key, value in records[0].items()})
        else:
            result["message"] = str(data)
        results.append(result)
        if ret == futu.RET_OK:
            submitted_this_run = True
    return results


def monitor_exits(
    *,
    futu: Any,
    trade_ctx: Any,
    quote_ctx: Any,
    env: FutuEnv,
    args: argparse.Namespace,
    plan: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    decisions: list[dict[str, Any]] = []
    submit_results: list[dict[str, Any]] = []
    deadline = time.monotonic() + max(0, int(args.monitor_seconds))
    first_pass = True
    while first_pass or (int(args.monitor_seconds) > 0 and time.monotonic() < deadline):
        first_pass = False
        broker_orders = query_orders(futu, trade_ctx, env)
        positions = query_positions(futu, trade_ctx, env)
        snapshot = query_snapshot(futu, quote_ctx, args.code)
        pass_decisions, pass_results = monitor_exits_once(
            futu=futu,
            trade_ctx=trade_ctx,
            env=env,
            args=args,
            plan=plan,
            broker_orders=broker_orders,
            positions=positions,
            snapshot=snapshot,
        )
        decisions.extend(pass_decisions)
        submit_results.extend(pass_results)
        if int(args.monitor_seconds) <= 0:
            break
        sleep_for = min(float(args.poll_seconds), max(0.0, deadline - time.monotonic()))
        if sleep_for > 0:
            time.sleep(sleep_for)
    return decisions, submit_results


def monitor_exits_once(
    *,
    futu: Any,
    trade_ctx: Any,
    env: FutuEnv,
    args: argparse.Namespace,
    plan: pd.DataFrame,
    broker_orders: pd.DataFrame,
    positions: pd.DataFrame,
    snapshot: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    now_utc = datetime.now(UTC)
    now_et = now_utc.astimezone(NY_TZ)
    snapshot_row = snapshot.iloc[0].to_dict() if not snapshot.empty else {}
    current_price = snapshot_current_price(snapshot_row)
    bid_price = numeric_first(snapshot_row, ["bid_price", "bid_price1", "bid1_price", "bid"], default=math.nan)
    ask_price = numeric_first(snapshot_row, ["ask_price", "ask_price1", "ask1_price", "ask"], default=math.nan)
    strategy_orders = filter_strategy_orders(broker_orders)
    plan_by_key = {str(row["exec_order_key"]): row for row in plan.to_dict("records") if row.get("exec_order_key")}
    sellable_qty = max(0, int(math.floor(position_sellable_qty(positions, args.code))))
    reserved_sell_qty = max(0, int(math.floor(open_sell_order_qty(broker_orders, args.code))))
    available_qty = max(0, sellable_qty - reserved_sell_qty)
    used_qty = 0
    decisions: list[dict[str, Any]] = []
    submit_results: list[dict[str, Any]] = []

    if strategy_orders.empty:
        return decisions, submit_results

    for order in strategy_orders.to_dict("records"):
        if not is_entry_order(order):
            continue
        exec_key = remark_exec_key(order.get("remark"))
        plan_row = plan_by_key.get(exec_key)
        base = {
            "decided_at_utc": now_utc.isoformat(),
            "decided_at_et": now_et.isoformat(),
            "exec_order_key": exec_key,
            "entry_order_id": order.get("order_id", ""),
            "entry_remark": order.get("remark", ""),
            "code": order.get("code", args.code),
            "session_date": plan_row.get("session_date", args.session_date) if plan_row else args.session_date,
            "signal_index": plan_row.get("signal_index", "") if plan_row else "",
            "snapshot_query_error": snapshot_row.get("query_error", ""),
            "current_price": round_float(current_price),
            "bid_price": round_float(bid_price),
            "ask_price": round_float(ask_price),
            "sellable_qty": sellable_qty,
            "reserved_sell_qty": reserved_sell_qty,
            "available_qty_before_this_decision": max(0, available_qty - used_qty),
            "place_exit_orders": bool(args.place_exit_orders),
            "exit_price_mode": args.exit_price_mode,
        }
        if not exec_key:
            decisions.append({**base, "action": "skip_missing_exec_key", "message": "entry remark cannot be parsed"})
            continue
        if plan_row is None:
            decisions.append({**base, "action": "skip_plan_not_found", "message": "entry key is not in today's executable plan"})
            continue
        if has_existing_exit_order(strategy_orders, exec_key):
            decisions.append({**base, "action": "skip_existing_exit_order", "message": "exit order already exists for this entry"})
            continue
        dealt_qty = int(math.floor(numeric_first(order, ["dealt_qty", "dealt_quantity"], default=0.0)))
        if dealt_qty <= 0:
            decisions.append({**base, "action": "hold_entry_not_filled", "entry_dealt_qty": dealt_qty, "message": ""})
            continue
        if not math.isfinite(current_price) or current_price <= 0:
            decisions.append({**base, "action": "skip_snapshot_unavailable", "entry_dealt_qty": dealt_qty, "message": "no current price"})
            continue

        fill_price = numeric_first(order, ["dealt_avg_price", "avg_price", "price"], default=float(plan_row.get("price", math.nan)))
        target_distance = finite_float(plan_row.get("wf_target_per_share"), default=math.nan)
        stop_distance = finite_float(plan_row.get("wf_stop_per_share"), default=math.nan)
        hold_minutes = int(finite_float(plan_row.get("wf_max_hold_minutes"), default=0.0))
        if not all(math.isfinite(value) and value > 0 for value in (fill_price, target_distance, stop_distance)) or hold_minutes <= 0:
            decisions.append(
                {
                    **base,
                    "action": "skip_invalid_exit_spec",
                    "entry_dealt_qty": dealt_qty,
                    "fill_price": round_float(fill_price),
                    "target_distance": round_float(target_distance),
                    "stop_distance": round_float(stop_distance),
                    "hold_minutes": hold_minutes,
                    "message": "missing target/stop/hold fields",
                }
            )
            continue

        target_price = fill_price + target_distance
        stop_price = fill_price - stop_distance
        fill_time_et = entry_fill_time_et(order, plan_row)
        timeout_at_et = fill_time_et + timedelta(minutes=hold_minutes)
        exit_reason = ""
        if current_price >= target_price:
            exit_reason = "target"
        elif current_price <= stop_price:
            exit_reason = "stop"
        elif now_et >= timeout_at_et:
            exit_reason = "timeout"

        exit_qty = min(dealt_qty, max(0, available_qty - used_qty))
        decision = {
            **base,
            "entry_dealt_qty": dealt_qty,
            "fill_price": round_price(fill_price),
            "target_distance": round_price(target_distance),
            "stop_distance": round_price(stop_distance),
            "target_price": round_price(target_price),
            "stop_price": round_price(stop_price),
            "hold_minutes": hold_minutes,
            "fill_time_et": fill_time_et.isoformat(),
            "timeout_at_et": timeout_at_et.isoformat(),
            "exit_reason": exit_reason,
            "exit_qty": exit_qty,
        }
        if not exit_reason:
            decisions.append({**decision, "action": "hold_exit_not_triggered", "message": ""})
            continue
        if exit_qty <= 0:
            decisions.append({**decision, "action": "skip_no_sellable_qty", "message": "no unreserved sellable position"})
            continue

        exit_price = exit_order_price(args, exit_reason, current_price, bid_price, target_price, stop_price)
        exit_remark = exit_remark_for(exec_key, exit_reason)
        decision = {
            **decision,
            "exit_price": round_price(exit_price),
            "exit_remark": exit_remark,
            "action": "submit_exit_order" if args.place_exit_orders else "dry_run_exit_order",
            "message": "",
        }
        decisions.append(decision)
        if args.place_exit_orders:
            result = submit_exit_order(
                futu=futu,
                ctx=trade_ctx,
                env=env,
                args=args,
                decision=decision,
            )
            submit_results.append(result)
        used_qty += exit_qty
    return decisions, submit_results


def submit_exit_order(
    *,
    futu: Any,
    ctx: Any,
    env: FutuEnv,
    args: argparse.Namespace,
    decision: dict[str, Any],
) -> dict[str, Any]:
    session = getattr(futu.Session, str(args.order_session), futu.Session.RTH)
    result = {
        "submitted_at_utc": datetime.now(UTC).isoformat(),
        "exec_order_key": decision.get("exec_order_key", ""),
        "remark": decision.get("exit_remark", ""),
        "session_date": decision.get("session_date", ""),
        "signal_index": decision.get("signal_index", ""),
        "code": decision.get("code", args.code),
        "side": "SELL",
        "qty": int(decision.get("exit_qty", 0) or 0),
        "price": float(decision.get("exit_price", 0.0) or 0.0),
        "exit_reason": decision.get("exit_reason", ""),
        "action": "place_exit_order",
        "ret": "",
        "message": "",
    }
    ret, data = ctx.place_order(
        price=float(result["price"]),
        qty=int(result["qty"]),
        code=str(result["code"]),
        trd_side=futu.TrdSide.SELL,
        order_type=futu.OrderType.NORMAL,
        trd_env=trd_env_value(futu, env),
        acc_id=env.acc_id,
        remark=str(result["remark"]),
        time_in_force=futu.TimeInForce.DAY,
        fill_outside_rth=args.order_session in {"ALL", "ETH"},
        session=session,
    )
    result["ret"] = int(ret)
    if ret == futu.RET_OK and hasattr(data, "to_dict"):
        records = data.to_dict("records")
        if records:
            result.update({f"futu_{key}": value for key, value in records[0].items()})
    else:
        result["message"] = str(data)
    return result


def cancel_open_strategy_orders(
    futu: Any,
    ctx: Any,
    env: FutuEnv,
    broker_orders: pd.DataFrame,
    *,
    session_date: str,
) -> list[dict[str, Any]]:
    if broker_orders.empty:
        return []
    frame = broker_orders.copy()
    status = (
        frame["order_status"].map(normalized_text)
        if "order_status" in frame.columns
        else pd.Series("", index=frame.index, dtype=str)
    )
    frame = frame[
        frame.get("remark", "").astype(str).str.startswith(f"{ORDER_REMARK_PREFIX}:")
        & status.isin(OPEN_ORDER_STATUSES)
    ].copy()
    results: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        ret, data = ctx.modify_order(
            futu.ModifyOrderOp.CANCEL,
            order_id=str(row["order_id"]),
            qty=float(row.get("qty", 0) or 0),
            price=float(row.get("price", 0) or 0),
            trd_env=trd_env_value(futu, env),
            acc_id=env.acc_id,
        )
        results.append(
            {
                "submitted_at_utc": datetime.now(UTC).isoformat(),
                "order_id": row.get("order_id", ""),
                "exec_order_key": remark_exec_key(row.get("remark")),
                "remark": row.get("remark", ""),
                "session_date": str(session_date),
                "code": row.get("code", ""),
                "side": order_side(row),
                "qty": row.get("qty", ""),
                "price": row.get("price", ""),
                "action": "cancel_order",
                "ret": int(ret),
                "message": "" if ret == futu.RET_OK else str(data),
            }
        )
    return results


def cancel_stale_entry_orders(
    futu: Any,
    ctx: Any,
    env: FutuEnv,
    plan: pd.DataFrame,
    broker_orders: pd.DataFrame,
) -> list[dict[str, Any]]:
    if broker_orders.empty or plan.empty:
        return []
    plan_by_key = {str(row["exec_order_key"]): row for row in plan.to_dict("records") if row.get("exec_order_key")}
    results: list[dict[str, Any]] = []
    now_et = datetime.now(NY_TZ)
    for row in filter_strategy_orders(broker_orders).to_dict("records"):
        if not is_entry_order(row):
            continue
        if order_status(row) not in OPEN_ORDER_STATUSES:
            continue
        exec_key = remark_exec_key(row.get("remark"))
        plan_row = plan_by_key.get(exec_key)
        if not plan_row:
            continue
        signal_time = parse_time_et(plan_row.get("signal_time_et")) or parse_time_et(plan_row.get("signal_time"))
        if signal_time is None:
            continue
        timeout_bars = int(finite_float(plan_row.get("entry_timeout_bars"), default=1.0))
        timeout_at = signal_time + timedelta(minutes=max(1, timeout_bars))
        if now_et <= timeout_at:
            continue
        ret, data = ctx.modify_order(
            futu.ModifyOrderOp.CANCEL,
            order_id=str(row["order_id"]),
            qty=float(row.get("qty", 0) or 0),
            price=float(row.get("price", 0) or 0),
            trd_env=trd_env_value(futu, env),
            acc_id=env.acc_id,
        )
        results.append(
            {
                "submitted_at_utc": datetime.now(UTC).isoformat(),
                "order_id": row.get("order_id", ""),
                "exec_order_key": exec_key,
                "remark": row.get("remark", ""),
                "session_date": plan_row.get("session_date", ""),
                "signal_index": plan_row.get("signal_index", ""),
                "code": row.get("code", ""),
                "side": "BUY",
                "qty": row.get("qty", ""),
                "price": row.get("price", ""),
                "action": "cancel_stale_entry_timeout",
                "ret": int(ret),
                "message": "" if ret == futu.RET_OK else str(data),
                "signal_time_et": signal_time.isoformat(),
                "timeout_at_et": timeout_at.isoformat(),
            }
        )
    return results


def base_result(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "submitted_at_utc": datetime.now(UTC).isoformat(),
        "exec_order_key": row.get("exec_order_key", ""),
        "remark": row.get("remark", ""),
        "session_date": row.get("session_date", ""),
        "signal_index": row.get("signal_index", ""),
        "code": row.get("code", ""),
        "side": row.get("side", ""),
        "qty": row.get("qty", ""),
        "price": row.get("price", ""),
    }


def snapshot_current_price(row: dict[str, Any]) -> float:
    return numeric_first(
        row,
        ["last_price", "cur_price", "price", "close_price", "prev_close_price"],
        default=math.nan,
    )


def numeric_first(row: dict[str, Any] | pd.Series, columns: list[str], *, default: float) -> float:
    for column in columns:
        if column not in row:
            continue
        value = finite_float(row.get(column), default=math.nan)
        if math.isfinite(value):
            return value
    return default


def round_float(value: Any, digits: int = 6) -> float | str:
    value = finite_float(value, default=math.nan)
    if not math.isfinite(value):
        return ""
    return round(value, digits)


def round_price(value: Any) -> float | str:
    value = finite_float(value, default=math.nan)
    if not math.isfinite(value):
        return ""
    return round(value, 2)


def normalized_text(value: Any) -> str:
    return str(value or "").split(".")[-1].upper()


def order_status(row: dict[str, Any]) -> str:
    return normalized_text(row.get("order_status", row.get("status", "")))


def order_side(row: dict[str, Any]) -> str:
    return normalized_text(row.get("trd_side", row.get("side", row.get("order_side", ""))))


def is_entry_order(row: dict[str, Any]) -> bool:
    remark = str(row.get("remark", ""))
    return (
        remark.startswith(f"{ORDER_REMARK_PREFIX}:")
        and not remark.startswith(f"{ORDER_REMARK_PREFIX}:{EXIT_REMARK_TOKEN}:")
        and order_side(row) == "BUY"
    )


def is_exit_order(row: dict[str, Any]) -> bool:
    remark = str(row.get("remark", ""))
    return remark.startswith(f"{ORDER_REMARK_PREFIX}:{EXIT_REMARK_TOKEN}:") and order_side(row) == "SELL"


def remark_exec_key(value: Any) -> str:
    remark = str(value or "")
    prefix = f"{ORDER_REMARK_PREFIX}:"
    if not remark.startswith(prefix):
        return ""
    rest = remark[len(prefix) :]
    parts = rest.split(":")
    if not parts:
        return ""
    if parts[0] == EXIT_REMARK_TOKEN and len(parts) >= 2:
        return parts[1]
    return parts[0]


def has_existing_exit_order(strategy_orders: pd.DataFrame, exec_key: str) -> bool:
    if strategy_orders.empty:
        return False
    for row in strategy_orders.to_dict("records"):
        if is_exit_order(row) and remark_exec_key(row.get("remark")) == exec_key:
            status = order_status(row)
            if status not in {"CANCELLED_ALL", "CANCELLED_PART", "FAILED", "SUBMIT_FAILED", "DISABLED"}:
                return True
    return False


def exit_remark_for(exec_key: str, reason: str) -> str:
    return f"{ORDER_REMARK_PREFIX}:{EXIT_REMARK_TOKEN}:{exec_key}:{reason}"


def position_sellable_qty(positions: pd.DataFrame, code: str) -> float:
    if positions.empty or "query_error" in positions.columns:
        return 0.0
    frame = positions.copy()
    if "code" in frame.columns:
        frame = frame[frame["code"].astype(str) == str(code)].copy()
    if frame.empty:
        return 0.0
    total = 0.0
    for row in frame.to_dict("records"):
        qty = numeric_first(row, ["can_sell_qty", "sellable_qty", "qty", "quantity"], default=0.0)
        if math.isfinite(qty):
            total += max(0.0, qty)
    return total


def open_sell_order_qty(broker_orders: pd.DataFrame, code: str) -> float:
    if broker_orders.empty:
        return 0.0
    total = 0.0
    for row in broker_orders.to_dict("records"):
        if str(row.get("code", code)) != str(code):
            continue
        if order_side(row) != "SELL":
            continue
        if order_status(row) not in OPEN_ORDER_STATUSES:
            continue
        qty = numeric_first(row, ["qty", "quantity"], default=0.0)
        dealt_qty = numeric_first(row, ["dealt_qty", "dealt_quantity"], default=0.0)
        if math.isfinite(qty):
            total += max(0.0, qty - max(0.0, dealt_qty if math.isfinite(dealt_qty) else 0.0))
    return total


def has_active_strategy_exposure(broker_orders: pd.DataFrame, positions: pd.DataFrame, code: str) -> bool:
    if position_sellable_qty(positions, code) > 0:
        return True
    if broker_orders.empty:
        return False
    strategy_orders = filter_strategy_orders(broker_orders)
    if strategy_orders.empty:
        return False
    for row in strategy_orders.to_dict("records"):
        if order_status(row) in OPEN_ORDER_STATUSES and order_side(row) in {"BUY", "SELL"}:
            return True
    return False


def entry_fill_time_et(order: dict[str, Any], plan_row: dict[str, Any]) -> datetime:
    for column in ("dealt_time", "fill_time", "updated_time", "create_time", "submitted_time"):
        parsed = parse_time_et(order.get(column))
        if parsed is not None:
            return parsed
    parsed = parse_time_et(plan_row.get("signal_time_et")) or parse_time_et(plan_row.get("signal_time"))
    if parsed is not None:
        return parsed
    return datetime.now(NY_TZ)


def parse_time_et(value: Any) -> datetime | None:
    if value is None or str(value) in {"", "N/A", "nan", "NaT"}:
        return None
    try:
        timestamp = pd.to_datetime(value, errors="coerce")
    except (TypeError, ValueError):
        return None
    if pd.isna(timestamp):
        return None
    if isinstance(timestamp, pd.Timestamp):
        if timestamp.tzinfo is None:
            return timestamp.to_pydatetime().replace(tzinfo=NY_TZ)
        return timestamp.tz_convert(NY_TZ).to_pydatetime()
    return None


def exit_order_price(
    args: argparse.Namespace,
    reason: str,
    current_price: float,
    bid_price: float,
    target_price: float,
    stop_price: float,
) -> float:
    offset = max(0.0, float(args.exit_price_offset_cents)) / 100.0
    if args.exit_price_mode == "marketable":
        reference = bid_price if math.isfinite(bid_price) and bid_price > 0 else current_price
        return round(max(0.01, reference - offset), 2)
    if reason == "target":
        return round(max(0.01, target_price), 2)
    if reason == "stop":
        return round(max(0.01, stop_price), 2)
    return round(max(0.01, current_price), 2)


def write_outputs(
    *,
    args: argparse.Namespace,
    env: FutuEnv,
    accounts: pd.DataFrame,
    plan: pd.DataFrame,
    broker_orders: pd.DataFrame,
    positions: pd.DataFrame,
    accinfo: pd.DataFrame,
    submit_results: list[dict[str, Any]],
    cancel_results: list[dict[str, Any]],
    exit_decisions: list[dict[str, Any]],
    exit_submit_results: list[dict[str, Any]],
) -> dict[str, Any]:
    date_key = str(args.session_date)
    prefix = output_prefix(args)
    plan_path = args.out_dir / f"{prefix}_plan_{date_key}.csv"
    orders_path = args.out_dir / f"{prefix}_broker_orders_{date_key}.csv"
    positions_path = args.out_dir / f"{prefix}_positions_{date_key}.csv"
    accinfo_path = args.out_dir / f"{prefix}_accinfo_{date_key}.csv"
    submit_path = args.out_dir / f"{prefix}_submit_results_{date_key}.csv"
    cancel_path = args.out_dir / f"{prefix}_cancel_results_{date_key}.csv"
    exit_decisions_path = args.out_dir / f"{prefix}_exit_decisions_{date_key}.csv"
    exit_submit_path = args.out_dir / f"{prefix}_exit_submit_results_{date_key}.csv"
    summary_path = args.out_dir / f"{prefix}_summary_{date_key}.json"
    report_path = args.out_dir / f"{prefix}_report_{date_key}.md"
    ledger_path = args.out_dir / f"{prefix}_local_ledger.csv"

    plan.to_csv(plan_path, index=False)
    broker_orders.to_csv(orders_path, index=False)
    positions.to_csv(positions_path, index=False)
    accinfo.to_csv(accinfo_path, index=False)
    frame_with_columns(submit_results, BROKER_MUTATION_CSV_COLUMNS).to_csv(submit_path, index=False)
    frame_with_columns(cancel_results, BROKER_MUTATION_CSV_COLUMNS).to_csv(cancel_path, index=False)
    frame_with_columns(exit_decisions, BROKER_EXIT_DECISION_CSV_COLUMNS).to_csv(exit_decisions_path, index=False)
    frame_with_columns(exit_submit_results, BROKER_MUTATION_CSV_COLUMNS).to_csv(exit_submit_path, index=False)
    append_ledger(ledger_path, submit_results, cancel_results, exit_submit_results)

    strategy_orders = filter_strategy_orders(broker_orders)
    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "mode": run_mode(args),
        "probe": str(args.probe),
        "out_dir": str(args.out_dir),
        "session_date": date_key,
        "strategy_label": args.strategy_label,
        "paper_policy": args.paper_policy,
        "execution_policy": args.execution_policy,
        "code": args.code,
        "order_session": args.order_session,
        "trd_env": args.trd_env,
        "real_preflight": bool(args.real_preflight),
        "monitor_exits": bool(args.monitor_exits),
        "place_exit_orders": bool(args.place_exit_orders),
        "cancel_stale_entries": bool(args.cancel_stale_entries),
        "single_active_guard": not bool(args.allow_multiple_active_orders),
        "monitor_seconds": int(args.monitor_seconds),
        "poll_seconds": float(args.poll_seconds),
        "exit_price_mode": args.exit_price_mode,
        "exit_price_offset_cents": float(args.exit_price_offset_cents),
        "uses_futu_simulate_only": args.trd_env == "SIMULATE",
        "real_mutation_enabled": bool(args.trd_env == "REAL" and has_mutating_action(args)),
        "max_submit_orders": int(args.max_submit_orders),
        "account": {
            "acc_id": env.acc_id,
            "security_firm": env.security_firm,
            "host": env.host,
            "port": env.port,
        },
        "accounts_seen": int(len(accounts)),
        "plan_rows": int(len(plan)),
        "plan_eligible_rows": int(plan["submit_eligible"].sum()) if "submit_eligible" in plan else 0,
        "plan_blocked_by_max_submit_orders": plan_submit_block_count(plan, "blocked_by_max_submit_orders"),
        "plan_submit_block_reasons": plan_submit_block_reasons(plan),
        "broker_orders_total": int(len(broker_orders)),
        "broker_strategy_orders": int(len(strategy_orders)),
        "broker_strategy_filled_all": int((strategy_orders.get("order_status", pd.Series(dtype=str)).astype(str) == "FILLED_ALL").sum())
        if not strategy_orders.empty
        else 0,
        "broker_strategy_dealt_qty": float(pd.to_numeric(strategy_orders.get("dealt_qty", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
        if not strategy_orders.empty
        else 0.0,
        "submit_results": summarize_results(submit_results),
        "cancel_results": summarize_results(cancel_results),
        "exit_decisions": summarize_decisions(exit_decisions),
        "exit_submit_results": summarize_results(exit_submit_results),
        "known_limitations": known_limitations(args),
        "outputs": {
            "plan_csv": str(plan_path),
            "broker_orders_csv": str(orders_path),
            "positions_csv": str(positions_path),
            "accinfo_csv": str(accinfo_path),
            "submit_results_csv": str(submit_path),
            "cancel_results_csv": str(cancel_path),
            "exit_decisions_csv": str(exit_decisions_path),
            "exit_submit_results_csv": str(exit_submit_path),
            "ledger_csv": str(ledger_path),
            "summary_json": str(summary_path),
            "report_md": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(to_jsonable(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary)
    return {"summary": summary, "report": report_path}


def filter_strategy_orders(orders: pd.DataFrame) -> pd.DataFrame:
    if orders.empty or "remark" not in orders.columns:
        return orders.head(0).copy()
    return orders[orders["remark"].astype(str).str.startswith(f"{ORDER_REMARK_PREFIX}:")].copy()


def plan_submit_block_count(plan: pd.DataFrame, reason: str) -> int:
    if plan.empty or "submit_block_reason" not in plan.columns:
        return 0
    return int((plan["submit_block_reason"].fillna("").astype(str) == str(reason)).sum())


def plan_submit_block_reasons(plan: pd.DataFrame) -> dict[str, int]:
    if plan.empty or "submit_block_reason" not in plan.columns:
        return {}
    reasons = plan["submit_block_reason"].fillna("").astype(str)
    counts = reasons[reasons != ""].value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0, "ret_ok": 0, "ret_error": 0}
    frame = pd.DataFrame(rows)
    ret = pd.to_numeric(frame.get("ret"), errors="coerce")
    return {
        "rows": int(len(frame)),
        "ret_ok": int((ret == 0).sum()),
        "ret_error": int((ret.notna() & (ret != 0)).sum()),
        "actions": frame.get("action", pd.Series(dtype=str)).value_counts(dropna=False).to_dict(),
    }


def summarize_decisions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0}
    frame = pd.DataFrame(rows)
    return {
        "rows": int(len(frame)),
        "actions": frame.get("action", pd.Series(dtype=str)).value_counts(dropna=False).to_dict(),
        "exit_reasons": frame.get("exit_reason", pd.Series(dtype=str)).value_counts(dropna=False).to_dict(),
    }


def run_mode(args: argparse.Namespace) -> str:
    parts: list[str] = []
    if args.trd_env == "REAL":
        parts.append("real_preflight" if args.real_preflight or not has_mutating_action(args) else "real_mutation")
    if args.cancel_open:
        parts.append("cancel_open")
    elif args.place_orders:
        parts.append("place_entries")
    else:
        parts.append("dry_run_sync")
    if args.monitor_exits:
        parts.append("monitor_exits_place" if args.place_exit_orders else "monitor_exits_dry_run")
    if args.cancel_stale_entries:
        parts.append("cancel_stale_entries")
    return "+".join(parts)


def output_prefix(args: argparse.Namespace) -> str:
    return "futu_sim" if args.trd_env == "SIMULATE" else "futu_real"


def known_limitations(args: argparse.Namespace) -> list[str]:
    env_name = str(args.trd_env).lower()
    return [
        f"Futu {env_name} deal_list_query may be unsupported; this runner uses order_list dealt_qty/dealt_avg_price.",
        "Exit monitoring uses polling snapshots, so trigger timing is bounded by --poll-seconds.",
        "SELL exits are limit orders; --exit-price-mode marketable uses bid/last minus an offset to improve close probability.",
        "Historical probe rows can contain same-signal variants; this runner collapses them before live submission.",
    ]


def trd_env_value(futu: Any, env: FutuEnv) -> Any:
    return getattr(futu.TrdEnv, env.trd_env)


def append_ledger(
    ledger_path: Path,
    submit_results: list[dict[str, Any]],
    cancel_results: list[dict[str, Any]],
    exit_submit_results: list[dict[str, Any]],
) -> None:
    rows = submit_results + cancel_results + exit_submit_results
    if not rows:
        if not ledger_path.exists():
            pd.DataFrame(columns=BROKER_MUTATION_CSV_COLUMNS).to_csv(ledger_path, index=False)
        return
    frame = frame_with_columns(rows, BROKER_MUTATION_CSV_COLUMNS)
    if ledger_path.exists() and ledger_path.stat().st_size > 0:
        old = pd.read_csv(ledger_path)
        frame = pd.concat([old, frame], ignore_index=True, sort=False)
    frame.to_csv(ledger_path, index=False)


def frame_with_columns(rows: list[dict[str, Any]], required_columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for column in required_columns:
        if column not in frame.columns:
            frame[column] = pd.Series(dtype="object")
    extras = [column for column in frame.columns if column not in required_columns]
    return frame[[*required_columns, *extras]]


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# TQQQ Futu {summary['trd_env'].title()} Executor",
        "",
        f"- generated_at_utc: `{summary['generated_at_utc']}`",
        f"- mode: `{summary['mode']}`",
        f"- session_date: `{summary['session_date']}`",
        f"- strategy: `{summary['strategy_label']}`",
        f"- execution_policy: `{summary['execution_policy']}`",
        f"- code: `{summary['code']}`",
        f"- trd_env: `{summary['trd_env']}`",
        f"- real_preflight: `{summary['real_preflight']}`",
        f"- order_session: `{summary['order_session']}`",
        f"- monitor_exits: `{summary['monitor_exits']}`",
        f"- place_exit_orders: `{summary['place_exit_orders']}`",
        f"- cancel_stale_entries: `{summary['cancel_stale_entries']}`",
        f"- single_active_guard: `{summary['single_active_guard']}`",
        f"- exit_price_mode: `{summary['exit_price_mode']}`",
        f"- account: {summary['trd_env']} `{summary['account']['acc_id']}`",
        "",
        "## Counts",
        "",
        f"- plan rows: `{summary['plan_rows']}`",
        f"- eligible plan rows: `{summary['plan_eligible_rows']}`",
        f"- broker orders total: `{summary['broker_orders_total']}`",
        f"- strategy broker orders: `{summary['broker_strategy_orders']}`",
        f"- strategy filled all: `{summary['broker_strategy_filled_all']}`",
        f"- strategy dealt qty: `{summary['broker_strategy_dealt_qty']}`",
        f"- submit results: `{summary['submit_results']}`",
        f"- cancel results: `{summary['cancel_results']}`",
        f"- exit decisions: `{summary['exit_decisions']}`",
        f"- exit submit results: `{summary['exit_submit_results']}`",
        "",
        "## Limitations",
        "",
    ]
    for item in summary["known_limitations"]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
        ]
    )
    for label, output_path in summary["outputs"].items():
        lines.append(f"- {label}: `{output_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def current_ny_date() -> str:
    return datetime.now(NY_TZ).date().isoformat()


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
