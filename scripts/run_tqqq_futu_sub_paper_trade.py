from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import signal
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mine_tqqq_limit_scalps import add_snapback_orders, round_cent  # noqa: E402
from nugget.strategy_research import RTH_START_MINUTE, load_rth_sessions  # noqa: E402
from scan_tqqq_limit_order_manufacturing_ml import (  # noqa: E402
    add_known_categorical_features,
    add_path_labels,
    exit_distances_for_limit_price,
    feature_matrix,
    model_feature_columns,
    parse_brackets,
)
from scan_tqqq_snapback_multiobjective_selector import (  # noqa: E402
    fit_classifier,
    fit_regressor,
    normal_profile_gate_mask,
    predict_components,
    profile_thresholds,
)

DEFAULT_STRATEGY_DIR = (
    ROOT_DIR
    / "data/research/tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1"
)
DEFAULT_ORDER_SHEET = DEFAULT_STRATEGY_DIR / "multiobjective_top_orders.csv"
DEFAULT_LIVE_ORDER_UNIVERSE = (
    DEFAULT_STRATEGY_DIR / "multiobjective_order_universe.csv"
)
DEFAULT_LIVE_HISTORY_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_futu.csv"
DEFAULT_LIVE_DEPLOYMENT_ARTIFACT = (
    DEFAULT_STRATEGY_DIR / "futu_live_deployment_artifact.json"
)
DEFAULT_LIVE_MODEL_BUNDLE = (
    DEFAULT_STRATEGY_DIR / "futu_live_model_bundle.joblib"
)
DEFAULT_LIVE_FEATURE_PARITY_REPORT = (
    DEFAULT_STRATEGY_DIR
    / "live_feature_builder_parity_audit"
    / "live_feature_builder_parity_2026-06-05.json"
)
DEFAULT_OUT_DIR = (
    DEFAULT_STRATEGY_DIR / "futu_sub_paper_trade"
)
DEFAULT_STRATEGY_LABEL = "tqqq_smc_pctclip0088_baseline"
DEFAULT_PAPER_POLICY = "original_limit"
DEFAULT_CODES = "US.TQQQ,US.QQQ,US.UVXY,US.SPY"
DEFAULT_LIVE_PROFILE = {
    "score_q": 0.882,
    "win_q": 0.300,
    "ev_q": 0.300,
    "mfe_q": 0.400,
    "mae_q": 0.520,
}
DEFAULT_LIVE_BRACKET = "pctclip:0.0088:0.0060:8:0.40:0.85:0.25:0.55"
DEFAULT_LIVE_LABEL_ADVERSE_PER_SHARE = 0.08
NY_TZ = ZoneInfo("America/New_York")
ORDER_REMARK_PREFIX = "nugget_tqqq_subpaper"


@dataclass(frozen=True)
class RuntimePaths:
    bars_csv: Path
    events_jsonl: Path
    calc_jsonl: Path
    order_csv: Path
    trade_csv: Path
    signal_csv: Path
    state_json: Path
    report_md: Path
    summary_json: Path


LOCAL_ORDER_CSV_COLUMNS = [
    "event_time_utc",
    "exec_order_key",
    "remark",
    "strategy_label",
    "paper_policy",
    "session_date",
    "signal_time_utc",
    "signal_index",
    "side",
    "code",
    "qty",
    "price",
    "status",
    "filled_qty",
    "fill_price",
    "target_per_share",
    "stop_per_share",
    "max_hold_minutes",
    "note",
]
LOCAL_TRADE_CSV_COLUMNS = [
    "exec_order_key",
    "remark",
    "strategy_label",
    "paper_policy",
    "session_date",
    "signal_time_utc",
    "signal_index",
    "side",
    "code",
    "qty",
    "entry_time_utc",
    "entry_price",
    "exit_time_utc",
    "exit_price",
    "exit_reason",
    "gross_pnl",
    "commission",
    "net_pnl",
    "equity_after",
    "daily_net_after",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a Futu OpenD subscription-backed local paper-trading loop for the current TQQQ candidate. "
            "The runner subscribes to K_1M bars, consumes a same-day candidate order sheet, and manages "
            "local paper entry/target/stop/timeout lifecycle."
        )
    )
    parser.add_argument("--candidate-orders", type=Path, default=DEFAULT_ORDER_SHEET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--session-date", default=current_ny_date())
    parser.add_argument("--strategy-label", default=DEFAULT_STRATEGY_LABEL)
    parser.add_argument("--paper-policy", default=DEFAULT_PAPER_POLICY)
    parser.add_argument("--codes", default=DEFAULT_CODES)
    parser.add_argument("--trade-code", default="US.TQQQ")
    parser.add_argument("--host", default=os.environ.get("FUTU_OPEND_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FUTU_OPEND_PORT", "11111")))
    parser.add_argument("--duration-seconds", type=int, default=300)
    parser.add_argument("--quote-session", choices=("RTH", "ALL", "ETH"), default="ALL")
    parser.add_argument("--bootstrap-bars", type=int, default=120)
    parser.add_argument("--replay-bars-csv", type=Path, help="Replay a saved Futu-sub bars CSV for deterministic paper lifecycle tests.")
    parser.add_argument(
        "--enable-live-signals",
        action="store_true",
        help="Generate same-day candidates from Futu sub bars for the current TQQQ snapback strategy.",
    )
    parser.add_argument("--live-order-universe", type=Path, default=DEFAULT_LIVE_ORDER_UNIVERSE)
    parser.add_argument("--live-history-data", type=Path, default=DEFAULT_LIVE_HISTORY_DATA)
    parser.add_argument("--live-deployment-artifact", type=Path, default=DEFAULT_LIVE_DEPLOYMENT_ARTIFACT)
    parser.add_argument("--live-model-bundle", type=Path, default=DEFAULT_LIVE_MODEL_BUNDLE)
    parser.add_argument("--live-feature-parity-report", type=Path, default=DEFAULT_LIVE_FEATURE_PARITY_REPORT)
    parser.add_argument(
        "--require-live-feature-parity-pass",
        action="store_true",
        help="When no same-day reference rows exist, require a passed no-reference live feature-builder parity report.",
    )
    parser.add_argument(
        "--allow-unvalidated-live-feature-builder",
        action="store_true",
        help="Explicitly allow no-reference live feature generation even when the parity audit has not passed.",
    )
    parser.add_argument(
        "--require-live-model-bundle",
        action="store_true",
        help="Require a compatible persisted live model bundle; refuse startup instead of fitting models.",
    )
    parser.add_argument(
        "--rebuild-live-model-bundle",
        action="store_true",
        help="Fit models and write --live-model-bundle, replacing any existing bundle.",
    )
    parser.add_argument("--live-bracket", default=DEFAULT_LIVE_BRACKET)
    parser.add_argument("--live-fill-through-cents", type=float, default=1.0)
    parser.add_argument("--live-label-adverse-per-share", type=float, default=DEFAULT_LIVE_LABEL_ADVERSE_PER_SHARE)
    parser.add_argument("--live-min-rth-bars", type=int, default=35)
    parser.add_argument(
        "--live-generate-on-bootstrap",
        action="store_true",
        help="Also generate live candidates while replaying/bootstraping existing bars. Default only generates on push/replay bars.",
    )
    parser.add_argument("--execution-policy", choices=("best-score-per-signal", "most-patient-per-signal", "least-patient-per-signal", "none"), default="best-score-per-signal")
    parser.add_argument("--entry-fill-through-cents", type=float, default=1.0)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--daily-loss-limit", type=float, default=500.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--include-future-signals", action="store_true")
    parser.add_argument("--allow-short", action="store_true")
    parser.add_argument("--max-orders", type=int, default=0, help="0 means no cap.")
    args = parser.parse_args(argv)

    codes = [code.strip() for code in str(args.codes).split(",") if code.strip()]
    if args.trade_code not in codes:
        codes.insert(0, args.trade_code)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = runtime_paths(args.out_dir, str(args.session_date))
    ensure_order_record_csv_headers(paths)

    candidates = build_candidate_plan(args)
    store = BarStore(paths)
    engine = LocalPaperEngine(args, paths, candidates)
    live_signal_engine = LiveSignalEngine(args, paths) if bool(args.enable_live_signals) else None

    if args.replay_bars_csv:
        replay_saved_bars(args, paths, store, engine, live_signal_engine)
        summary = write_summary(args, paths, store, engine, candidates)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    futu = import_futu()
    event_queue: queue.Queue[dict[str, Any]] = queue.Queue()
    quote_ctx = futu.OpenQuoteContext(host=args.host, port=int(args.port))
    stop = StopFlag()
    signal.signal(signal.SIGINT, stop.request_stop)
    signal.signal(signal.SIGTERM, stop.request_stop)

    try:
        bootstrap_current_klines(futu, quote_ctx, codes, args, store, engine, live_signal_engine)
        quote_ctx.set_handler(make_kline_handler(futu, event_queue))
        subscribe_klines(futu, quote_ctx, codes, args)
        run_loop(args, paths, store, engine, live_signal_engine, event_queue, stop)
    finally:
        try:
            quote_ctx.close()
        except Exception:
            pass

    summary = write_summary(args, paths, store, engine, candidates)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def import_futu() -> Any:
    try:
        import futu
    except ImportError as exc:
        raise SystemExit(f"futu-api is unavailable: {exc}") from exc
    return futu


class StopFlag:
    def __init__(self) -> None:
        self.stop = False

    def request_stop(self, *_args: Any) -> None:
        self.stop = True


def make_kline_handler(futu: Any, event_queue: queue.Queue[dict[str, Any]]) -> Any:
    class KlineHandler(futu.CurKlineHandlerBase):
        def on_recv_rsp(self, rsp_pb: Any) -> tuple[int, Any]:
            ret_code, data = super(KlineHandler, self).on_recv_rsp(rsp_pb)
            if ret_code != futu.RET_OK:
                event_queue.put({"type": "kline_error", "message": str(data), "received_at": now_utc()})
                return ret_code, data
            if isinstance(data, pd.DataFrame):
                for row in data.to_dict("records"):
                    event_queue.put({"type": "kline", "row": row, "received_at": now_utc()})
            return futu.RET_OK, data

    return KlineHandler()


class BarStore:
    def __init__(self, paths: RuntimePaths) -> None:
        self.paths = paths
        self.seen: set[tuple[str, str]] = set()
        self.last_bar_by_code: dict[str, dict[str, Any]] = {}
        if paths.bars_csv.exists() and paths.bars_csv.stat().st_size > 0:
            try:
                old = pd.read_csv(paths.bars_csv, usecols=["code", "time_key"])
                self.seen = {(str(row["code"]), str(row["time_key"])) for row in old.to_dict("records")}
            except Exception:
                self.seen = set()

    def add_bar(self, row: dict[str, Any], *, source: str) -> dict[str, Any] | None:
        bar = normalize_kline_row(row, source=source)
        key = (bar["code"], bar["time_key"])
        if key in self.seen:
            self.last_bar_by_code[bar["code"]] = bar
            return None
        self.seen.add(key)
        self.last_bar_by_code[bar["code"]] = bar
        append_csv_row(self.paths.bars_csv, bar)
        return bar

    @property
    def bar_count(self) -> int:
        return len(self.seen)


@dataclass(frozen=True)
class RthSessionView:
    session_date: str
    timestamp: list[str]
    minute: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    vwap: np.ndarray
    ema: dict[int, np.ndarray]
    volume: np.ndarray
    volume_ratio_20: np.ndarray

    def __len__(self) -> int:
        return len(self.close)


class LiveSignalEngine:
    def __init__(self, args: argparse.Namespace, paths: RuntimePaths, *, load_models: bool = True) -> None:
        self.args = args
        self.paths = paths
        self.bars_by_code: dict[str, list[dict[str, Any]]] = {}
        self.generated_keys = load_existing_keys(paths.signal_csv, "exec_order_key")
        self.last_generated_signal: set[tuple[str, int]] = set()
        self.profile = dict(DEFAULT_LIVE_PROFILE)
        self.exit_spec = parse_brackets(str(args.live_bracket))[0]
        self.model_args = live_model_args(args)
        self.artifact = self.load_deployment_artifact()
        self.artifact_fold = self.match_artifact_fold(str(args.session_date))
        self.allowed_base_keys = set(
            str(value) for value in self.artifact.get("allowed_universe", {}).get("base_keys", [])
        )
        self.allowed_variants = set(
            str(value) for value in self.artifact.get("allowed_universe", {}).get("variants", [])
        )
        raw_minutes = self.artifact.get("allowed_universe", {}).get("allowed_minutes_by_base", {})
        self.allowed_minutes_by_base = {
            str(base_key): {int(value) for value in values}
            for base_key, values in raw_minutes.items()
            if isinstance(values, list)
        } if isinstance(raw_minutes, dict) else {}
        self.reference_session_rows = self.load_reference_session_rows()
        self.live_feature_parity_gate = self.enforce_live_feature_parity_gate()
        self.training = self.load_or_train_models() if load_models else self.feature_only_training_payload()
        if not load_models:
            return
        self.emit_ready_events()

    def emit_ready_events(self) -> None:
        append_jsonl(
            self.paths.events_jsonl,
            {
                "type": "live_signal_engine_ready",
                "time": now_utc(),
                "session_date": str(self.args.session_date),
                "training_rows": self.training["training_rows"],
                "filled_training_rows": self.training["filled_training_rows"],
                "feature_columns": len(self.training["feature_columns"]),
                "thresholds": self.training["thresholds"],
                "soft_fill_threshold": self.training["soft_fill_threshold"],
                "deployment_artifact": str(self.args.live_deployment_artifact),
                "model_bundle": str(self.args.live_model_bundle),
                "model_bundle_loaded": bool(self.training.get("model_bundle_loaded", False)),
                "artifact_fold": self.artifact_fold.get("fold", "") if self.artifact_fold else "",
                "threshold_source": self.training["threshold_source"],
                "reference_session_rows": int(len(self.reference_session_rows)),
                "live_feature_parity_gate": self.live_feature_parity_gate,
            },
        )
        self.log_calc(
            "live_signal_engine_ready",
            {
                "training_rows": self.training["training_rows"],
                "filled_training_rows": self.training["filled_training_rows"],
                "feature_columns": len(self.training["feature_columns"]),
                "thresholds": self.training["thresholds"],
                "soft_fill_threshold": self.training["soft_fill_threshold"],
                "deployment_artifact": str(self.args.live_deployment_artifact),
                "model_bundle": str(self.args.live_model_bundle),
                "model_bundle_loaded": bool(self.training.get("model_bundle_loaded", False)),
                "artifact_fold": self.artifact_fold.get("fold", "") if self.artifact_fold else "",
                "threshold_source": self.training["threshold_source"],
                "reference_session_rows": int(len(self.reference_session_rows)),
                "live_feature_parity_gate": self.live_feature_parity_gate,
            },
        )

    def feature_only_training_payload(self) -> dict[str, Any]:
        return {
            "feature_columns": list(self.artifact.get("feature_columns", [])),
            "date_ord_by_session": self.load_date_ord_by_session(),
            "training_rows": 0,
            "filled_training_rows": 0,
            "thresholds": {},
            "soft_fill_threshold": math.nan,
            "threshold_source": "feature_only_audit",
            "model_bundle_loaded": False,
        }

    def enforce_live_feature_parity_gate(self) -> dict[str, Any]:
        required = bool(getattr(self.args, "require_live_feature_parity_pass", False))
        allow_override = bool(getattr(self.args, "allow_unvalidated_live_feature_builder", False))
        report_path = Path(getattr(self.args, "live_feature_parity_report", DEFAULT_LIVE_FEATURE_PARITY_REPORT))
        reference_rows = int(len(self.reference_session_rows))
        if reference_rows > 0:
            return {
                "required": required,
                "passed": True,
                "reason": "same_day_reference_rows_available",
                "reference_session_rows": reference_rows,
                "report": str(report_path),
            }
        if allow_override:
            return {
                "required": required,
                "passed": True,
                "reason": "explicit_unvalidated_live_feature_builder_override",
                "reference_session_rows": reference_rows,
                "report": str(report_path),
            }
        if not required:
            return {
                "required": required,
                "passed": True,
                "reason": "not_required",
                "reference_session_rows": reference_rows,
                "report": str(report_path),
            }
        report = read_json_dict(report_path)
        passed = bool(report.get("passed") is True or report.get("decision") == "PASS")
        result = {
            "required": required,
            "passed": passed,
            "reason": "parity_report_passed" if passed else "parity_report_not_passed",
            "reference_session_rows": reference_rows,
            "report": str(report_path),
            "report_decision": str(report.get("decision", "")),
        }
        if not passed:
            event = {
                "type": "live_feature_parity_gate_failed",
                "time": now_utc(),
                "session_date": str(self.args.session_date),
                **result,
            }
            append_jsonl(self.paths.events_jsonl, event)
            self.log_calc("live_feature_parity_gate_failed", result)
            raise SystemExit(
                "no same-day reference rows are available and live feature parity has not passed: "
                f"{report_path}. Reconcile the live feature builder or set "
                "--allow-unvalidated-live-feature-builder only for supervised diagnostics."
            )
        return result

    def log_calc(self, event_type: str, payload: dict[str, Any]) -> None:
        append_jsonl(
            self.paths.calc_jsonl,
            {
                "type": event_type,
                "time": now_utc(),
                **to_jsonable(payload),
                "session_date": str(self.args.session_date),
            },
        )

    def load_deployment_artifact(self) -> dict[str, Any]:
        path = Path(self.args.live_deployment_artifact)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid live deployment artifact: {path}: {exc}") from exc

    def load_or_train_models(self) -> dict[str, Any]:
        bundle_path = Path(self.args.live_model_bundle)
        if bundle_path.exists() and not bool(self.args.rebuild_live_model_bundle):
            training = self.load_model_bundle(bundle_path)
            compatible, reason = self.model_bundle_compatibility(training)
            if compatible:
                training = dict(training)
                training["model_bundle_loaded"] = True
                training["model_bundle_path"] = str(bundle_path)
                training["threshold_source"] = f"{training.get('threshold_source', '')}:persisted_model_bundle"
                return training
            if bool(self.args.require_live_model_bundle):
                raise SystemExit(f"live model bundle is incompatible: {bundle_path}: {reason}")
        elif bool(self.args.require_live_model_bundle):
            raise SystemExit(f"required live model bundle not found: {bundle_path}")

        training = self.train_models()
        training["model_bundle_loaded"] = False
        if bool(self.args.require_live_model_bundle):
            raise SystemExit(f"required compatible live model bundle not loaded: {bundle_path}")
        if bool(self.args.rebuild_live_model_bundle):
            save_live_model_bundle(
                bundle_path,
                args=self.args,
                artifact=self.artifact,
                artifact_fold=self.artifact_fold,
                training=training,
                model_args=self.model_args,
            )
            training["model_bundle_path"] = str(bundle_path)
        return training

    def load_model_bundle(self, path: Path) -> dict[str, Any]:
        try:
            import joblib
        except ImportError as exc:
            raise SystemExit(f"joblib is required to load live model bundle: {exc}") from exc
        try:
            bundle = joblib.load(path)
        except Exception as exc:
            raise SystemExit(f"unable to load live model bundle: {path}: {exc}") from exc
        if not isinstance(bundle, dict) or bundle.get("artifact_type") != "tqqq_futu_live_model_bundle":
            raise SystemExit(f"invalid live model bundle artifact: {path}")
        training = bundle.get("training")
        if not isinstance(training, dict):
            raise SystemExit(f"live model bundle has no training payload: {path}")
        training = dict(training)
        training["_bundle_metadata"] = {key: value for key, value in bundle.items() if key != "training"}
        return training

    def model_bundle_compatibility(self, training: dict[str, Any]) -> tuple[bool, str]:
        metadata = training.get("_bundle_metadata", {})
        current_artifact_hash = sha256_file(Path(self.args.live_deployment_artifact))
        if metadata.get("deployment_artifact_sha256") != current_artifact_hash:
            return False, "deployment_artifact_sha256_mismatch"
        if metadata.get("live_bracket") != str(self.args.live_bracket):
            return False, "live_bracket_mismatch"
        if metadata.get("model_args") != namespace_to_plain_dict(self.model_args):
            return False, "model_args_mismatch"
        current_fold = self.artifact_fold.get("fold", "") if self.artifact_fold else ""
        if str(metadata.get("artifact_fold", "")) != str(current_fold):
            return False, "artifact_fold_mismatch"
        if current_fold:
            return True, "matching_artifact_fold"
        last_training_session = str(training.get("last_session", ""))
        if last_training_session and str(self.args.session_date) <= last_training_session:
            bundle_session_date = str(metadata.get("session_date", ""))
            if bundle_session_date != str(self.args.session_date):
                return False, "nonfold_historical_session_requires_exact_session_date"
        return True, "compatible"

    def match_artifact_fold(self, session_date: str) -> dict[str, Any] | None:
        for fold in self.artifact.get("folds", []):
            if str(fold.get("test_start", "")) <= str(session_date) <= str(fold.get("test_end", "")):
                return dict(fold)
        return None

    def load_reference_session_rows(self) -> pd.DataFrame:
        path = Path(self.args.live_order_universe)
        if not path.exists():
            return pd.DataFrame()
        frames: list[pd.DataFrame] = []
        try:
            iterator = pd.read_csv(path, chunksize=200_000)
            for chunk in iterator:
                if "session_date" not in chunk.columns:
                    return pd.DataFrame()
                chunk["session_date"] = chunk["session_date"].astype(str)
                scoped = chunk[
                    (chunk["session_date"] == str(self.args.session_date))
                    & (chunk.get("motif", "").astype(str) == "snapback_limit")
                    & (chunk.get("side", "").astype(str) == "long")
                ].copy()
                if scoped.empty:
                    continue
                if self.allowed_base_keys and "base_key" in scoped.columns:
                    scoped = scoped[scoped["base_key"].astype(str).isin(self.allowed_base_keys)].copy()
                if self.allowed_variants and "variant" in scoped.columns:
                    scoped = scoped[scoped["variant"].astype(str).isin(self.allowed_variants)].copy()
                if not scoped.empty:
                    frames.append(scoped)
        except ValueError:
            return pd.DataFrame()
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True, sort=False)
        out["signal_index"] = pd.to_numeric(out["signal_index"], errors="coerce").astype("Int64")
        return out.sort_values(["session_date", "signal_index", "limit_price", "entry_timeout_bars"]).reset_index(drop=True)

    def load_date_ord_by_session(self) -> dict[str, int]:
        path = Path(self.args.live_order_universe)
        if not path.exists():
            return {}
        sessions: set[str] = set()
        usecols = ["session_date", "motif", "side", "base_key", "variant"]
        try:
            iterator = pd.read_csv(path, usecols=lambda column: column in usecols, chunksize=200_000)
            for chunk in iterator:
                if "session_date" not in chunk.columns:
                    return {}
                scoped = chunk.copy()
                scoped["session_date"] = scoped["session_date"].astype(str)
                if "motif" in scoped.columns:
                    scoped = scoped[scoped["motif"].astype(str) == "snapback_limit"].copy()
                if "side" in scoped.columns:
                    scoped = scoped[scoped["side"].astype(str) == "long"].copy()
                if self.allowed_base_keys and "base_key" in scoped.columns:
                    scoped = scoped[scoped["base_key"].astype(str).isin(self.allowed_base_keys)].copy()
                if self.allowed_variants and "variant" in scoped.columns:
                    scoped = scoped[scoped["variant"].astype(str).isin(self.allowed_variants)].copy()
                sessions.update(scoped["session_date"].dropna().astype(str).tolist())
        except ValueError:
            return {}
        return {session_date: index for index, session_date in enumerate(sorted(sessions))}

    def reference_candidates_for_signal(self, signal_index: int) -> pd.DataFrame:
        if self.reference_session_rows.empty:
            return pd.DataFrame()
        out = self.reference_session_rows[self.reference_session_rows["signal_index"].astype("Int64") == int(signal_index)].copy()
        if out.empty:
            return pd.DataFrame()
        return out.reset_index(drop=True)

    def train_models(self) -> dict[str, Any]:
        if not self.args.live_order_universe.exists():
            raise SystemExit(f"live order universe not found: {self.args.live_order_universe}")
        if not self.args.live_history_data.exists():
            raise SystemExit(f"live history data not found: {self.args.live_history_data}")
        all_orders = pd.read_csv(self.args.live_order_universe)
        all_orders["session_date"] = all_orders["session_date"].astype(str)
        all_orders = all_orders[
            (all_orders["motif"].astype(str) == "snapback_limit")
            & (all_orders["side"].astype(str) == "long")
        ].copy()
        if self.allowed_base_keys and "base_key" in all_orders.columns:
            all_orders = all_orders[all_orders["base_key"].astype(str).isin(self.allowed_base_keys)].copy()
        if self.allowed_variants and "variant" in all_orders.columns:
            all_orders = all_orders[all_orders["variant"].astype(str).isin(self.allowed_variants)].copy()

        threshold_source = "startup_all_prior_history_quantiles"
        if self.artifact_fold:
            train_start = str(self.artifact_fold["train_start"])
            train_end = str(self.artifact_fold["train_end"])
            orders = all_orders[all_orders["session_date"].between(train_start, train_end)].copy()
            threshold_source = "deployment_artifact_matching_historical_fold"
        else:
            orders = all_orders[all_orders["session_date"] < str(self.args.session_date)].copy()
        if orders.empty:
            raise SystemExit("no prior live-training orders available before session date")
        sessions = load_rth_sessions(self.args.live_history_data)
        orders = orders[orders["session_date"].isin(set(sessions))].copy()
        if orders.empty:
            raise SystemExit("live-training orders do not overlap with historical RTH sessions")
        feature_columns = list(self.artifact.get("feature_columns", [])) or model_feature_columns(orders)
        labeled = add_path_labels(orders, sessions, self.exit_spec, self.model_args)
        x_all = feature_matrix(labeled, feature_columns)
        y_fill = labeled["label_filled"].astype(int).to_numpy()
        filled_mask = labeled["label_filled"].astype(bool).to_numpy()
        y_win = labeled["label_win"].astype(int).to_numpy()
        y_ev = labeled["label_stressed_net_per_share"].astype(float).to_numpy()
        y_mfe = labeled["label_mfe_per_share"].astype(float).to_numpy()
        y_mae = labeled["label_mae_per_share"].astype(float).to_numpy()
        if len(set(y_fill)) < 2 or int(filled_mask.sum()) < 300 or len(set(y_win[filled_mask])) < 2:
            raise SystemExit("live-training labels are insufficient to fit deployment models")
        fill_model = fit_classifier(x_all, y_fill, self.model_args, seed=17)
        win_model = fit_classifier(x_all.loc[filled_mask], y_win[filled_mask], self.model_args, seed=23)
        ev_model = fit_regressor(x_all.loc[filled_mask], y_ev[filled_mask], self.model_args, seed=29)
        mfe_model = fit_regressor(x_all.loc[filled_mask], y_mfe[filled_mask], self.model_args, seed=31)
        mae_model = fit_regressor(x_all.loc[filled_mask], y_mae[filled_mask], self.model_args, seed=37)
        train_pred = predict_components(
            fill_model,
            {"single": win_model},
            {"single": ev_model},
            mfe_model,
            mae_model,
            x_all,
            args=self.model_args,
        )
        thresholds = dict(self.artifact_fold.get("thresholds", {})) if self.artifact_fold else {}
        if not thresholds:
            thresholds = profile_thresholds(train_pred, self.profile)
        selected_mask = normal_profile_gate_mask(train_pred, thresholds, self.model_args)
        soft = self.active_soft_throttle()
        soft_enabled = bool(soft.get("enabled", False))
        if soft_enabled and soft.get("threshold") is not None:
            soft_fill_threshold = float(soft["threshold"])
        elif soft_enabled:
            soft_fill_threshold = (
                float(np.quantile(train_pred["fill"][selected_mask], 0.50))
                if selected_mask.any()
                else float(np.quantile(train_pred["fill"], 0.50))
            )
        else:
            soft_fill_threshold = math.nan
        session_dates = sorted(all_orders["session_date"].unique())
        return {
            "fill_model": fill_model,
            "win_model": win_model,
            "ev_model": ev_model,
            "mfe_model": mfe_model,
            "mae_model": mae_model,
            "feature_columns": feature_columns,
            "thresholds": thresholds,
            "soft_fill_threshold": soft_fill_threshold,
            "first_session": session_dates[0],
            "last_session": session_dates[-1],
            "date_ord_by_session": {value: index for index, value in enumerate(session_dates)},
            "training_rows": int(len(labeled)),
            "filled_training_rows": int(filled_mask.sum()),
            "threshold_source": threshold_source,
        }

    def on_bar(self, bar: dict[str, Any], *, generate: bool) -> pd.DataFrame:
        self.observe_bar(bar)
        if not generate or bar["code"] != self.args.trade_code:
            return empty_candidates()
        session = self.current_rth_session()
        if session is None or len(session) < int(self.args.live_min_rth_bars):
            return empty_candidates()
        signal_index = len(session) - 1
        signal_key = (session.session_date, signal_index)
        if signal_key in self.last_generated_signal:
            return empty_candidates()
        self.last_generated_signal.add(signal_key)
        source_signal_time = parse_iso_utc(str(session.timestamp[signal_index]))
        calc_base = {
            "session_date": session.session_date,
            "signal_index": int(signal_index),
            "source_signal_time_utc": source_signal_time.isoformat(),
            "threshold_source": self.training["threshold_source"],
            "artifact_fold": self.artifact_fold.get("fold", "") if self.artifact_fold else "",
        }
        reference_candidates = self.reference_candidates_for_signal(signal_index)
        using_reference = not reference_candidates.empty
        if using_reference:
            candidates = reference_candidates.copy()
            raw_candidate_rows = int(len(candidates))
        else:
            rows: list[dict[str, Any]] = []
            add_snapback_orders(rows, set(), session.session_date, session, signal_index)
            if not rows:
                self.log_calc("signal_scan_no_raw_candidates", {**calc_base, "using_reference_universe": False})
                return empty_candidates()
            candidates = pd.DataFrame(rows)
            candidates = candidates[
                (candidates["motif"].astype(str) == "snapback_limit")
                & (candidates["side"].astype(str) == "long")
            ].copy()
            raw_candidate_rows = int(len(candidates))
            candidates = self.filter_allowed_live_universe(candidates)
        allowed_candidate_rows = int(len(candidates))
        if candidates.empty:
            self.log_calc(
                "signal_scan_no_allowed_candidates",
                {
                    **calc_base,
                    "using_reference_universe": bool(using_reference),
                    "raw_candidate_rows": raw_candidate_rows,
                    "allowed_candidate_rows": allowed_candidate_rows,
                },
            )
            return empty_candidates()
        if not using_reference:
            candidates = self.enrich_live_candidates(candidates, session, signal_index)
        else:
            candidates = add_known_categorical_features(candidates)
            candidates["_live_reference_universe_row"] = 1
        candidates = self.score_and_gate(candidates)
        gated_candidate_rows = int(len(candidates))
        if candidates.empty:
            self.log_calc(
                "signal_scan_no_gated_candidates",
                {
                    **calc_base,
                    "using_reference_universe": bool(using_reference),
                    "raw_candidate_rows": raw_candidate_rows,
                    "allowed_candidate_rows": allowed_candidate_rows,
                    "gated_candidate_rows": gated_candidate_rows,
                    "thresholds": self.training["thresholds"],
                    "soft_fill_threshold": self.training["soft_fill_threshold"],
                },
            )
            return empty_candidates()
        candidates["paper_limit_price"] = pd.to_numeric(candidates["limit_price"], errors="coerce").round(2)
        selected = self.finalize_live_candidates(candidates, session, signal_index)
        if selected.empty:
            self.log_calc(
                "signal_scan_no_sized_candidates",
                {
                    **calc_base,
                    "using_reference_universe": bool(using_reference),
                    "raw_candidate_rows": raw_candidate_rows,
                    "allowed_candidate_rows": allowed_candidate_rows,
                    "gated_candidate_rows": gated_candidate_rows,
                },
            )
            return empty_candidates()
        selected["source_candidate_rows_for_signal"] = selected.groupby(
            ["session_date", "signal_index"]
        )["signal_index"].transform("size")
        for row in selected.to_dict("records"):
            append_csv_row(self.paths.signal_csv, row)
            append_jsonl(self.paths.events_jsonl, {"type": "live_signal_selected_candidate", **to_jsonable(row)})
        execution = collapse_execution_policy(selected, str(self.args.execution_policy))
        execution["source_candidate_rows_for_signal"] = execution.groupby(
            ["session_date", "signal_index"]
        )["source_candidate_rows_for_signal"].transform("max")
        self.log_calc(
            "signal_scan_selected",
            {
                **calc_base,
                "using_reference_universe": bool(using_reference),
                "raw_candidate_rows": raw_candidate_rows,
                "allowed_candidate_rows": allowed_candidate_rows,
                "gated_candidate_rows": gated_candidate_rows,
                "selected_candidate_rows": int(len(selected)),
                "execution_ticket_rows": int(len(execution)),
                "execution_policy": str(self.args.execution_policy),
                "best_exec_order_key": str(execution["exec_order_key"].iloc[0]) if not execution.empty else "",
                "best_variant": str(execution["variant"].iloc[0]) if "variant" in execution.columns and not execution.empty else "",
                "best_limit_price": float(execution["paper_limit_price"].iloc[0]) if not execution.empty else math.nan,
                "best_ml_score": float(execution["ml_score"].iloc[0]) if "ml_score" in execution.columns and not execution.empty else math.nan,
                "best_ml_fill_probability": float(execution["ml_fill_probability"].iloc[0]) if "ml_fill_probability" in execution.columns and not execution.empty else math.nan,
                "best_qty": int(execution["qty"].iloc[0]) if "qty" in execution.columns and not execution.empty else 0,
            },
        )
        return execution.reset_index(drop=True)

    def filter_allowed_live_universe(self, candidates: pd.DataFrame) -> pd.DataFrame:
        out = candidates.copy()
        if self.allowed_base_keys and "base_key" in out.columns:
            out = out[out["base_key"].astype(str).isin(self.allowed_base_keys)].copy()
        if self.allowed_variants and "variant" in out.columns:
            out = out[out["variant"].astype(str).isin(self.allowed_variants)].copy()
        if self.allowed_minutes_by_base and "base_key" in out.columns and "minute" in out.columns:
            minute = pd.to_numeric(out["minute"], errors="coerce").round().astype("Int64")
            keep = []
            for base_key, value in zip(out["base_key"].astype(str), minute, strict=False):
                allowed = self.allowed_minutes_by_base.get(str(base_key), set())
                keep.append(pd.notna(value) and int(value) in allowed)
            out = out.loc[keep].copy()
        return out.reset_index(drop=True)

    def observe_bar(self, bar: dict[str, Any]) -> None:
        self.bars_by_code.setdefault(str(bar["code"]), []).append(bar)
        self.bars_by_code[str(bar["code"])] = dedupe_bar_records(self.bars_by_code[str(bar["code"])])

    def current_rth_session(self) -> RthSessionView | None:
        bars = self.bars_by_code.get(self.args.trade_code, [])
        frame = bars_to_frame(bars)
        if frame.empty:
            return None
        frame = frame[
            (frame["session_date"].astype(str) == str(self.args.session_date))
            & (frame["minute"] >= RTH_START_MINUTE)
            & (frame["minute"] < 16 * 60)
        ].copy()
        if frame.empty:
            return None
        frame = add_session_indicators(frame)
        return RthSessionView(
            session_date=str(self.args.session_date),
            timestamp=frame["bar_time_utc"].astype(str).tolist(),
            minute=frame["minute"].to_numpy(dtype=int),
            open=frame["open"].to_numpy(dtype=float),
            high=frame["high"].to_numpy(dtype=float),
            low=frame["low"].to_numpy(dtype=float),
            close=frame["close"].to_numpy(dtype=float),
            vwap=frame["vwap"].to_numpy(dtype=float),
            ema={
                9: frame["ema_9"].to_numpy(dtype=float),
                21: frame["ema_21"].to_numpy(dtype=float),
            },
            volume=frame["volume"].to_numpy(dtype=float),
            volume_ratio_20=frame["volume_ratio_20"].to_numpy(dtype=float),
        )

    def enrich_live_candidates(self, candidates: pd.DataFrame, session: RthSessionView, signal_index: int) -> pd.DataFrame:
        out = candidates.copy()
        signal_time = parse_iso_utc(str(session.timestamp[signal_index]))
        out["session_move_pct"] = safe_ratio(float(session.close[signal_index]), float(session.open[0])) - 1.0
        out["prev_5_move_pct"] = (
            safe_ratio(float(session.close[signal_index]), float(session.close[max(0, signal_index - 5)])) - 1.0
        )
        for code, prefix in (("US.QQQ", "qqq"), ("US.UVXY", "uvxy")):
            values = self.cross_symbol_rth_features(code, signal_time)
            for key, value in values.items():
                out[f"{prefix}_{key}"] = value
        out["x_risk_on_session"] = numeric_value(out.get("qqq_session_move_pct", np.nan)) - numeric_value(
            out.get("uvxy_session_move_pct", np.nan)
        )
        pre60 = {
            "tqqq": self.pre60_features(self.args.trade_code),
            "qqq": self.pre60_features("US.QQQ"),
            "uvxy": self.pre60_features("US.UVXY"),
        }
        for prefix, values in pre60.items():
            for key, value in values.items():
                out[f"{prefix}_path_pre60_{key}"] = value
        out["x_path_pre60_risk_on_pct"] = out["qqq_path_pre60_return_pct"] - out["uvxy_path_pre60_return_pct"]
        out["x_path_tqqq_pre60_beta_residual_pct"] = out["tqqq_path_pre60_return_pct"] - 3.0 * out[
            "qqq_path_pre60_return_pct"
        ]
        out["norm_vwap_distance_by_tqqq_pre60_vol"] = feature_ratio(
            out["vwap_distance_pct"], out["tqqq_path_pre60_realized_vol"]
        )
        out["norm_ema_diff_by_tqqq_pre60_vol"] = feature_ratio(
            out["ema_diff_pct"], out["tqqq_path_pre60_realized_vol"]
        )
        out["norm_session_move_by_tqqq_pre60_vol"] = feature_ratio(
            out["session_move_pct"], out["tqqq_path_pre60_realized_vol"]
        )
        out["norm_prev5_move_by_tqqq_pre60_vol"] = feature_ratio(
            out["prev_5_move_pct"], out["tqqq_path_pre60_realized_vol"]
        )
        out["norm_qqq_session_move_by_qqq_pre60_vol"] = feature_ratio(
            out["qqq_session_move_pct"], out["qqq_path_pre60_realized_vol"]
        )
        out["norm_uvxy_session_move_by_uvxy_pre60_vol"] = feature_ratio(
            out["uvxy_session_move_pct"], out["uvxy_path_pre60_realized_vol"]
        )
        out["rth_risk_on_minus_pre60_risk_on"] = out["x_risk_on_session"] - out["x_path_pre60_risk_on_pct"]
        out["qqq_rth_move_minus_pre60_return"] = out["qqq_session_move_pct"] - out["qqq_path_pre60_return_pct"]
        out["uvxy_rth_move_minus_pre60_return"] = out["uvxy_session_move_pct"] - out["uvxy_path_pre60_return_pct"]
        smc = smc_features_for_session(session, signal_index)
        for key, value in smc.items():
            out[key] = value
        out = add_known_categorical_features(out)
        out["date_ord"] = self.live_date_ord(session.session_date)
        return out

    def cross_symbol_rth_features(self, code: str, signal_time: datetime) -> dict[str, float]:
        frame = bars_to_frame(self.bars_by_code.get(code, []))
        if frame.empty:
            return {
                "session_move_pct": math.nan,
                "close_pos": math.nan,
                "prev_5_move_pct": math.nan,
                "ret_std_15": math.nan,
            }
        frame = frame[
            (frame["session_date"].astype(str) == str(self.args.session_date))
            & (frame["minute"] >= RTH_START_MINUTE)
            & (frame["minute"] < 16 * 60)
            & (pd.to_datetime(frame["bar_time_utc"], utc=True, errors="coerce") <= pd.Timestamp(signal_time))
        ].copy()
        if frame.empty:
            return {
                "session_move_pct": math.nan,
                "close_pos": math.nan,
                "prev_5_move_pct": math.nan,
                "ret_std_15": math.nan,
            }
        frame = frame.sort_values("bar_time_utc").reset_index(drop=True)
        close = pd.to_numeric(frame["close"], errors="coerce")
        high = pd.to_numeric(frame["high"], errors="coerce")
        low = pd.to_numeric(frame["low"], errors="coerce")
        idx = len(frame) - 1
        return {
            "session_move_pct": safe_ratio(float(close.iloc[idx]), float(frame["open"].iloc[0])) - 1.0,
            "close_pos": close_position(float(close.iloc[idx]), float(low.min()), float(high.max())),
            "prev_5_move_pct": safe_ratio(float(close.iloc[idx]), float(close.iloc[max(0, idx - 5)])) - 1.0,
            "ret_std_15": float(close.pct_change().tail(15).std()),
        }

    def pre60_features(self, code: str) -> dict[str, float]:
        frame = bars_to_frame(self.bars_by_code.get(code, []))
        if frame.empty:
            return {
                "return_pct": math.nan,
                "range_pct": math.nan,
                "close_pos": math.nan,
                "realized_vol": math.nan,
            }
        frame = frame[
            (frame["session_date"].astype(str) == str(self.args.session_date))
            & (frame["minute"] >= 8 * 60 + 30)
            & (frame["minute"] < RTH_START_MINUTE)
        ].copy()
        if frame.empty:
            return {
                "return_pct": math.nan,
                "range_pct": math.nan,
                "close_pos": math.nan,
                "realized_vol": math.nan,
            }
        frame = frame.sort_values("bar_time_utc").reset_index(drop=True)
        open_price = float(frame["open"].iloc[0])
        close = pd.to_numeric(frame["close"], errors="coerce")
        high = pd.to_numeric(frame["high"], errors="coerce")
        low = pd.to_numeric(frame["low"], errors="coerce")
        returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        return {
            "return_pct": safe_ratio(float(close.iloc[-1]), open_price) - 1.0,
            "range_pct": safe_ratio(float(high.max()) - float(low.min()), open_price),
            "close_pos": close_position(float(close.iloc[-1]), float(low.min()), float(high.max())),
            "realized_vol": float(returns.std(ddof=0) * math.sqrt(max(len(returns), 1))) if len(returns) else 0.0,
        }

    def live_date_ord(self, session_date: str) -> int:
        mapping = self.training["date_ord_by_session"]
        if session_date in mapping:
            return int(mapping[session_date])
        return int(len(mapping))

    def score_and_gate(self, candidates: pd.DataFrame) -> pd.DataFrame:
        x_live = feature_matrix(candidates, self.training["feature_columns"])
        pred = predict_components(
            self.training["fill_model"],
            {"single": self.training["win_model"]},
            {"single": self.training["ev_model"]},
            self.training["mfe_model"],
            self.training["mae_model"],
            x_live,
            args=self.model_args,
        )
        out = candidates.copy()
        out["ml_score"] = pred["score"]
        out["ml_fill_probability"] = pred["fill"]
        out["ml_win_probability"] = pred["win"]
        out["ml_stressed_ev"] = pred["ev"]
        out["ml_mfe"] = pred["mfe"]
        out["ml_mae"] = pred["mae"]
        out["ml_mfe_mae_margin"] = pred["mfe"] - pred["mae"]
        out["ml_threshold"] = self.training["thresholds"]["score"]
        keep = normal_profile_gate_mask(pred, self.training["thresholds"], self.model_args)
        return out.loc[keep].reset_index(drop=True)

    def finalize_live_candidates(self, candidates: pd.DataFrame, session: RthSessionView, signal_index: int) -> pd.DataFrame:
        out = candidates.copy()
        source_signal_time = parse_iso_utc(str(session.timestamp[signal_index]))
        submit_signal_time = source_signal_time + timedelta(minutes=1)
        out["source_signal_time_utc"] = source_signal_time.isoformat()
        out["signal_time"] = submit_signal_time.isoformat()
        out["signal_time_utc"] = submit_signal_time.isoformat()
        out["signal_time_et"] = submit_signal_time.astimezone(NY_TZ).isoformat()
        out["strategy_label"] = self.args.strategy_label
        out["paper_policy"] = self.args.paper_policy
        out["paper_limit_price"] = pd.to_numeric(out["limit_price"], errors="coerce").round(2)
        target_stop = out["paper_limit_price"].map(lambda price: exit_distances_for_limit_price(float(price), self.exit_spec))
        out["wf_target_per_share"] = [item[0] for item in target_stop]
        out["wf_stop_per_share"] = [item[1] for item in target_stop]
        out["wf_max_hold_minutes"] = int(self.exit_spec.max_hold_minutes)
        soft = self.active_soft_throttle()
        soft_feature = str(soft.get("feature") or "ml_fill_probability")
        soft_threshold = float(self.training["soft_fill_threshold"])
        soft_low_scale = float(soft.get("low_scale", 1.0))
        soft_else_scale = float(soft.get("else_scale", 1.0))
        soft_enabled = bool(soft.get("enabled", False)) and soft_low_scale < soft_else_scale - 1e-12
        if soft_enabled and soft_feature in out.columns and not math.isnan(soft_threshold):
            out["wf_position_scale"] = np.where(
                pd.to_numeric(out[soft_feature], errors="coerce").astype(float) <= soft_threshold,
                soft_low_scale,
                soft_else_scale,
            )
            out["soft_throttle_key"] = str(soft.get("key") or "soft_throttle")
            out["soft_throttle_reason"] = np.where(out["wf_position_scale"] < soft_else_scale, f"{soft_feature}_below_threshold", "")
        else:
            out["wf_position_scale"] = 1.0
            out["soft_throttle_key"] = str(soft.get("key") or "baseline_no_soft_throttle")
            out["soft_throttle_reason"] = ""
        out["estimated_intended_qty"] = out.apply(lambda row: estimate_order_qty(row, self.args), axis=1).astype(int)
        out = out[out["estimated_intended_qty"] > 0].copy()
        if out.empty:
            return empty_candidates()
        out["code"] = self.args.trade_code
        out["qty"] = out["estimated_intended_qty"].astype(int)
        out["price"] = out["paper_limit_price"].round(2)
        out["exec_order_key"] = out.apply(exec_order_key, axis=1)
        out["remark"] = out["exec_order_key"].map(lambda key: f"{ORDER_REMARK_PREFIX}:{key}")
        out = out[~out["exec_order_key"].astype(str).isin(self.generated_keys)].copy()
        self.generated_keys.update(out["exec_order_key"].astype(str).tolist())
        return out.reset_index(drop=True)

    def active_soft_throttle(self) -> dict[str, Any]:
        if self.artifact_fold:
            soft = self.artifact_fold.get("soft_throttle", {})
            if isinstance(soft, dict):
                return dict(soft)
        soft = self.artifact.get("soft_throttle", {})
        if isinstance(soft, dict):
            return dict(soft)
        return {"enabled": False, "key": "baseline_no_soft_throttle", "low_scale": 1.0, "else_scale": 1.0}


class LocalPaperEngine:
    def __init__(self, args: argparse.Namespace, paths: RuntimePaths, candidates: pd.DataFrame) -> None:
        self.args = args
        self.paths = paths
        self.candidates = candidates.copy()
        self.pending_orders: dict[str, dict[str, Any]] = {}
        self.open_positions: dict[str, dict[str, Any]] = {}
        self.closed_trades: list[dict[str, Any]] = []
        self.submitted_keys = load_existing_keys(paths.order_csv, "exec_order_key")
        self.closed_keys = load_existing_keys(paths.trade_csv, "exec_order_key")
        self.daily_net = load_daily_net(paths.trade_csv, str(args.session_date))
        self.equity = float(args.initial_capital) + self.daily_net

    def add_candidates(self, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        incoming = frame.copy()
        if "signal_time_utc" not in incoming.columns:
            incoming["signal_time_utc"] = pd.to_datetime(incoming["signal_time"], utc=True, errors="coerce")
        existing = set(self.candidates["exec_order_key"].dropna().astype(str)) if "exec_order_key" in self.candidates else set()
        incoming = incoming[~incoming["exec_order_key"].astype(str).isin(existing)].copy()
        if incoming.empty:
            return
        self.candidates = (
            pd.concat([self.candidates, incoming], ignore_index=True, sort=False)
            .drop_duplicates(["exec_order_key"], keep="first")
            .reset_index(drop=True)
        )

    def on_clock(self, clock_utc: datetime) -> None:
        if self.candidates.empty:
            return
        if self.daily_net <= -float(self.args.daily_loss_limit):
            return
        ready = self.candidates[pd.to_datetime(self.candidates["signal_time_utc"], utc=True) <= pd.Timestamp(clock_utc)]
        if ready.empty:
            return
        for row in ready.sort_values(["signal_time_utc", "signal_index", "price"]).to_dict("records"):
            key = str(row["exec_order_key"])
            if key in self.submitted_keys or key in self.closed_keys:
                continue
            if self.args.max_orders and len(self.submitted_keys) >= int(self.args.max_orders):
                break
            if self.open_positions or self.pending_orders:
                continue
            if str(row.get("side", "")).lower() != "long" and not self.args.allow_short:
                self.log_order(row, "blocked_unsupported_side", clock_utc, note=str(row.get("side", "")))
                continue
            self.submit_local_order(row, clock_utc)

    def on_bar(self, bar: dict[str, Any]) -> None:
        if bar["code"] != self.args.trade_code:
            return
        bar_time = parse_iso_utc(bar["bar_time_utc"])
        self.on_clock(bar_time)
        self.update_pending_orders(bar, bar_time)
        self.update_positions(bar, bar_time)

    def submit_local_order(self, row: dict[str, Any], clock_utc: datetime) -> None:
        key = str(row["exec_order_key"])
        order = {
            **row,
            "status": "submitted",
            "submitted_at_utc": clock_utc.isoformat(),
            "filled_at_utc": "",
            "cancelled_at_utc": "",
            "cancel_reason": "",
            "filled_qty": 0,
            "fill_price": "",
            "entry_fill_through_cents": float(self.args.entry_fill_through_cents),
        }
        self.pending_orders[key] = order
        self.submitted_keys.add(key)
        self.log_order(order, "submitted", clock_utc)

    def update_pending_orders(self, bar: dict[str, Any], bar_time: datetime) -> None:
        for key, order in list(self.pending_orders.items()):
            signal_time = parse_iso_utc(str(order["signal_time_utc"]))
            timeout = signal_time + timedelta(minutes=int(order.get("entry_timeout_bars", 1)))
            if bar_time > timeout:
                order["status"] = "cancelled"
                order["cancelled_at_utc"] = bar_time.isoformat()
                order["cancel_reason"] = "entry_timeout"
                self.log_order(order, "cancelled_entry_timeout", bar_time)
                self.pending_orders.pop(key, None)
                continue
            if entry_filled(order, bar, float(self.args.entry_fill_through_cents) / 100.0):
                fill_price = float(order["price"])
                qty = int(order["qty"])
                order["status"] = "filled"
                order["filled_at_utc"] = bar_time.isoformat()
                order["filled_qty"] = qty
                order["fill_price"] = fill_price
                self.log_order(order, "filled", bar_time)
                self.open_positions[key] = build_position(order, fill_price, qty, bar_time)
                self.pending_orders.pop(key, None)

    def update_positions(self, bar: dict[str, Any], bar_time: datetime) -> None:
        for key, position in list(self.open_positions.items()):
            exit_reason, exit_price = exit_hit(position, bar, bar_time)
            if not exit_reason:
                continue
            qty = int(position["qty"])
            entry_price = float(position["entry_price"])
            gross = (float(exit_price) - entry_price) * qty
            commission = 2.0 * float(self.args.commission_per_share_side) * qty
            net = gross - commission
            self.daily_net += net
            self.equity += net
            trade = {
                **position,
                "exit_time_utc": bar_time.isoformat(),
                "exit_price": round(float(exit_price), 6),
                "exit_reason": exit_reason,
                "gross_pnl": round(gross, 6),
                "commission": round(commission, 6),
                "net_pnl": round(net, 6),
                "equity_after": round(self.equity, 6),
                "daily_net_after": round(self.daily_net, 6),
            }
            append_csv_row(self.paths.trade_csv, trade)
            append_jsonl(self.paths.events_jsonl, {"type": "trade_closed", **trade})
            self.closed_trades.append(trade)
            self.closed_keys.add(key)
            self.open_positions.pop(key, None)

    def log_order(self, row: dict[str, Any], status: str, clock_utc: datetime, *, note: str = "") -> None:
        out = {
            "event_time_utc": clock_utc.isoformat(),
            "exec_order_key": row.get("exec_order_key", ""),
            "remark": row.get("remark", ""),
            "strategy_label": row.get("strategy_label", ""),
            "paper_policy": row.get("paper_policy", ""),
            "session_date": row.get("session_date", ""),
            "signal_time_utc": row.get("signal_time_utc", ""),
            "signal_index": row.get("signal_index", ""),
            "side": row.get("side", ""),
            "code": row.get("code", self.args.trade_code),
            "qty": row.get("qty", ""),
            "price": row.get("price", ""),
            "status": status,
            "filled_qty": row.get("filled_qty", ""),
            "fill_price": row.get("fill_price", ""),
            "target_per_share": row.get("wf_target_per_share", ""),
            "stop_per_share": row.get("wf_stop_per_share", ""),
            "max_hold_minutes": row.get("wf_max_hold_minutes", ""),
            "note": note,
        }
        append_csv_row(self.paths.order_csv, out)
        append_jsonl(self.paths.events_jsonl, {"type": "order_event", **out})


def runtime_paths(out_dir: Path, session_date: str) -> RuntimePaths:
    out_dir.mkdir(parents=True, exist_ok=True)
    return RuntimePaths(
        bars_csv=out_dir / f"futu_sub_1m_bars_{session_date}.csv",
        events_jsonl=out_dir / f"paper_events_{session_date}.jsonl",
        calc_jsonl=out_dir / f"calc_logs_{session_date}.jsonl",
        order_csv=out_dir / f"paper_orders_{session_date}.csv",
        trade_csv=out_dir / f"paper_trades_{session_date}.csv",
        signal_csv=out_dir / f"live_signal_candidates_{session_date}.csv",
        state_json=out_dir / f"paper_state_{session_date}.json",
        report_md=out_dir / f"paper_report_{session_date}.md",
        summary_json=out_dir / f"paper_summary_{session_date}.json",
    )


def ensure_order_record_csv_headers(paths: RuntimePaths) -> None:
    ensure_csv_header(paths.order_csv, LOCAL_ORDER_CSV_COLUMNS)
    ensure_csv_header(paths.trade_csv, LOCAL_TRADE_CSV_COLUMNS)


def ensure_csv_header(path: Path, columns: list[str]) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=columns).to_csv(path, index=False)


def subscribe_klines(futu: Any, quote_ctx: Any, codes: list[str], args: argparse.Namespace) -> None:
    session = quote_session(futu, args)
    ret, data = quote_ctx.subscribe(
        codes,
        [futu.SubType.K_1M],
        is_first_push=True,
        subscribe_push=True,
        session=session,
    )
    if ret != futu.RET_OK:
        raise SystemExit(f"Futu subscribe K_1M failed: {data}")


def bootstrap_current_klines(
    futu: Any,
    quote_ctx: Any,
    codes: list[str],
    args: argparse.Namespace,
    store: BarStore,
    engine: LocalPaperEngine,
    live_signal_engine: "LiveSignalEngine | None",
) -> None:
    session = quote_session(futu, args)
    for code in codes:
        try:
            ret, data = quote_ctx.get_cur_kline(code, int(args.bootstrap_bars), futu.KLType.K_1M, session=session)
        except TypeError:
            ret, data = quote_ctx.get_cur_kline(code, int(args.bootstrap_bars), futu.KLType.K_1M)
        if ret != futu.RET_OK:
            append_jsonl(store.paths.events_jsonl, {"type": "bootstrap_error", "code": code, "message": str(data), "time": now_utc()})
            continue
        for row in data.to_dict("records"):
            bar = store.add_bar(row, source="bootstrap")
            if bar:
                process_bar(args, paths=store.paths, engine=engine, live_signal_engine=live_signal_engine, bar=bar)


def quote_session(futu: Any, args: argparse.Namespace) -> Any:
    return getattr(futu.Session, str(args.quote_session), futu.Session.ALL)


def replay_saved_bars(
    args: argparse.Namespace,
    paths: RuntimePaths,
    store: BarStore,
    engine: LocalPaperEngine,
    live_signal_engine: "LiveSignalEngine | None",
) -> None:
    if not args.replay_bars_csv.exists():
        raise SystemExit(f"replay bars csv not found: {args.replay_bars_csv}")
    bars = pd.read_csv(args.replay_bars_csv)
    if bars.empty:
        return
    append_jsonl(
        paths.events_jsonl,
        {
            "type": "replay_start",
            "time": now_utc(),
            "session_date": args.session_date,
            "replay_bars_csv": str(args.replay_bars_csv),
        },
    )
    bars["_bar_time_utc_sort"] = pd.to_datetime(
        bars.get("bar_time_utc", bars.get("time_key")),
        utc=True,
        errors="coerce",
    )
    bars = bars.sort_values(["_bar_time_utc_sort", "code"]).drop(columns=["_bar_time_utc_sort"])
    for row in bars.to_dict("records"):
        bar = store.add_bar(row, source="replay")
        if bar:
            process_bar(args, paths=paths, engine=engine, live_signal_engine=live_signal_engine, bar=bar)
    write_state(args, paths, store, engine)
    append_jsonl(paths.events_jsonl, {"type": "replay_stop", "time": now_utc(), "session_date": args.session_date})


def run_loop(
    args: argparse.Namespace,
    paths: RuntimePaths,
    store: BarStore,
    engine: LocalPaperEngine,
    live_signal_engine: "LiveSignalEngine | None",
    event_queue: queue.Queue[dict[str, Any]],
    stop: StopFlag,
) -> None:
    start = time.time()
    last_state_write = 0.0
    append_jsonl(paths.events_jsonl, {"type": "runner_start", "time": now_utc(), "session_date": args.session_date})
    while not stop.stop:
        if int(args.duration_seconds) > 0 and time.time() - start >= int(args.duration_seconds):
            break
        try:
            event = event_queue.get(timeout=0.5)
        except queue.Empty:
            engine.on_clock(datetime.now(UTC))
            if time.time() - last_state_write > 5:
                write_state(args, paths, store, engine)
                last_state_write = time.time()
            continue
        if event["type"] == "kline":
            bar = store.add_bar(event["row"], source="push")
            if bar:
                process_bar(args, paths=paths, engine=engine, live_signal_engine=live_signal_engine, bar=bar)
        else:
            append_jsonl(paths.events_jsonl, event)
        if time.time() - last_state_write > 5:
            write_state(args, paths, store, engine)
            last_state_write = time.time()
    write_state(args, paths, store, engine)
    append_jsonl(paths.events_jsonl, {"type": "runner_stop", "time": now_utc(), "session_date": args.session_date})


def process_bar(
    args: argparse.Namespace,
    *,
    paths: RuntimePaths,
    engine: LocalPaperEngine,
    live_signal_engine: "LiveSignalEngine | None",
    bar: dict[str, Any],
) -> None:
    if live_signal_engine is not None:
        generated = live_signal_engine.on_bar(
            bar,
            generate=bar.get("source") != "bootstrap" or bool(args.live_generate_on_bootstrap),
        )
        if not generated.empty:
            engine.add_candidates(generated)
            append_jsonl(
                paths.events_jsonl,
                {
                    "type": "live_signal_candidates",
                    "time": now_utc(),
                    "session_date": args.session_date,
                    "rows": int(len(generated)),
                },
            )
    engine.on_bar(bar)


def live_model_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        fill_through_cents=float(args.live_fill_through_cents),
        label_exit_adverse_per_share=float(args.live_label_adverse_per_share),
        commission_per_share_side=float(args.commission_per_share_side),
        max_iter=100,
        learning_rate=0.045,
        max_leaf_nodes=12,
        min_samples_leaf=160,
        l2=0.10,
        robust_adverses_per_share="",
        robust_score_mode="blend_win",
        robust_score_weights="",
        robust_ev_mode="min",
        win_gate_direction="keep_above",
        ev_gate_direction="keep_above",
        mfe_gate_direction="keep_above",
        mae_gate_direction="keep_below",
    )


def save_live_model_bundle(
    path: Path,
    *,
    args: argparse.Namespace,
    artifact: dict[str, Any],
    artifact_fold: dict[str, Any] | None,
    training: dict[str, Any],
    model_args: argparse.Namespace,
) -> None:
    try:
        import joblib
    except ImportError as exc:
        raise SystemExit(f"joblib is required to save live model bundle: {exc}") from exc
    payload_training = {key: value for key, value in training.items() if key != "_bundle_metadata"}
    bundle = {
        "artifact_type": "tqqq_futu_live_model_bundle",
        "version": 1,
        "created_at_utc": now_utc(),
        "session_date": str(args.session_date),
        "strategy_label": str(args.strategy_label),
        "paper_policy": str(args.paper_policy),
        "deployment_artifact": str(args.live_deployment_artifact),
        "deployment_artifact_sha256": sha256_file(Path(args.live_deployment_artifact)),
        "live_order_universe": str(args.live_order_universe),
        "live_history_data": str(args.live_history_data),
        "live_bracket": str(args.live_bracket),
        "artifact_fold": artifact_fold.get("fold", "") if artifact_fold else "",
        "artifact_profile_key": artifact.get("profile_key", ""),
        "artifact_exit_key": artifact.get("exit_key", ""),
        "model_args": namespace_to_plain_dict(model_args),
        "training_rows": int(payload_training.get("training_rows", 0)),
        "filled_training_rows": int(payload_training.get("filled_training_rows", 0)),
        "feature_count": int(len(payload_training.get("feature_columns", []))),
        "threshold_source": str(payload_training.get("threshold_source", "")),
        "first_session": str(payload_training.get("first_session", "")),
        "last_session": str(payload_training.get("last_session", "")),
        "training": payload_training,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def namespace_to_plain_dict(value: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, item in vars(value).items():
        if isinstance(item, Path):
            out[key] = str(item)
        elif isinstance(item, (str, int, float, bool)) or item is None:
            out[key] = item
        else:
            out[key] = str(item)
    return out


def sha256_file(path: Path) -> str:
    import hashlib

    if not path.exists():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def dedupe_bar_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        by_key[(str(row.get("code", "")), str(row.get("time_key", "")))] = row
    return sorted(by_key.values(), key=lambda row: (str(row.get("code", "")), str(row.get("bar_time_utc", ""))))


def bars_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).copy()
    if "bar_time_et" not in frame.columns or "bar_time_utc" not in frame.columns:
        return pd.DataFrame()
    timestamps = pd.to_datetime(frame["bar_time_et"], errors="coerce")
    frame = frame[timestamps.notna()].copy()
    timestamps = pd.to_datetime(frame["bar_time_et"], errors="coerce")
    frame["session_date"] = timestamps.dt.date.astype(str)
    frame["minute"] = timestamps.dt.hour * 60 + timestamps.dt.minute
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"]).copy()
    frame["volume"] = frame["volume"].fillna(0.0).clip(lower=0.0)
    return frame.sort_values("bar_time_utc").drop_duplicates(["code", "time_key"], keep="last").reset_index(drop=True)


def add_session_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values("bar_time_utc").reset_index(drop=True).copy()
    cumulative_volume = out["volume"].cumsum()
    typical = (out["high"] + out["low"] + out["close"]) / 3.0
    cumulative_notional = (typical * out["volume"]).cumsum()
    out["vwap"] = cumulative_notional / cumulative_volume.replace(0.0, np.nan)
    out["vwap"] = out["vwap"].ffill().fillna(out["close"])
    out["ema_9"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema_21"] = out["close"].ewm(span=21, adjust=False).mean()
    rolling_volume = out["volume"].rolling(20, min_periods=5).mean()
    out["volume_ratio_20"] = out["volume"] / rolling_volume.replace(0.0, np.nan)
    out["volume_ratio_20"] = out["volume_ratio_20"].fillna(0.0)
    return out


def smc_features_for_session(session: RthSessionView, signal_index: int) -> dict[str, float]:
    frame = pd.DataFrame(
        {
            "session_date": session.session_date,
            "minute": session.minute,
            "open": session.open,
            "high": session.high,
            "low": session.low,
            "close": session.close,
            "volume": session.volume,
        }
    )
    close = frame["close"]
    high = frame["high"]
    low = frame["low"]
    open_price = frame["open"]
    bar_range = (high - low).replace(0.0, np.nan)
    body_abs = (close - open_price).abs()
    prev_high20 = high.rolling(20, min_periods=3).max().shift(1)
    prev_low20 = low.rolling(20, min_periods=3).min().shift(1)
    prev_high60 = high.rolling(60, min_periods=10).max().shift(1)
    prev_low60 = low.rolling(60, min_periods=10).min().shift(1)
    avg_range20 = bar_range.rolling(20, min_periods=5).mean().shift(1)
    avg_volume20 = frame["volume"].rolling(20, min_periods=5).mean().shift(1)
    cum_high = high.cummax()
    cum_low = low.cummin()
    rolling_high60 = high.rolling(60, min_periods=10).max()
    rolling_low60 = low.rolling(60, min_periods=10).min()
    bos_up20 = close > prev_high20
    bos_down20 = close < prev_low20
    sweep_low20 = (low < prev_low20) & (close > prev_low20)
    sweep_high20 = (high > prev_high20) & (close < prev_high20)
    bull_fvg = low > high.shift(2)
    bear_fvg = high < low.shift(2)
    state = smc_state_for_frame(frame, bos_up20.fillna(False), bos_down20.fillna(False), bull_fvg.fillna(False), bear_fvg.fillna(False), avg_range20)
    i = int(signal_index)
    return {
        "smc_session_close_pos": close_position(float(close.iloc[i]), float(cum_low.iloc[i]), float(cum_high.iloc[i])),
        "smc_roll60_close_pos": close_position(float(close.iloc[i]), float(rolling_low60.iloc[i]), float(rolling_high60.iloc[i])),
        "smc_close_to_prev_low20_by_range": safe_ratio(float(close.iloc[i]) - float(prev_low20.iloc[i]), float(avg_range20.iloc[i])),
        "smc_close_to_prev_high20_by_range": safe_ratio(float(close.iloc[i]) - float(prev_high20.iloc[i]), float(avg_range20.iloc[i])),
        "smc_close_to_prev_low60_by_range": safe_ratio(float(close.iloc[i]) - float(prev_low60.iloc[i]), float(avg_range20.iloc[i])),
        "smc_close_to_prev_high60_by_range": safe_ratio(float(close.iloc[i]) - float(prev_high60.iloc[i]), float(avg_range20.iloc[i])),
        "smc_equal_low20_by_range": safe_ratio(abs(float(low.iloc[i]) - float(prev_low20.iloc[i])), float(avg_range20.iloc[i])),
        "smc_equal_high20_by_range": safe_ratio(abs(float(high.iloc[i]) - float(prev_high20.iloc[i])), float(avg_range20.iloc[i])),
        "smc_sweep_low20": float(bool(sweep_low20.iloc[i])),
        "smc_sweep_high20": float(bool(sweep_high20.iloc[i])),
        "smc_sweep_low20_depth_by_range": safe_ratio(max(float(prev_low20.iloc[i]) - float(low.iloc[i]), 0.0), float(avg_range20.iloc[i])),
        "smc_sweep_high20_depth_by_range": safe_ratio(max(float(high.iloc[i]) - float(prev_high20.iloc[i]), 0.0), float(avg_range20.iloc[i])),
        "smc_bos_up20": float(bool(bos_up20.iloc[i])),
        "smc_bos_down20": float(bool(bos_down20.iloc[i])),
        "smc_bos_up60": float(bool(close.iloc[i] > prev_high60.iloc[i])),
        "smc_bos_down60": float(bool(close.iloc[i] < prev_low60.iloc[i])),
        "smc_body_to_range": safe_ratio(float(body_abs.iloc[i]), float(bar_range.iloc[i])),
        "smc_range_to_avg20": safe_ratio(float(bar_range.iloc[i]), float(avg_range20.iloc[i])),
        "smc_volume_to_avg20": safe_ratio(float(frame["volume"].iloc[i]), float(avg_volume20.iloc[i])),
        "smc_displacement_up": float(
            bool(close.iloc[i] > open_price.iloc[i])
            and safe_ratio(float(bar_range.iloc[i]), float(avg_range20.iloc[i])) > 1.5
            and safe_ratio(float(body_abs.iloc[i]), float(bar_range.iloc[i])) > 0.60
        ),
        "smc_displacement_down": float(
            bool(close.iloc[i] < open_price.iloc[i])
            and safe_ratio(float(bar_range.iloc[i]), float(avg_range20.iloc[i])) > 1.5
            and safe_ratio(float(body_abs.iloc[i]), float(bar_range.iloc[i])) > 0.60
        ),
        "smc_bull_fvg": float(bool(bull_fvg.iloc[i])),
        "smc_bear_fvg": float(bool(bear_fvg.iloc[i])),
        "smc_bull_fvg_width_by_range": safe_ratio(max(float(low.iloc[i]) - float(high.shift(2).iloc[i]), 0.0), float(avg_range20.iloc[i])),
        "smc_bear_fvg_width_by_range": safe_ratio(max(float(low.shift(2).iloc[i]) - float(high.iloc[i]), 0.0), float(avg_range20.iloc[i])),
        "smc_session_low_age_minutes": age_since_extreme(frame, cum_low, "low", i, is_low=True),
        "smc_session_high_age_minutes": age_since_extreme(frame, cum_high, "high", i, is_low=False),
        **{key: values[i] for key, values in state.items()},
    }


def smc_state_for_frame(
    frame: pd.DataFrame,
    bos_up20: pd.Series,
    bos_down20: pd.Series,
    bull_fvg: pd.Series,
    bear_fvg: pd.Series,
    avg_range20: pd.Series,
) -> dict[str, np.ndarray]:
    n = len(frame)
    last_break_dir = np.zeros(n, dtype=float)
    bars_since_break = np.full(n, np.nan, dtype=float)
    choch_up = np.zeros(n, dtype=float)
    choch_down = np.zeros(n, dtype=float)
    bull_ob_age = np.full(n, np.nan, dtype=float)
    bear_ob_age = np.full(n, np.nan, dtype=float)
    close_to_bull_ob_mid = np.full(n, np.nan, dtype=float)
    close_to_bear_ob_mid = np.full(n, np.nan, dtype=float)
    near_bull_ob = np.zeros(n, dtype=float)
    near_bear_ob = np.zeros(n, dtype=float)
    bull_fvg_age = np.full(n, np.nan, dtype=float)
    bear_fvg_age = np.full(n, np.nan, dtype=float)
    close_to_bull_fvg_mid = np.full(n, np.nan, dtype=float)
    close_to_bear_fvg_mid = np.full(n, np.nan, dtype=float)
    last_dir = 0
    last_break_i: int | None = None
    last_bearish_candle: tuple[int, float, float] | None = None
    last_bullish_candle: tuple[int, float, float] | None = None
    bull_ob: tuple[int, float, float] | None = None
    bear_ob: tuple[int, float, float] | None = None
    bull_gap: tuple[int, float, float] | None = None
    bear_gap: tuple[int, float, float] | None = None
    for i in range(n):
        open_price = float(frame.at[i, "open"])
        high_price = float(frame.at[i, "high"])
        low_price = float(frame.at[i, "low"])
        close_price = float(frame.at[i, "close"])
        scale = finite_float(avg_range20.iloc[i], default=math.nan)
        if bool(bos_up20.iloc[i]):
            choch_up[i] = 1.0 if last_dir < 0 else 0.0
            last_dir = 1
            last_break_i = i
            if last_bearish_candle is not None:
                bull_ob = last_bearish_candle
        elif bool(bos_down20.iloc[i]):
            choch_down[i] = 1.0 if last_dir > 0 else 0.0
            last_dir = -1
            last_break_i = i
            if last_bullish_candle is not None:
                bear_ob = last_bullish_candle
        last_break_dir[i] = float(last_dir)
        if last_break_i is not None:
            bars_since_break[i] = float(i - last_break_i)
        if bool(bull_fvg.iloc[i]) and i >= 2:
            bull_gap = (i, float(frame.at[i - 2, "high"]), low_price)
        if bool(bear_fvg.iloc[i]) and i >= 2:
            bear_gap = (i, high_price, float(frame.at[i - 2, "low"]))
        if bull_ob is not None:
            ob_i, ob_low, ob_high = bull_ob
            mid = 0.5 * (ob_low + ob_high)
            bull_ob_age[i] = float(i - ob_i)
            close_to_bull_ob_mid[i] = safe_ratio(close_price - mid, scale)
            near_bull_ob[i] = 1.0 if ob_low <= close_price <= ob_high else 0.0
        if bear_ob is not None:
            ob_i, ob_low, ob_high = bear_ob
            mid = 0.5 * (ob_low + ob_high)
            bear_ob_age[i] = float(i - ob_i)
            close_to_bear_ob_mid[i] = safe_ratio(close_price - mid, scale)
            near_bear_ob[i] = 1.0 if ob_low <= close_price <= ob_high else 0.0
        if bull_gap is not None:
            gap_i, gap_low, gap_high = bull_gap
            bull_fvg_age[i] = float(i - gap_i)
            close_to_bull_fvg_mid[i] = safe_ratio(close_price - 0.5 * (gap_low + gap_high), scale)
        if bear_gap is not None:
            gap_i, gap_low, gap_high = bear_gap
            bear_fvg_age[i] = float(i - gap_i)
            close_to_bear_fvg_mid[i] = safe_ratio(close_price - 0.5 * (gap_low + gap_high), scale)
        if close_price < open_price:
            last_bearish_candle = (i, low_price, high_price)
        elif close_price > open_price:
            last_bullish_candle = (i, low_price, high_price)
    return {
        "smc_last_break_dir20": last_break_dir,
        "smc_bars_since_break20": bars_since_break,
        "smc_choch_up20": choch_up,
        "smc_choch_down20": choch_down,
        "smc_bull_ob_age": bull_ob_age,
        "smc_bear_ob_age": bear_ob_age,
        "smc_close_to_bull_ob_mid_by_range": close_to_bull_ob_mid,
        "smc_close_to_bear_ob_mid_by_range": close_to_bear_ob_mid,
        "smc_near_bull_ob": near_bull_ob,
        "smc_near_bear_ob": near_bear_ob,
        "smc_bull_fvg_age": bull_fvg_age,
        "smc_bear_fvg_age": bear_fvg_age,
        "smc_close_to_bull_fvg_mid_by_range": close_to_bull_fvg_mid,
        "smc_close_to_bear_fvg_mid_by_range": close_to_bear_fvg_mid,
    }


def age_since_extreme(frame: pd.DataFrame, cumulative_extreme: pd.Series, value_column: str, index: int, *, is_low: bool) -> float:
    if is_low:
        is_new = frame[value_column] <= cumulative_extreme + 1e-12
    else:
        is_new = frame[value_column] >= cumulative_extreme - 1e-12
    minutes = frame["minute"].where(is_new).ffill()
    return float(frame["minute"].iloc[index] - minutes.iloc[index]) if pd.notna(minutes.iloc[index]) else math.nan


def close_position(close: float, low: float, high: float) -> float:
    if not all(math.isfinite(value) for value in (close, low, high)) or abs(high - low) <= 1e-12:
        return 0.5
    return (close - low) / (high - low)


def safe_ratio(numerator: float, denominator: float) -> float:
    if not math.isfinite(numerator) or not math.isfinite(denominator) or abs(denominator) <= 1e-12:
        return math.nan
    return numerator / denominator


def numeric_value(value: Any) -> float:
    if isinstance(value, pd.Series):
        value = value.iloc[0] if len(value) else math.nan
    return finite_float(value, default=math.nan)


def feature_ratio(numerator: Any, denominator: Any) -> Any:
    denom = pd.to_numeric(denominator, errors="coerce").abs()
    numer = pd.to_numeric(numerator, errors="coerce")
    return numer / denom.where(denom > 1e-12, np.nan)


def build_candidate_plan(args: argparse.Namespace) -> pd.DataFrame:
    if not args.candidate_orders.exists():
        raise SystemExit(f"candidate order sheet not found: {args.candidate_orders}")
    frame = pd.read_csv(args.candidate_orders)
    frame = normalize_order_sheet(frame, args)
    frame["session_date"] = frame["session_date"].astype(str)
    frame = frame[
        (frame["session_date"] == str(args.session_date))
        & (frame["strategy_label"].astype(str) == args.strategy_label)
        & (frame["paper_policy"].astype(str) == args.paper_policy)
    ].copy()
    if frame.empty:
        return empty_candidates()
    frame["signal_time_utc"] = pd.to_datetime(frame["signal_time"], utc=True, errors="coerce")
    frame["signal_time_et"] = frame["signal_time_utc"].dt.tz_convert(NY_TZ)
    if not args.include_future_signals:
        now_et = datetime.now(NY_TZ)
        frame = frame[frame["signal_time_et"] <= now_et].copy()
    frame["paper_limit_price"] = pd.to_numeric(frame["paper_limit_price"], errors="coerce")
    frame["estimated_intended_qty"] = pd.to_numeric(frame["estimated_intended_qty"], errors="coerce").fillna(0).astype(int)
    for col in ("ml_score", "ml_fill_probability", "wf_target_per_share", "wf_stop_per_share", "wf_max_hold_minutes"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame[
        frame["signal_time_utc"].notna()
        & frame["paper_limit_price"].notna()
        & (frame["estimated_intended_qty"] > 0)
    ].copy()
    if frame.empty:
        return empty_candidates()
    signal_counts = (
        frame.groupby(["session_date", "signal_index"], dropna=False).size().rename("source_candidate_rows_for_signal")
    )
    frame = frame.merge(signal_counts, on=["session_date", "signal_index"], how="left")
    frame = collapse_execution_policy(frame, args.execution_policy)
    frame["code"] = args.trade_code
    frame["qty"] = frame["estimated_intended_qty"].astype(int)
    frame["price"] = frame["paper_limit_price"].round(2)
    frame["exec_order_key"] = frame.apply(exec_order_key, axis=1)
    frame["remark"] = frame["exec_order_key"].map(lambda key: f"{ORDER_REMARK_PREFIX}:{key}")
    keep = [
        "exec_order_key",
        "remark",
        "strategy_label",
        "paper_policy",
        "session_date",
        "signal_time",
        "signal_time_utc",
        "signal_time_et",
        "signal_index",
        "minute",
        "side",
        "code",
        "qty",
        "price",
        "paper_limit_price",
        "entry_timeout_bars",
        "estimated_intended_qty",
        "wf_position_scale",
        "ml_score",
        "ml_fill_probability",
        "wf_target_per_share",
        "wf_stop_per_share",
        "wf_max_hold_minutes",
        "source_candidate_rows_for_signal",
    ]
    return frame[[col for col in keep if col in frame.columns]].sort_values(["signal_time_utc", "signal_index", "price"])


def normalize_order_sheet(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = frame.copy()
    if "strategy_label" not in out.columns:
        out["strategy_label"] = args.strategy_label
    if "paper_policy" not in out.columns:
        out["paper_policy"] = args.paper_policy
    if "paper_limit_price" not in out.columns and "limit_price" in out.columns:
        out["paper_limit_price"] = out["limit_price"]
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


def collapse_execution_policy(frame: pd.DataFrame, policy: str) -> pd.DataFrame:
    if policy == "none":
        return frame.sort_values(["session_date", "signal_index", "paper_limit_price"]).copy()
    if policy == "best-score-per-signal":
        return (
            frame.sort_values(
                ["session_date", "signal_index", "ml_score", "ml_fill_probability", "paper_limit_price"],
                ascending=[True, True, False, False, True],
            )
            .drop_duplicates(["session_date", "signal_index"], keep="first")
            .reset_index(drop=True)
        )
    if policy == "most-patient-per-signal":
        return (
            frame.sort_values(["session_date", "signal_index", "paper_limit_price"], ascending=[True, True, True])
            .drop_duplicates(["session_date", "signal_index"], keep="first")
            .reset_index(drop=True)
        )
    if policy == "least-patient-per-signal":
        return (
            frame.sort_values(["session_date", "signal_index", "paper_limit_price"], ascending=[True, True, False])
            .drop_duplicates(["session_date", "signal_index"], keep="first")
            .reset_index(drop=True)
        )
    raise ValueError(f"Unknown execution policy: {policy}")


def empty_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "exec_order_key",
            "remark",
            "strategy_label",
            "paper_policy",
            "session_date",
            "signal_time",
            "signal_time_utc",
            "signal_index",
            "side",
            "code",
            "qty",
            "price",
            "entry_timeout_bars",
            "wf_target_per_share",
            "wf_stop_per_share",
            "wf_max_hold_minutes",
        ]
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


def normalize_kline_row(row: dict[str, Any], *, source: str) -> dict[str, Any]:
    code = str(row.get("code", ""))
    time_key = str(row.get("time_key", ""))
    bar_time_et = parse_futu_market_time(time_key)
    return {
        "received_at_utc": now_utc(),
        "source": source,
        "code": code,
        "time_key": time_key,
        "bar_time_et": bar_time_et.isoformat(),
        "bar_time_utc": bar_time_et.astimezone(UTC).isoformat(),
        "open": finite_float(row.get("open"), default=math.nan),
        "high": finite_float(row.get("high"), default=math.nan),
        "low": finite_float(row.get("low"), default=math.nan),
        "close": finite_float(row.get("close"), default=math.nan),
        "volume": finite_float(row.get("volume"), default=0.0),
        "turnover": finite_float(row.get("turnover"), default=0.0),
        "k_type": row.get("k_type", ""),
    }


def parse_futu_market_time(value: str) -> datetime:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return datetime.now(NY_TZ)
    if ts.tzinfo is None:
        return ts.to_pydatetime().replace(tzinfo=NY_TZ)
    return ts.to_pydatetime().astimezone(NY_TZ)


def entry_filled(order: dict[str, Any], bar: dict[str, Any], through: float) -> bool:
    side = str(order.get("side", "")).lower()
    price = float(order["price"])
    if side == "long":
        return float(bar["low"]) <= price - through
    if side == "short":
        return float(bar["high"]) >= price + through
    return False


def build_position(order: dict[str, Any], fill_price: float, qty: int, fill_time: datetime) -> dict[str, Any]:
    target_dist = finite_float(order.get("wf_target_per_share"), default=0.0)
    stop_dist = finite_float(order.get("wf_stop_per_share"), default=0.0)
    hold_minutes = int(finite_float(order.get("wf_max_hold_minutes"), default=8.0))
    side = str(order.get("side", "long")).lower()
    if side == "long":
        target = fill_price + target_dist
        stop = fill_price - stop_dist
    else:
        target = fill_price - target_dist
        stop = fill_price + stop_dist
    return {
        "exec_order_key": order["exec_order_key"],
        "remark": order.get("remark", ""),
        "strategy_label": order.get("strategy_label", ""),
        "paper_policy": order.get("paper_policy", ""),
        "session_date": order.get("session_date", ""),
        "signal_time_utc": order.get("signal_time_utc", ""),
        "signal_index": order.get("signal_index", ""),
        "side": side,
        "code": order.get("code", "US.TQQQ"),
        "qty": qty,
        "entry_time_utc": fill_time.isoformat(),
        "entry_price": round(fill_price, 6),
        "target_price": round(target, 6),
        "stop_price": round(stop, 6),
        "timeout_time_utc": (fill_time + timedelta(minutes=hold_minutes)).isoformat(),
        "target_per_share": target_dist,
        "stop_per_share": stop_dist,
        "max_hold_minutes": hold_minutes,
    }


def exit_hit(position: dict[str, Any], bar: dict[str, Any], bar_time: datetime) -> tuple[str, float | None]:
    side = str(position["side"]).lower()
    target = float(position["target_price"])
    stop = float(position["stop_price"])
    timeout_time = parse_iso_utc(position["timeout_time_utc"])
    high = float(bar["high"])
    low = float(bar["low"])
    close = float(bar["close"])
    if side == "long":
        if low <= stop:
            return "stop", stop
        if high >= target:
            return "target", target
    else:
        if high >= stop:
            return "stop", stop
        if low <= target:
            return "target", target
    if bar_time >= timeout_time:
        return "timeout", close
    return "", None


def append_csv_row(path: Path, row: dict[str, Any]) -> None:
    frame = pd.DataFrame([row])
    frame.to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    row = with_inferred_session_date(path, row)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(to_jsonable(row), sort_keys=True) + "\n")


def with_inferred_session_date(path: Path, row: dict[str, Any]) -> dict[str, Any]:
    if "session_date" in row:
        return row
    stem = path.stem
    for prefix in ("paper_events_", "calc_logs_"):
        if stem.startswith(prefix):
            inferred = stem.removeprefix(prefix)
            if inferred:
                return {**row, "session_date": inferred}
    return row


def load_existing_keys(path: Path, column: str) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    try:
        frame = pd.read_csv(path, usecols=[column])
    except Exception:
        return set()
    return set(frame[column].dropna().astype(str))


def load_daily_net(path: Path, session_date: str) -> float:
    if not path.exists() or path.stat().st_size == 0:
        return 0.0
    try:
        frame = pd.read_csv(path)
    except Exception:
        return 0.0
    if "session_date" not in frame.columns or "net_pnl" not in frame.columns:
        return 0.0
    scoped = frame[frame["session_date"].astype(str) == str(session_date)]
    return float(pd.to_numeric(scoped["net_pnl"], errors="coerce").fillna(0).sum())


def write_state(args: argparse.Namespace, paths: RuntimePaths, store: BarStore, engine: LocalPaperEngine) -> None:
    state = {
        "updated_at_utc": now_utc(),
        "session_date": args.session_date,
        "candidate_rows": int(len(engine.candidates)),
        "bars_seen": int(store.bar_count),
        "pending_orders": list(engine.pending_orders.values()),
        "open_positions": list(engine.open_positions.values()),
        "closed_trades_count": len(engine.closed_trades),
        "daily_net": round(engine.daily_net, 6),
        "equity": round(engine.equity, 6),
        "last_bar_by_code": store.last_bar_by_code,
    }
    paths.state_json.write_text(json.dumps(to_jsonable(state), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_summary(
    args: argparse.Namespace,
    paths: RuntimePaths,
    store: BarStore,
    engine: LocalPaperEngine,
    candidates: pd.DataFrame,
) -> dict[str, Any]:
    trades = read_csv_safe(paths.trade_csv)
    orders = read_csv_safe(paths.order_csv)
    live_signals = read_csv_safe(paths.signal_csv)
    calc_logs = read_jsonl_safe(paths.calc_jsonl)
    limitations = ["Local paper fills use 1m bars and configurable fill-through, not broker queue position."]
    if bool(args.enable_live_signals):
        limitations.append(
            "Live signal MVP is enabled for the current TQQQ snapback strategy; feature schema, fold thresholds, allowed universe, and soft-throttle thresholds are loaded from the deployment artifact when available."
        )
        limitations.append(
            "Historical replay uses same-day reference order-universe rows when available to reproduce the current selected-order layer; future live sessions without reference rows still require realtime feature-builder parity checks."
        )
        if bool(args.require_live_model_bundle):
            limitations.append("A compatible persisted live model bundle is required; startup refuses to fit models on the fly.")
        else:
            limitations.append(
                "Model objects may be trained at startup when no compatible persisted live model bundle is supplied."
            )
    else:
        limitations.insert(0, "Live signal generation is disabled; this run consumes a same-day candidate CSV.")
    if Path(args.candidate_orders).resolve() == DEFAULT_ORDER_SHEET.resolve() and candidates.empty:
        limitations.append("The current historical order sheet currently has no candidates for this session date.")
    if args.replay_bars_csv:
        limitations.append("This run used replayed bars for deterministic lifecycle testing instead of a live subscription loop.")
    summary = {
        "generated_at_utc": now_utc(),
        "script": str(Path(__file__).resolve()),
        "data_source": "Futu OpenD subscribe K_1M",
        "candidate_orders": str(args.candidate_orders),
        "live_deployment_artifact": str(args.live_deployment_artifact),
        "live_model_bundle": str(args.live_model_bundle),
        "require_live_model_bundle": bool(args.require_live_model_bundle),
        "replay_bars_csv": str(args.replay_bars_csv) if args.replay_bars_csv else "",
        "session_date": args.session_date,
        "codes": args.codes,
        "trade_code": args.trade_code,
        "quote_session": args.quote_session,
        "duration_seconds": int(args.duration_seconds),
        "candidate_rows": int(len(engine.candidates)),
        "initial_candidate_rows": int(len(candidates)),
        "live_signals_enabled": bool(args.enable_live_signals),
        "live_signal_rows": int(len(live_signals)),
        "calc_log_events": int(len(calc_logs)),
        "bars_seen": int(store.bar_count),
        "order_events": int(len(orders)),
        "closed_trades": int(len(trades)),
        "daily_net": round(engine.daily_net, 6),
        "open_positions": len(engine.open_positions),
        "pending_orders": len(engine.pending_orders),
        "paper_ready_scope": (
            "sub_data_source_plus_live_signal_mvp_plus_local_paper_lifecycle"
            if bool(args.enable_live_signals)
            else "sub_data_source_plus_local_paper_lifecycle"
        ),
        "known_limitations": limitations,
        "outputs": {
            "bars_csv": str(paths.bars_csv),
            "events_jsonl": str(paths.events_jsonl),
            "calc_jsonl": str(paths.calc_jsonl),
            "order_csv": str(paths.order_csv),
            "trade_csv": str(paths.trade_csv),
            "signal_csv": str(paths.signal_csv),
            "state_json": str(paths.state_json),
            "report_md": str(paths.report_md),
            "summary_json": str(paths.summary_json),
        },
    }
    paths.summary_json.write_text(json.dumps(to_jsonable(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(paths.report_md, summary)
    return summary


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# TQQQ Futu Sub Paper Trade",
        "",
        f"- generated_at_utc: `{summary['generated_at_utc']}`",
        f"- data_source: `{summary['data_source']}`",
        f"- session_date: `{summary['session_date']}`",
        f"- trade_code: `{summary['trade_code']}`",
        f"- quote_session: `{summary['quote_session']}`",
        f"- live_signals_enabled: `{summary['live_signals_enabled']}`",
        f"- live_model_bundle: `{summary.get('live_model_bundle', '')}`",
        f"- require_live_model_bundle: `{summary.get('require_live_model_bundle', '')}`",
        f"- live_signal_rows: `{summary['live_signal_rows']}`",
        f"- calc_log_events: `{summary['calc_log_events']}`",
        f"- candidate_rows: `{summary['candidate_rows']}`",
        f"- bars_seen: `{summary['bars_seen']}`",
        f"- order_events: `{summary['order_events']}`",
        f"- closed_trades: `{summary['closed_trades']}`",
        f"- daily_net: `{summary['daily_net']}`",
        "",
        "## Limitations",
        "",
    ]
    for item in summary["known_limitations"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Outputs", ""])
    for key, value in summary["outputs"].items():
        lines.append(f"- {key}: `{value}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    except Exception:
        return []
    return rows


def finite_float(value: Any, *, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def current_ny_date() -> str:
    return datetime.now(NY_TZ).date().isoformat()


def now_utc() -> str:
    return datetime.now(UTC).isoformat()


def parse_iso_utc(value: str) -> datetime:
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        return datetime.now(UTC)
    return ts.to_pydatetime()


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
