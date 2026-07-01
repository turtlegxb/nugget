# Nugget

Nugget is a local, paper-first intraday trading system focused on MNQ futures.
It starts small on purpose: one instrument, auditable data caches, explicit risk
math, and a baseline opening-range/VWAP plan that can be improved with real
session review.

This is research software, not investment advice and not an auto-trader.

## Scope

- MNQ-focused intraday scan and plan generation
- yfinance history for quick local use (`MNQ=F`)
- Schwab history support using the same environment variable names as `midas`
- Cached 5-minute candle payloads
- RTH opening range, VWAP, EMA, ATR context
- Contract sizing from account equity, risk percent, and MNQ dollar-per-point
- JSON plan export for journaling or dashboards
- Offline smoke tests

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Schwab configuration is intentionally compatible with `midas`:

```bash
SCHWAB_APP_KEY=...
SCHWAB_APP_SECRET=...
SCHWAB_TOKEN_PATH=tokens/schwab_token.json
```

## Commands

Use the shell wrapper during local work:

```bash
scripts/nugget_live.sh probe --refresh
scripts/nugget_live.sh scan --refresh
scripts/nugget_live.sh plan
scripts/nugget_live.sh fetch-training
scripts/nugget_live.sh build-composite
scripts/nugget_live.sh research --grid-mode refine
scripts/nugget_live.sh research --grid-mode event --min-all-trades 200 --target-win-rate 0.60 --target-avg-net-pnl 10
scripts/nugget_live.sh research --grid-mode event --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-payoff-ratio 1.0 --max-concurrent-positions 3
scripts/nugget_live.sh research --grid-mode event_bracket_rr --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3
scripts/nugget_live.sh research --grid-mode protective_momentum --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3 --max-daily-floating-loss 300
scripts/nugget_live.sh research --grid-mode barrier_composite --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3 --max-daily-floating-loss 300
scripts/nugget_live.sh research --grid-mode scalp --min-all-trades 500 --min-validation-trades 150 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-concurrent-positions 1 --max-daily-floating-loss 300
scripts/nugget_live.sh research --grid-mode scalp_refine --min-all-trades 200 --min-validation-trades 50 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-concurrent-positions 1 --max-daily-floating-loss 300
scripts/nugget_live.sh research --grid-mode scalp_event_refine --min-all-trades 100 --min-validation-trades 25 --target-win-rate 0.6001 --target-avg-net-pnl 2 --max-concurrent-positions 1 --max-daily-floating-loss 300
scripts/nugget_live.sh research --grid-mode scalp_micro --min-all-trades 300 --min-validation-trades 80 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-concurrent-positions 1 --max-daily-floating-loss 300
scripts/nugget_live.sh research --grid-mode scalp_fixed --min-all-trades 500 --min-validation-trades 150 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-concurrent-positions 1 --max-daily-floating-loss 300
scripts/nugget_live.sh research --grid-mode scalp_fixed_event --min-all-trades 300 --min-validation-trades 80 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-concurrent-positions 1 --max-daily-floating-loss 300
scripts/nugget_live.sh research --grid-mode scalp_orderflow --min-all-trades 300 --min-validation-trades 80 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-concurrent-positions 1 --max-daily-floating-loss 300
PYTHONPATH=src .venv/bin/python scripts/mine_scalp_reversal_features.py --out-dir data/research/scalp_feature_miner_wr60 --min-all-trades 300 --min-validation-trades 80 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-daily-floating-loss 300 --top-reeval 250
PYTHONPATH=src .venv/bin/python scripts/mine_scalp_motifs.py --out-dir data/research/scalp_motif_miner_wr60 --reuse-events --reuse-raw --min-all-trades 300 --min-validation-trades 80 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-daily-floating-loss 300 --top-reeval 80
PYTHONPATH=src .venv/bin/python scripts/mine_vwap_bounce_brackets.py --out-dir data/research/scalp_vwap_bracket_wr60 --min-all-trades 300 --min-validation-trades 80 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-daily-floating-loss 300
PYTHONPATH=src .venv/bin/python scripts/mine_strict_scalp_brackets.py --out-dir data/research/scalp_strict_bracket_wr60 --top-base 250 --min-all-trades 300 --min-validation-trades 80 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-daily-floating-loss 300 --max-stop-points 32 --max-hold-minutes 5 --min-target-stop-ratio 0.5
PYTHONPATH=src .venv/bin/python scripts/stress_scalp_execution.py --out-dir data/research/scalp_execution_stress
PYTHONPATH=src .venv/bin/python scripts/rerank_execution_robust_scalps.py --out-dir data/research/scalp_execution_robust --candidate-filter all --max-candidates 0 --slippage-ticks-per-side 1 --max-daily-floating-loss 300
PYTHONPATH=src .venv/bin/python scripts/mine_scalp_idea_lab.py --out-dir data/research/scalp_idea_lab_causal --top-base 220 --min-raw-signals 40 --min-all-trades 300 --min-validation-trades 80 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-daily-floating-loss 300 --max-stop-points 32 --max-hold-minutes 8 --slippage-ticks-per-side 1
PYTHONPATH=src .venv/bin/python scripts/stress_scalp_idea_candidate.py --out-dir data/research/scalp_idea_execution_stress --max-daily-floating-loss 300
PYTHONPATH=src .venv/bin/python scripts/rerank_scalp_idea_robustness.py --signals data/research/scalp_idea_lab_causal/mnq_scalp_idea_signals.csv --candidates data/research/scalp_idea_lab_causal/mnq_scalp_idea_candidates.csv --out-dir data/research/scalp_idea_robustness_causal --max-candidates 600 --per-motif 60 --max-daily-floating-loss 300
PYTHONPATH=src .venv/bin/python scripts/mine_scalp_idea_lab.py --out-dir data/research/scalp_idea_lab_broad_causal --top-base 360 --min-raw-signals 30 --min-all-trades 250 --min-validation-trades 60 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-daily-floating-loss 300 --max-stop-points 32 --max-hold-minutes 8 --slippage-ticks-per-side 1
PYTHONPATH=src .venv/bin/python scripts/rerank_scalp_idea_robustness.py --signals data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_signals.csv --candidates data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_candidates.csv --out-dir data/research/scalp_idea_robustness_broad_causal --max-candidates 700 --per-motif 70 --min-all-trades 250 --min-validation-trades 60 --target-win-rate 0.60 --target-avg-net-pnl 0 --max-daily-floating-loss 300
PYTHONPATH=src .venv/bin/python scripts/rerank_scalp_idea_robustness.py --signals data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_signals.csv --candidates data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_candidates.csv --out-dir data/research/scalp_idea_robustness_broad_causal_robust_first --selection-mode robust_first --max-candidates 3000 --per-motif 180 --min-all-trades 250 --min-validation-trades 60 --target-win-rate 0.60 --review-min-win-rate 0.52 --target-avg-net-pnl 0 --max-daily-floating-loss 300
PYTHONPATH=src .venv/bin/python scripts/refine_liquidity_sweep_scalp.py --out-dir data/research/scalp_liquidity_sweep_refine_or120_stop32_depth2 --min-opening-range 120 --max-stop-points 32 --max-filter-depth 2 --min-all-trades 180 --min-validation-trades 50 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-daily-floating-loss 300
PYTHONPATH=src .venv/bin/python scripts/evaluate_trade_management_overlays.py --trades data/research/scalp_liquidity_sweep_refine_or120_stop32_depth2/mnq_liquidity_sweep_refine_top_trades.csv --out-dir data/research/scalp_liquidity_sweep_refine_or120_stop32_depth2 --label mnq_stop32
PYTHONPATH=src .venv/bin/python scripts/refine_liquidity_sweep_scalp.py --out-dir data/research/scalp_liquidity_sweep_refine_or120_stop32_daily65_max2_depth1 --min-opening-range 120 --max-stop-points 32 --max-filter-depth 1 --min-all-trades 140 --min-validation-trades 40 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/rerank_scalp_idea_robustness.py --signals data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_signals.csv --candidates data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_candidates.csv --out-dir data/research/scalp_idea_robustness_broad_causal_pathctl_max2_daily65 --selection-mode robust_first --max-candidates 600 --per-motif 60 --min-all-trades 140 --min-validation-trades 40 --target-win-rate 0.60 --review-min-win-rate 0.52 --target-avg-net-pnl 0 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/stress_scalp_idea_candidate.py --signals data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_signals.csv --candidates data/research/scalp_idea_robustness_broad_causal_pathctl_max2_daily65/mnq_scalp_idea_robustness_candidates.csv --filter-key 'ema_pullback_continuation|long|touch0_trend16|0|0.0|or120|all|575|920|target=32.0|stop=32.0|hold=3' --out-dir data/research/scalp_idea_ema_pullback_or120_pathctl_daily65 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_universal_scalp_features.py --out-dir data/research/scalp_universal_feature_miner_depth1_daily65 --max-filter-depth 1 --min-signals 220 --min-all-trades 120 --min-validation-trades 35 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_universal_scalp_features.py --out-dir data/research/scalp_universal_failed_extreme_revert_depth2_hold3_stop24_daily65_max4 --max-filter-depth 2 --require-filter-category session_sweep --min-signals 80 --min-all-trades 100 --min-validation-trades 25 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 24 --max-hold-minutes 3 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 4
PYTHONPATH=src .venv/bin/python scripts/mine_universal_scalp_features.py --out-dir data/research/scalp_universal_failed_extreme_confirm1_depth3_hold3_stop24_daily65_max4 --confirmation-bars 1 --max-filter-depth 3 --require-filter-category session_sweep --require-filter-name-contains confirm --min-signals 60 --min-all-trades 80 --min-validation-trades 20 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 24 --max-hold-minutes 3 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 4
PYTHONPATH=src .venv/bin/python scripts/mine_prior_level_sweep_scalp.py --out-dir data/research/scalp_prior_level_sweep_base_daily65 --max-filter-depth 0 --limit-base-groups 40 --min-signals 120 --min-all-trades 120 --min-validation-trades 35 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_prior_level_sweep_scalp.py --out-dir data/research/scalp_prior_level_breakdown_short_prevlow12_depth1_daily65 --motif prior_rth_breakout_impulse --side short --variant prevlow_buf12_body0 --max-filter-depth 1 --min-signals 120 --min-all-trades 120 --min-validation-trades 35 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_prior_level_sweep_scalp.py --out-dir data/research/scalp_prior_level_breakdown_short_prevlow12_depth2_daily65 --motif prior_rth_breakout_impulse --side short --variant prevlow_buf12_body0 --max-filter-depth 2 --min-signals 80 --min-all-trades 70 --min-validation-trades 20 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/evaluate_intratrade_scalp_overlays.py --trades data/research/scalp_prior_level_breakdown_short_prevlow12_depth2_daily65/mnq_prior_level_sweep_top_trades.csv --candles data/training/mnq_1m_730d_composite.csv --out-dir data/research/scalp_prior_level_breakdown_short_prevlow12_depth2_daily65 --label mnq_prior_low_breakdown_priorrange160_sessionmomo40_24_32_3 --scenario full_conservative
PYTHONPATH=src .venv/bin/python scripts/mine_opening_micro_scalp.py --out-dir data/research/scalp_opening_micro_seed_breakout_base_daily65 --reuse-signals --motif opening_micro_seed_breakout --max-filter-depth 0 --limit-base-groups 30 --min-signals 120 --min-all-trades 120 --min-validation-trades 35 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_opening_micro_scalp.py --out-dir data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65 --reuse-signals --motif opening_micro_seed_breakout --side short --variant seed20_drive32_body0 --max-filter-depth 1 --min-signals 120 --min-all-trades 100 --min-validation-trades 30 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_opening_micro_scalp.py --out-dir data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_context_depth2_daily65 --reuse-signals --filter-suite context --motif opening_micro_seed_breakout --side short --variant seed20_drive32_body0 --max-filter-depth 2 --min-signals 80 --min-all-trades 80 --min-validation-trades 20 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_opening_micro_scalp.py --out-dir data/research/scalp_opening_micro_mid_reclaim_base_daily65 --reuse-signals --motif opening_micro_mid_reclaim --max-filter-depth 0 --limit-base-groups 30 --min-signals 120 --min-all-trades 120 --min-validation-trades 35 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_limit_order_scalp.py --out-dir data/research/scalp_limit_order_compact_daily65 --top-bases 160 --min-signals 100 --min-all-trades 80 --min-validation-trades 25 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/mine_limit_order_scalp.py --out-dir data/research/scalp_limit_order_trend_compact_daily65 --reuse-orders --motif-filter trend_pullback_limit --top-bases 120 --min-signals 100 --min-all-trades 80 --min-validation-trades 25 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/refine_limit_order_context.py --out-dir data/research/scalp_limit_order_snapback_context_min100_daily65 --orders data/research/scalp_limit_order_compact_daily65/mnq_limit_order_signals.csv --base-key 'snapback_limit|short|lb5_move24_wick8_off2_timeout2' --window-name late --entry-start-minute 780 --entry-cutoff-minute 920 --max-filter-depth 2 --min-signals 100 --min-all-trades 100 --min-validation-trades 35 --target-win-rate 0.60 --review-min-win-rate 0.52 --max-stop-points 32 --max-hold-minutes 5 --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/audit_limit_order_context_stability.py --signals data/research/scalp_limit_order_snapback_context_min100_daily65/mnq_limit_order_context_signals.csv --candidates data/research/scalp_limit_order_snapback_context_min100_daily65/mnq_limit_order_context_candidates.csv --out-dir data/research/scalp_limit_order_snapback_context_min100_daily65 --max-candidates 50 --min-trades 100
PYTHONPATH=src .venv/bin/python scripts/export_opening_micro_trades.py --candidates data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65/mnq_opening_micro_candidates.csv --signals data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65/mnq_opening_micro_signals.csv --filter-key 'opening_micro_scalp|opening_micro_seed_breakout|short|seed20_drive32_body0|seed_range80|target=32.0|stop=32.0|hold=5' --out data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65/mnq_seed_breakout_seedrange80_32_32_5_trades.csv --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/export_opening_micro_trades.py --candidates data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_context_depth2_daily65/mnq_opening_micro_candidates.csv --signals data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_context_depth2_daily65/mnq_opening_micro_signals.csv --filter-key 'opening_micro_scalp|opening_micro_seed_breakout|short|seed20_drive32_body0|ctx_seed_range80+prior_range200|target=32.0|stop=32.0|hold=5' --out data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_context_depth2_daily65/mnq_seed_breakout_seedrange80_priorrange200_32_32_5_trades.csv --max-daily-floating-loss 300 --realized-daily-loss-limit 65 --max-trades-per-day 2
PYTHONPATH=src .venv/bin/python scripts/evaluate_intratrade_scalp_overlays.py --trades data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_context_depth2_daily65/mnq_seed_breakout_seedrange80_priorrange200_32_32_5_trades.csv --candles data/training/mnq_1m_730d_composite.csv --out-dir data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_context_depth2_daily65 --label mnq_seed_breakout_seedrange80_priorrange200_32_32_5 --scenario full_conservative
PYTHONPATH=src .venv/bin/python scripts/generate_recent_daily_pnl_chart.py data/research/scalp_limit_order_compact_daily65/mnq_limit_order_top_trades.csv data/training/mnq_1m_730d_composite.csv data/research/scalp_limit_order_compact_daily65/mnq_limit_snapback_top_full_conservative_recent_30d_daily_pnl.svg --output-csv data/research/scalp_limit_order_compact_daily65/mnq_limit_snapback_top_full_conservative_recent_30d_daily_pnl.csv --title 'MNQ Limit Snapback Short 24/32/5 Full Conservative Recent 30d PnL' --scenario full_conservative
PYTHONPATH=src .venv/bin/python scripts/generate_recent_trade_review.py data/research/scalp_limit_order_compact_daily65/mnq_limit_order_top_trades.csv data/training/mnq_1m_730d_composite.csv data/research/scalp_limit_order_compact_daily65/mnq_limit_snapback_top_full_conservative_recent_30d_trade_review.html --scenario full_conservative --description 'Limit-order scalp: late-session short snapback after 5-bar +24pt exhaustion with >=8pt upper wick; sell limit at close+2 within 2 bars; target 24, stop 32, hold <=5m; full-conservative queue/no-same-bar/stop-gap replay.'
PYTHONPATH=src .venv/bin/python scripts/summarize_scalp_frontier.py --out-dir data/research/scalp_frontier
scripts/nugget_live.sh research --grid-mode theory --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3
scripts/nugget_live.sh research --grid-mode theory_vwap --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3
scripts/nugget_live.sh research --grid-mode event_bracket --min-all-trades 200 --target-win-rate 0.80 --target-avg-net-pnl 10 --max-concurrent-positions 3
```

Or call the module directly:

```bash
PYTHONPATH=src python3 -m nugget.cli scan --refresh
```

Run offline smoke tests:

```bash
PYTHONPATH=src python3 scripts/smoke_tests.py
```

Fetch MNQ 1-minute training data for the trailing 730 days:

```bash
scripts/nugget_live.sh fetch-training --days 730 --chunk-days 7
```

This uses Schwab and writes:

```text
data/training/mnq_1m_730d.csv
data/training/mnq_1m_730d_manifest.json
```

Each Schwab request chunk is cached under `data/cache/schwab_training_chunks/`,
so an interrupted run can resume without re-requesting completed chunks.

Schwab may return fewer than the requested 730 days for 1-minute futures data.
When that happens, the manifest uses `status: limited` and records
`chunks_empty`, `first_nonempty_chunk`, and `last_nonempty_chunk`.

If Schwab returns `invalid_grant` or says the refresh token is invalid, regenerate
`SCHWAB_TOKEN_PATH` with the local `schwab-generate-token.py` helper from the
virtualenv, then rerun the same command.

Build the best currently available composite dataset:

```bash
scripts/nugget_live.sh fetch-polygon-gap
scripts/nugget_live.sh build-composite
```

This writes:

```text
data/training/mnq_1m_730d_composite.csv
data/training/mnq_1m_730d_composite_sources.csv
data/training/mnq_1m_730d_composite_manifest.json
```

The current composite uses:

- local `~/Downloads/Dataset_NQ_1min_2022_2025.csv` as an NQ price proxy for MNQ
- Polygon/Massive futures `MNQH6` / `MNQM6` bars for the previously missing gap
- direct Schwab `/MNQ` 1-minute bars for the recent segment

The source map keeps per-row provenance. If a paid futures provider is added
later, rebuild the same composite with that source and keep the Schwab rows as
the direct-MNQ override for overlapping timestamps.

Current composite snapshot:

- bars: `706948`
- source counts: `local_nq_1m_proxy=519154`, `polygon_mnq_1m=147796`, `schwab_mnq_1m=39998`
- coverage: `2024-06-25T09:31:00+0000` to `2026-06-25T09:30:00+0000`
- known uncovered ranges: none

Run the current strategy research grid:

```bash
scripts/nugget_live.sh research --grid-mode refine --min-validation-trades 40 --target-win-rate 0.60
```

The research pass assumes no slippage, `$2.65` commission per side, and one MNQ
contract. It writes:

```text
data/research/mnq_strategy_search_summary.json
data/research/mnq_strategy_all_results.csv
data/research/mnq_strategy_candidates.csv
```

The current simple OR/VWAP grids did not produce a strict candidate that has
60%+ validation win rate and positive net expectancy in train, validation, and
full sample after commission. The best family to keep researching is the short
opening-range failed-break setup.

An overlapping fixed-horizon event grid can be run with:

```bash
scripts/nugget_live.sh research --grid-mode event --min-all-trades 200 --target-win-rate 0.60 --target-avg-net-pnl 10 --out-dir data/research/event_goal
```

This mode allows pyramiding/overlapping independent signals. The current best
event candidate is a long momentum rule from 12:00-14:00 ET: if the last 5
minutes moved up at least 80 points, enter long on the next 1-minute open and
hold for 60 minutes. On the current composite sample it has 239 trades, 71.97%
win rate, and `$225.72` average net PnL per trade after `$5.30` round-trip
commission.

Rerun the same event search with a maximum of three concurrent positions:

```bash
scripts/nugget_live.sh research --grid-mode event --min-all-trades 200 --target-win-rate 0.60 --target-avg-net-pnl 10 --max-concurrent-positions 3 --out-dir data/research/event_goal_cap3
```

The current best capped candidate holds at most 3 simultaneous positions, has
205 trades, 60.98% win rate, and `$90.04` average net PnL per trade.

Rerun the capped event search with an explicit average win/loss payoff ratio
constraint. This is an aggregate realized-PnL statistic, not a planned
single-trade risk/reward rule:

```bash
scripts/nugget_live.sh research --grid-mode event --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-payoff-ratio 1.0 --max-concurrent-positions 3 --out-dir data/research/event_cap3_wr_gt60_payoff_gt1
```

The current best candidate under those constraints is the same long fixed-horizon
momentum family: 205 trades, 60.98% win rate, `$90.04` average net PnL, and a
1.6261 payoff ratio using `avg_win_net_pnl / abs(avg_loss_net_pnl)`.

To require every trade to have planned single-trade risk/reward above 1.0, use
`--target-single-trade-rr`. This requires explicit stop/target bracket strategies
and excludes fixed-horizon trades:

```bash
scripts/nugget_live.sh research --grid-mode event_bracket_rr --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3 --out-dir data/research/event_bracket_rr_cap3_wr_gt60
scripts/nugget_live.sh research --grid-mode protective_momentum --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3 --max-daily-floating-loss 300 --out-dir data/research/protective_momentum_float300_rr_cap3_wr_gt60
scripts/nugget_live.sh research --grid-mode barrier_composite --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3 --max-daily-floating-loss 300 --out-dir data/research/barrier_composite_float300_cap3_wr_gt60
scripts/nugget_live.sh research --grid-mode multi --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3 --out-dir data/research/multi_rr_cap3_wr_gt60
scripts/nugget_live.sh research --grid-mode theory --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3 --out-dir data/research/theory_rr_cap3_wr_gt60
scripts/nugget_live.sh research --grid-mode theory_vwap --min-all-trades 200 --target-win-rate 0.6001 --target-avg-net-pnl 10 --target-single-trade-rr 1.0 --max-concurrent-positions 3 --out-dir data/research/theory_vwap_rr_cap3_wr_gt60
```

The ordinary bracket and popular-theory RR > 1.0 searches did not find a strict
candidate. The popular-theory extension tested liquidity sweep reversal,
EMA/VWAP trend pullback, and VWAP mean reversion. Across 32,400 theory
combinations, the best full-sample win rate inside the RR+200-trade base was
53.05%, and the best average net PnL was `$7.63` per trade. See
`data/research/single_trade_rr_gt1_research_report.md` and
`data/research/theory_rr_cap3_wr_gt60/mnq_theory_rr_report.md`.

Without a daily floating-loss cap, `protective_momentum` found strict candidates
by combining the earlier fixed-horizon midday momentum edge with a wide
protective stop/target bracket. After adding a `$300` max daily floating-loss
stop, the same grid no longer has a strict candidate: the best trade-count rows
fall below 200 trades, and broader exploratory grids recover trade count only by
dropping full-sample win rate into the mid-50% range. See
`data/research/protective_momentum_rr_cap3_wr_gt60/mnq_protective_momentum_report.md`
for the uncapped historical candidate and
`data/research/protective_momentum_float300_rr_cap3_wr_gt60/mnq_float300_report.md`
for the capped result.

The first strict candidate under the `$300` cap is `barrier_composite`, a
two-branch long momentum strategy with a global daily floating-loss barrier. It
produced 233 full-sample trades, 62.66% win rate, `$52.30` average net PnL, min
planned RR 1.25, and actual max concurrent positions of 3. See
`data/research/barrier_composite_float300_cap3_wr_gt60/mnq_barrier_composite_report.md`.

The first scalp pass deliberately moved away from wide-stop momentum. It tested
short-hold momentum, rolling failed-break, VWAP mean reversion, EMA pullback,
and 5/15-minute opening-range scalp families with single-position exposure and
a `$300` daily cap. The seed grid found no strict 500+ trade candidate. A
focused `scalp_refine` pass found two full-sample candidates, but both failed
validation and stability audit. See
`data/research/scalp_refine_cap300_single_wr60/mnq_scalp_research_report.md`.

The broader scalp expansion tested event-conditioned failed breaks,
range-compression breakouts, VWAP reclaim scalps, and fixed-horizon 1-10 minute
momentum/reversal exits. Before adding bracket exits, no candidate satisfied
60%+ win rate, positive net expectancy after commission, and enough trade
frequency. The best fixed-horizon direction was a long reversal after an abrupt
1-2 minute selloff, especially between 10:00-14:00 ET, but at 300+ trades its
win rate topped out near 57%.
Adding volume, wick, and VWAP excursion filters improves selectivity but still
tops out at 56.17% win rate for 300+ trades. A feature miner over 468,374
micro-reversal events improves the best 300+ trade row to 57.37%, but still has
0 path-evaluated passes under the 60% target. A broader motif miner added
sweep reclaim, VWAP bounce, opening-range edge failure, drive-pullback
continuation, and high-volume micro continuation. Its best 300+ row is an
afternoon VWAP bounce with 30-minute opening range at least 80 points, fixed
5-minute exit, and both long and short entries: 307 trades, 54.72% full-sample
win rate, 58.91% validation win rate, `$7.70` average net/trade, and positive
expectancy after commission. It is worth reviewing but is not a target pass,
and recent PnL is concentrated in two large positive days. A VWAP-bounce
bracket-exit pass then tested target/stop/max-hold exits. It found 39 formal
60%+ passes. The highest-hit-rate rows mostly manufacture hit rate with tiny
targets and 64-point stops, so the current recommended review candidate is the
more balanced long-only afternoon VWAP bounce after an 80+ point opening range:
target 32 points, stop 64 points, max hold 15 minutes, 318 trades, 62.58%
full-sample win rate, 66.10% validation win rate, and `$7.44` average net/trade.
A stricter bounded-stop pass then reused the broader motif library with stop
<= 32 points and max hold <= 5 minutes. It found a cleaner but very thin
long-only afternoon VWAP bounce: target 20 points, stop 32 points, max hold
5 minutes, 395 trades, 60.51% full-sample win rate, 64.23% validation win rate,
and `$1.05` average net/trade. A fixed one-tick/side cost proxy leaves only
`$0.05` average net/trade, and a repriced execution stress with one tick per
side breaks the formal pass: 59.24% win rate and `-$0.08` average net/trade.
A unified frontier audit over 171,414 scalp rows now separates two facts. The
old strict VWAP bounded-stop branch still fails repriced execution stress: a
full one-tick/side rerank over all 56,000 strict bounded-stop candidates found
0 formal passes. Among 50,639 stressed 300+ rows, 1,840 kept 60%+ win rate but
all had negative average PnL; 22 had positive average PnL but none had 60%+
win rate.

Opening the search space beyond VWAP changed the frontier, but it did not yet
produce a deployable scalp. The causal scalp idea lab tests failed micro
breakouts, compression breakouts, opening-drive pullbacks, opening-range
breakouts/retests, VWAP reject/reclaim, EMA pullbacks, liquidity sweeps,
inside-bar breakouts, micro momentum bursts, exhaustion snapbacks, and two-bar
reversals directly under repriced one-tick/side execution stress. With 220
selected base filters and 61,600 bracket combinations, the causal pass found
only 2 formal stress passes. Both were the same late-session
`exhaustion_snapback` short filtered by VWAP. The best row has 312 trades,
61.22% one-tick stressed win rate, `$1.16` stressed average net/trade, 118
validation trades at 66.10%, and recent 30-day net `$368.70`.

The robustness rerank removes that setup from deployment consideration. Across
600 causal idea-lab rows there were 0 formal robust passes, 0 review robust
passes, and 0 delay-resilient passes. The late exhaustion row fails without
same-bar exits, fails at two ticks/side, fails one-bar-delay plus one tick, and
fails the full conservative replay.

A later broad causal search starts the signal loop at the real post-open scalp
window and adds opening-drive pullbacks, OR breakout impulse, VWAP reclaim,
liquidity-sweep reclaim, inside-bar breakout, and micro momentum burst. It
generated 1,441,991 signals and tested 100,800 bracket combinations. The only
formal one-tick passes were still the late exhaustion rows. The most useful new
near miss is a post-open long liquidity-sweep / failed-break cluster after a
large opening range, especially
`liquidity_sweep_reclaim|long|lb10_buf4_wick8|10|4.0|or120|post_open|575|630|target=32.0|stop=32.0|hold=3`.
It is more robust in average PnL than the late exhaustion short, but it is not a
60% system: one tick is 300 trades, 53.00% win, `$1.75` average net/trade; two
ticks is 51.67% and `$0.02`; full conservative is 52.70% and `-$1.52`.

A robustness-first rerank over 2,880 selected broad-causal candidates still
found 0 formal robust passes at the original 60% target. It found 1 lower-bar
52% review pass, but that row is again late `exhaustion_snapback` and fails
one-bar delayed entry. The useful manufacturing lead remains the OR120
liquidity-sweep row above: it is the only robust-first candidate with positive
minimum core average PnL and positive core validation expectancy, but it remains
a lower-win research substrate rather than a deployable 60% scalp.

A dedicated refinement of that liquidity-sweep family now tests only
signal-time subfilters. With stop capped at 32 points, the best configured
gate row is
`liquidity_sweep_reclaim|long|lb10_buf4_wick8|10|4.0|or120|575|630|session_down40|target=24.0|stop=32.0|hold=3`.
It has about 190 trades across the stressed scenarios, holds around 1-2
minutes, and keeps positive average PnL under one-tick, no-same-bar, two-tick,
and one-bar-delay tests. The full-conservative case is barely positive
(`$0.26`/trade) and 59.49% win, so this is a promising research lead, not a
finished system. Allowing a 40-point stop and requiring 220+ trades leaves two
configured robust passes, led by the simpler `or140|target=28|stop=40|hold=8`
row; it is sturdier under full-conservative replay but has a wider risk radius.
Recent 30-day K-line review decks were generated for both branches. The key
warning is that the stop-32 one-tick recent result has 9 same-bar exits out of
12 trades; the full-conservative page is the more relevant review artifact.
Trade-management overlays now test simple causal discipline rules on the
scenario trade stream. For stop32 full-conservative, `daily_loss_65` improves
the replay from 195 trades, 59.49% win, `$0.26` average net/trade, `$51.20`
total to 164 trades, 61.59% win, `$3.33` average net/trade, `$546.30` total,
with validation net rising from `$100.30` to `$259.10` and recent 30d net
rising from `$104.40` to `$174.20`. For stop40 full-conservative, the same
overlays improve all-sample and validation expectancy but reduce recent 30d PnL
because the recent path already benefits from same-day follow-on winners.
Putting the stop32 path controls into the search itself, using max 2 trades/day
and a `$65` realized daily loss stop, moves the best depth-1 row to
`session_down40|target=28|stop=32|hold=5`: full-conservative replay is 146
trades, 60.27% win, `$3.50` average net/trade; validation is 50 trades, 68.00%
win, `$8.93` average net/trade; recent 30d is 10 trades and `$139.50`.
That is a better-shaped research candidate, but still too thin to deploy.
A cross-motif rerank with the same path controls over 600 broad-causal
candidates found 1 nominal formal robust pass, 23 review robust passes, 0
delay-resilient formal passes, 0 full-conservative formal passes, and only 2
non-daybias rows with positive full-conservative all/validation/recent PnL. The
best alternate-family probe is an EMA pullback OR120 row with
full-conservative 281 trades, 54.09% win, `$0.59` average net/trade, validation
`$5.11` average net/trade, and recent 30d `$54.20`; it fails two-tick replay.
So path control generalizes as risk management, not yet as a new deployable
alpha family.

The prior-low breakdown branch now has the same path question tested both ways.
A conditional intratrade replay of `timecut_2m_plus4` improves the emitted
full-conservative stream from 145 trades, 63.45% win, `$6.05` average net/trade,
`$877.00` total, 16/23 positive months, and `-$366.60` monthly max drawdown to
145 trades, 59.31% win, `$7.00` average, `$1,015.00` total, 17/23 positive
months, and `-$345.80` monthly max drawdown. But when the same rule is put back
inside the signal-level replay, the row is 147 trades, 60.54% win, `$5.13`
average, `$753.90` total, 17/23 positive months, and `-$306.80` monthly max
drawdown. So the 2-minute no-follow-through exit is a risk-shaping variant, not
a stronger prior-low strategy. Comparison:
`data/research/scalp_frontier/mnq_prior_low_timecut_path_comparison.md`.

A universal all-minute causal feature miner then tested every eligible
1-minute bar as a potential next-bar entry, with filters for time, opening
range, session move, prior moves, VWAP/EMA position, wick/body shape, close
location, and volume ratio. With max 2 trades/day and a `$65` realized daily
loss stop, it scanned 349,742 signals and 7,280 candidates. It found 0 formal
passes, 0 review passes, 0 delay-resilient passes, 0 full-conservative positive
rows, and 0 all-scenario positive rows. That is useful negative evidence:
generic 1-minute feature thresholds are not hiding a simple scalp in the
current sample.

The universal miner now also has explicit intraday-extreme microstructure
features: near prior session extreme, fresh intraday extreme breakout, and
failed intraday extreme sweep/reclaim. A focused failed-extreme-reversal branch
keeps only `session_sweep` filters, caps stops at 24 points, holds at most 3
minutes, allows max 4 trades/day, and stops the day after `$65` realized loss.
It scanned 349,742 signals, 164 filter sets, and 7,326 candidates. It found 0
formal robust passes, 0 delay-resilient passes, and 0 all-scenario positive
rows, but did find 34 rows where full-conservative all/validation/recent replay
stayed positive. The top row is
`long+failed_extreme_revert8+body_ge8|target=32|stop=24|hold=3`: full
conservative has 259 trades, 53.67% win, `$1.52` average net/trade, validation
68 trades at 57.35% and `$9.10` average net/trade, and recent 30d 22 trades
for `$379.40`. This is better scalp-shaped than the sparse prior-low branch,
but it is below the 60% target and non-delayed one/two-tick scenarios are
negative. Treat it as a research substrate for delayed-confirmation and
time-cut exits, not as a strategy.

The explicit delayed-confirmation replay did not rescue this branch. Using
`--confirmation-bars 1` and requiring confirm filters scanned 36,234 candidates
in `data/research/scalp_universal_failed_extreme_confirm1_depth3_hold3_stop24_daily65_max4/`.
It found 0 formal robust passes, 0 delay-resilient passes, 0 full-conservative
formal passes, and 44 full-conservative-positive rows. The top row was
`long+midday+failed_extreme_revert8+confirm_momo4|target=32|stop=24|hold=2`:
full-conservative 63 trades, 53.97% win, `$3.50` average net/trade, validation
20 trades at 70.00%, and recent 5 trades for `$128.00`. But one-tick,
no-same-bar, and two-tick all-sample averages were still negative. Waiting one
confirming bar therefore looks like another path dependency, not a solved
entry.

A separate prior-session level branch now tests previous RTH high/low
sweep-reclaim, previous RTH high/low breakout impulse, and previous close
reclaim/fade. The base-only run over 44,772 signals and 4,160 candidates found
0 formal/review/delay/full-conservative passes. A focused depth-1 run on short
breakdown through the prior RTH low found a new positive-expectancy research
lead:
`prior_rth_breakout_impulse|short|prevlow_buf12_body0|session_momo40|target=32|stop=32|hold=3`.
It is positive across one-tick, no-same-bar, two-tick, one-bar-delay, and
full-conservative average PnL, with full-conservative 175 trades, 57.71% win,
`$5.93` average net/trade, validation 36 trades at 58.33%, and recent 30d
`$30.90`. It is structurally interesting, but still not a 60% deployable
strategy.

An opening micro branch now tests opening seed impulse structures: pullback
continuation, seed midpoint reclaim, failed seed impulse, and seed breakout.
The failed-impulse fade and midpoint-reclaim base runs are negative: failed
impulse had 0 full-conservative positive rows across 3,120 candidates, and
midpoint reclaim had 0 full-conservative positive rows across 3,120 candidates.
That conclusion is now more precise: the naked failed-impulse signal is dead,
but a focused context pass on opening failed-impulse long `seed20_drive32_buf0`
found a thin mean-reversion lead. With volume ratio >= 1.20 and prior RTH range
>= 200, the 24/32/5 full-conservative row has 89 trades, 65.17% win, `$5.99`
average net/trade, `$532.80` total, 13/23 positive months, and recent 30d
`$141.20`. The formal `first60+vol120|32/32/2` row is stronger per trade but
only 63 trades. Treat this as a separate research lead, not a replacement for
seed-breakout. Comparison:
`data/research/scalp_frontier/mnq_opening_failed_impulse_context_comparison.md`.
A symmetric focused pass on failed-impulse short `seed20_drive32_buf0` rejects
the short side: 18,512 candidates produced 0 formal/review/delay-resilient
passes, 0 all-scenario positive rows, and only 8 full-conservative-positive
rows. The top full-conservative row has just 50 trades, 48.00% win, `$0.88`
average net/trade, 8/17 positive months, and negative one/two-tick all-sample
averages. Keep failed-impulse as a long-only opening mean-reversion lead unless
new data changes this.
The useful new lead is a post-open short seed breakout after a 20-minute
opening seed move lower. The focused depth-1 run on
`opening_micro_seed_breakout|short|seed20_drive32_body0` found 17
full-conservative formal passes and 29 all-scenario positive rows.

A separate pullback-continuation coarse probe tested the same opening seed
family but waited for a shallow retest instead of chasing the seed breakout.
The long `seed20_drive20_pull8` branch is rejected: 6,136 tested candidates,
0 full-conservative positive rows, and 0 all-scenario positive rows. The short
branches show behavior but not a deployable 60% scalp. `seed20_drive20_pull8`
had 15 all-scenario positive rows but no formal/review/delay passes; the best
thick row won only 52.16% full-conservative across 255 trades. The stronger
`seed20_drive32_pull8` short variant had 12 all-scenario positive rows and one
review pass, but no formal pass. Its top row
`ctx_after_seed15+gap_momo50|target=32|stop=32|hold=5` had only 66
full-conservative trades, 57.58% win, and `$5.37` average net/trade. Treat
opening pullback continuation as a sparse short-side clue, not the next system.

The best balanced review candidate is:

`opening_micro_seed_breakout|short|seed20_drive32_body0|seed_range80|target=32|stop=32|hold=5`

- Full conservative: 166 trades, 63.25% win, `$7.72` average net/trade
- Full conservative validation: 45 trades, 66.67% win, `$11.84` average net/trade
- Recent 30d full conservative: 7 trades, `$23.40`
- Two-tick replay: 164 trades, 55.49% win, `$3.37` average net/trade

This is a better scalp research substrate than the midpoint/failure branches,
but it is not yet a finished strategy. Its recent 30d sample is thin, and the
two-tick/one-tick win rates are below the original 60% target even though
average PnL remains positive. Review artifacts are in
`data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65/`,
including the full-conservative recent daily PnL SVG and K-line review HTML.

Adding context filters around the same setup improves the manufacturing
profile. The best balanced context candidate adds prior RTH range >= 200:

`opening_micro_seed_breakout|short|seed20_drive32_body0|ctx_seed_range80+prior_range200|target=32|stop=32|hold=5`

- Full conservative: 137 trades, 64.96% win, `$9.32` average net/trade
- Full conservative validation: 45 trades, 66.67% win, `$11.84` average net/trade
- Recent 30d full conservative: 7 trades, `$23.40`
- One tick: 137 trades, 59.85% win, `$6.80` average net/trade
- Two tick: 137 trades, 59.12% win, `$6.17` average net/trade

This is a cleaner research candidate than the uncontextualized seed-range row,
but it is still too thin for deployment and still relies on a seven-trade
recent window. Context artifacts are in
`data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_context_depth2_daily65/`.
See
`data/research/scalp_liquidity_sweep_refine_or120_stop32_depth2/mnq_liquidity_sweep_refine_report.md`
and
`data/research/scalp_liquidity_sweep_refine_or120_stop40_depth2_min220/mnq_liquidity_sweep_refine_report.md`.
Overlay details are in
`data/research/scalp_liquidity_sweep_refine_or120_stop32_depth2/mnq_stop32_trade_management_overlay_report.md`
and
`data/research/scalp_liquidity_sweep_refine_or120_stop40_depth2_min220/mnq_stop40_trade_management_overlay_report.md`.
The first-class path-control branch is in
`data/research/scalp_liquidity_sweep_refine_or120_stop32_daily65_max2_depth1/mnq_liquidity_sweep_refine_report.md`.
The cross-motif path-control rerank is in
`data/research/scalp_idea_robustness_broad_causal_pathctl_max2_daily65/mnq_scalp_idea_robustness_report.md`,
with the EMA pullback probe in
`data/research/scalp_idea_ema_pullback_or120_pathctl_daily65/mnq_scalp_idea_execution_stress_report.md`.
The latest same-yardstick stability comparison is in
`data/research/scalp_frontier/mnq_scalp_candidate_stability_comparison.md`.
It compares the three strongest scalp research leads under full-conservative
replay. Opening seed-breakout short currently has the best expectancy
(137 trades, 64.96% win, `$9.32` average, 14/22 positive months), prior-low
breakdown short has the highest positive-month rate (145 trades, 63.45% win,
`$6.05` average, 16/23 positive months), and liquidity-sweep reclaim long is
the most distinct mean-reversion mechanism but has the weakest historical path
(146 trades, 60.27% win, `$3.50` average, 13/24 positive months, `-$486.90`
monthly max drawdown).
The universal feature miner is in
`data/research/scalp_universal_feature_miner_depth1_daily65/mnq_universal_scalp_report.md`.
The focused failed-extreme universal branch is in
`data/research/scalp_universal_failed_extreme_revert_depth2_hold3_stop24_daily65_max4/mnq_universal_scalp_report.md`,
with recent 30d full-conservative daily PnL and K-line review artifacts in the
same directory.
The prior-level branch is in
`data/research/scalp_prior_level_sweep_base_daily65/mnq_prior_level_sweep_report.md`,
with the focused prior-low breakdown run in
`data/research/scalp_prior_level_breakdown_short_prevlow12_depth1_daily65/mnq_prior_level_sweep_report.md`.
A depth-2 prior-low context refinement is in
`data/research/scalp_prior_level_breakdown_short_prevlow12_depth2_daily65/mnq_prior_level_sweep_report.md`.
The best formal row is
`prior_rth_breakout_impulse|short|prevlow_buf12_body0|prior_range160+session_momo40|target=24|stop=32|hold=3`:
full-conservative 145 trades, 63.45% win, `$6.05` average net/trade, validation
34 trades at 61.76%, and recent 30d `$36.70` across 6 trades. This improves
the prior-low scalp lead, but it is still a research candidate rather than a
deployable strategy because the recent sample is sparse and some non-delayed
recent stress scenarios remain negative.
The conditional intratrade overlay probe for this row found that `timecut_2m_plus4`
improves the emitted full-conservative trade sequence to 145 trades, 59.31%
win, `$7.00` average net/trade, and `$209.80` validation PnL. That points to a
possible "no immediate follow-through, get out" management rule, but it must be
put back into the signal replay before it can be treated as real.
The opening micro branch is in
`data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_depth1_daily65/mnq_opening_micro_report.md`,
with context refinement in
`data/research/scalp_opening_micro_seed_breakout_short_seed20_drive32_context_depth2_daily65/mnq_opening_micro_report.md`
and negative midpoint reclaim evidence in
`data/research/scalp_opening_micro_mid_reclaim_base_daily65/mnq_opening_micro_report.md`.

The limit-order scalp branch is in
`data/research/scalp_limit_order_compact_daily65/mnq_limit_order_report.md`
and
`data/research/scalp_limit_order_trend_compact_daily65/mnq_limit_order_report.md`.
It tests a different manufacturing process from next-bar market entries:
wait for a limit touch after either a late short exhaustion snapback or a trend
pullback. The best snapback probe has 151 full-conservative trades, 60.93% win,
and only `$0.25` average net/trade, with recent 30d PnL of `$414.30`; this is a
research lead, not a deployment candidate, because the all-sample edge is almost
entirely consumed by queue/no-same-bar/stop-gap costs. The trend-pullback branch
has no formal pass; its positive rows are too thin or below the 60% target under
full-conservative replay.

The thicker context refinement is in
`data/research/scalp_limit_order_snapback_context_min100_daily65/mnq_limit_order_context_report.md`.
It forces 100+ all-sample trades and finds a cleaner top row:
`vwap_below+weak_close|target=24|stop=24|hold=5`. Full-conservative replay has
100 trades, 60.00% win, `$3.84` average net/trade, validation 36 trades at
69.44% and `$12.99` average net/trade, and recent 30d 10 trades for `$230.00`.
The stability audit in
`data/research/scalp_limit_order_snapback_context_min100_daily65/mnq_limit_order_context_stability_report.md`
keeps this branch as a research lead, not a promotion candidate. The smoothest
monthly row is `prev10_ge40|target=32|stop=24|hold=1` with 14/22 positive
months, but it only wins 53.40% and fails the positive-stress requirement. If
the 60% win-rate and positive-stress gates are both enforced, the better
stability compromise is `vwap_below+weak_close|target=20|stop=24|hold=5`:
100 trades, 63.00% win, `$1.84` average net/trade, 12/22 positive months, and
`-$181.00` worst month. The higher-expectancy `24/24/5` row has 10/22 positive
months and a `-$6.15` median month. The mark is still a story until tick-level
fill and queue priority can prove the manufacturing cost.

The previous post-open failed-break `daybias` robust lead should not be used.
That non-causal run used first-hour information that was not available at the
signal time, so it has been superseded by the causal and broad-causal reruns.
See
`data/research/scalp_fixed_event_cap300_single_wr60/mnq_scalp_expanded_research_report.md`,
`data/research/scalp_idea_lab_causal/mnq_scalp_idea_lab_report.md`,
`data/research/scalp_idea_robustness_causal/mnq_scalp_idea_robustness_report.md`,
`data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_lab_report.md`,
`data/research/scalp_idea_robustness_broad_causal/mnq_scalp_idea_robustness_report.md`,
`data/research/scalp_broad_causal_research_note.md`,
and
`data/research/scalp_frontier/mnq_scalp_frontier_report.md`.

A bracket-exit momentum event grid can be run with an 80% full-sample win-rate
target:

```bash
scripts/nugget_live.sh research --grid-mode event_bracket --min-all-trades 200 --target-win-rate 0.80 --target-avg-net-pnl 10 --max-concurrent-positions 3 --out-dir data/research/event_bracket_cap3_wr80
```

The current best 80% full-sample candidate is a long momentum bracket rule from
13:00-14:00 ET: if the last 10 minutes moved up at least 80 points and EMA(9) is
above EMA(21), enter long on the next 1-minute open, target 40 points, stop 120
points, and hold for at most 60 minutes. On the current composite sample it has
265 trades, 83.40% win rate, and `$30.69` average net PnL per trade after
`$5.30` round-trip commission. Its validation-period win rate is 78.95%, so the
validation-passing alternative in the same output directory should also be
reviewed before treating this as more than a research candidate.

`scan` writes the latest structured plan to:

```text
data/exports/latest_plan.json
```

## Provider Notes

Default provider:

```bash
NUGGET_HISTORY_PROVIDER=yfinance
NUGGET_YFINANCE_SYMBOL=MNQ=F
```

Schwab provider:

```bash
NUGGET_HISTORY_PROVIDER=schwab
NUGGET_SYMBOL=/MNQ
```

If Schwab returns no candles or errors and `NUGGET_FALLBACK_HISTORY_PROVIDER` is
set to `yfinance`, Nugget falls back to yfinance and records the fallback reason
in the cached payload and plan.

## Strategy Baseline

The initial signal engine is deliberately simple:

- Build the first `NUGGET_OPENING_RANGE_MINUTES` of RTH.
- Require latest close to break the range in the signal direction.
- Require price to agree with VWAP and fast/slow EMA trend.
- Stop distance uses ATR with min/max point clamps.
- Contract count is capped by account risk and `NUGGET_MAX_CONTRACTS`.

The output is a trading plan, not an order instruction. Treat every signal as a
candidate for manual review.
