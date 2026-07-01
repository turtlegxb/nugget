# Trading System 工作流

最后更新：2026-07-01

## 目标

Trading System 工作流负责把已经冻结的策略候选稳定运行起来。它不负责研究策略是否赚钱，只负责在 paper/live 环境里可靠完成：

- 启动 Futu OpenD 行情订阅
- 加载 frozen candidate 和 model bundle
- 生成/读取实时信号
- 执行 SIM/REAL broker sync
- 保存计算日志、订单记录、成交记录和 reconciliation
- 生成日终 `daily_run_index`
- 在无信号、无交易、失败、重跑时都留下可解释证据

系统层面的合格标准是：即使全天没有交易，也能清楚证明系统正常运行，并给出“无交易是因为无信号，而不是系统故障”。

## 当前基线

当前主策略运行包：

`data/research/tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1`

当前 SIM paper 入口：

```bash
bash scripts/run_tqqq_daily_futu_sim_paper.sh "$SESSION_DATE"
```

当前证据基线：

- `2026-06-30` SIM paper 日跑完成
- `daily_run_index.status = PASS`
- `bars_seen = 1879`
- `live_signal_rows = 0`
- `order_events = 0`
- `closed_trades = 0`
- `broker_submit_rows = 0`
- `daily_net = 0`

结论：系统当天正常运行，但策略没有触发候选信号，所以没有下单。

## 每日 SIM Paper 流程

北京时间美股夏令时约 21:25 启动。注意 `SESSION_DATE` 必须是纽约日期，不是北京时间日期。

```bash
cd /Users/turtle/Code/nugget

SESSION_DATE=$(TZ=America/New_York date +%F)

FUTU_TRD_ENV=SIMULATE \
NUGGET_TQQQ_SIM_OUT_ROOT=data/live/tqqq_futu_sim_paper \
MAX_ORDERS=1 \
BROKER_MAX_SUBMIT_ORDERS=1 \
DURATION_SECONDS=25200 \
BOOTSTRAP_BARS=240 \
BROKER_POLL_SECONDS=15 \
bash scripts/run_tqqq_daily_futu_sim_paper.sh "$SESSION_DATE"
```

## 运行中判断

日志文件：

`data/live/tqqq_futu_sim_paper/YYYY-MM-DD/logs/runner_*.log`

正常运行时应该看到：

- `live_heartbeat_N=... live_pid_alive=1`
- `bars_rows` 持续增长
- `last_tqqq_bar_et` 持续更新
- `ready_rows >= 1`
- `broker_sync_N=skipped_no_signal_csv` 或 `broker_sync_N=ok`

`skipped_no_signal_csv` 不是错误。它表示还没有生成 `live_signal_candidates_YYYY-MM-DD.csv`，所以 broker sync 暂时没有订单计划可以执行。

需要警惕：

- live runner 进程退出
- bar 文件停止增长
- `Traceback`
- `live_runner_exit_status` 非 0
- `broker_sync_N=failed`
- 收盘后 `daily_run_index.status = FAIL`

## 日终验收

每个 session 收盘后检查：

- `daily_run_index_YYYY-MM-DD.json`
- `daily_futu_sim_check_YYYY-MM-DD.json`
- `paper_summary_YYYY-MM-DD.json`
- `paper_orders_YYYY-MM-DD.csv`
- `paper_trades_YYYY-MM-DD.csv`
- `broker_sim/futu_sim_summary_YYYY-MM-DD.json`
- `broker_sim/futu_sim_submit_results_YYYY-MM-DD.csv`
- `broker_local_reconciliation_YYYY-MM-DD.json`

合格状态：

- `daily_run_index.status = PASS`
- `daily_futu_sim_check.passed = true`
- `broker_sync_failed_rows = 0`
- broker mutation / local order / reconciliation 行数一致
- 如果有订单，必须能从 signal 到 broker submit 到 local/broker reconciliation 串起来
- 如果没有订单，必须能证明 live runner ready、bar 正常、无 signal

## 系统工作 Backlog

- heartbeat 日志已经加入 SIM paper launcher，下一次启动生效
- 增加运行中状态摘要脚本：一条命令输出当前 bar、signal、order、broker sync、runner alive
- 增加日终无信号解释报告：区分系统故障、特征缺失、策略阈值未触发
- 增加 SIM paper 自动化启动/停止，但在稳定三到五个交易日后再考虑
- REAL 路径保持更严格，不默认自动开启交易 gate

## 边界

Trading System 不能在运行中调参、改阈值、临时训练新策略。它只加载 Strategy Research 已晋级的 frozen candidate。
