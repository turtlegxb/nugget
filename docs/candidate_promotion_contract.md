# Candidate Promotion Contract

最后更新：2026-07-01

## 目的

Candidate Promotion Contract 定义 Strategy Research 如何把一个策略候选交给 Trading System。

核心原则：研究线只能交付 frozen candidate；交易系统只加载 frozen candidate。daily runner 不做临时调参、不做临时训练、不使用未审计特征。

## 候选包必须包含

每个晋级候选必须有独立目录，例如：

`data/research/<candidate_name>_vN/`

目录至少包含：

- `current_candidate_readme.md`
- `daily_live_operations_manual.md`
- `futu_live_deployment_artifact.json`
- `futu_live_model_bundle.joblib`
- `futu_live_model_bundle.summary.json`
- `futu_live_model_bundle.report.md`
- feature schema / feature list
- strategy parameters
- risk card
- backtest summary
- monthly summary
- recent 30d review
- no-leakage audit
- live feature parity audit

## 必须通过的审计

晋级前必须通过：

- no future function audit
- train/live feature parity audit
- walk-forward validation
- monthly stability review
- recent 30 trading days review
- daily loss limit audit
- order frequency audit
- feature contribution audit
- broker execution compatibility audit

Trading System 只接受已经通过上述审计的候选。

## 目标指标

主线 TQQQ 候选至少应满足：

- 胜率 >= 60%
- 最低月化 >= 1%
- 日最大亏损 <= 500 美元
- 单日风险可由 runner 参数和策略 stop 共同约束
- 信号频率不能低到不可验证；如果低频，需要单独标为 low-frequency sleeve

如果某候选收益高但信号太少，不能作为主线策略直接晋级；可以归档为备查 sleeve。

## 交付清单

Strategy Research 向 Trading System 提交候选时，需要写明：

- candidate name
- candidate directory
- intended trade code
- side
- initial capital
- commission model
- max daily loss
- max orders per day
- expected signal frequency
- allowed sessions
- entry order type
- exit order type
- target / stop / timeout
- model bundle path
- deployment artifact path
- known limitations

## Trading System 接收检查

Trading System 接收候选后，只做运行兼容性检查：

- artifact 是否存在且 JSON 可读
- model bundle 是否存在且与 artifact hash 兼容
- feature parity 是否通过
- daily manifest 能否记录所有输入 hash
- SIM paper 20 秒 smoke 是否 PASS
- 至少一个完整 RTH paper day 是否 PASS

Trading System 不重新评价策略 alpha，也不在接收阶段临时优化参数。

## 晋级阶段

候选从研究到运行分四级：

- `research`: 仍在实验，不能进 daily runner
- `candidate`: 指标初步达标，但未完成审计
- `frozen_candidate`: 审计通过，可进入 SIM paper
- `paper_verified`: 已经至少三到五个交易日 SIM paper 正常，可讨论 REAL gate

当前主策略处于 `frozen_candidate -> SIM paper verification` 阶段。

## 退回条件

出现以下情况，应从 Trading System 退回 Strategy Research：

- 连续多日无信号，且频率低于候选声明
- live feature 与研究特征无法对齐
- 订单生成逻辑依赖未来信息
- paper 执行表现与回测 fill 假设严重不一致
- 日最大亏损模型无法由 runner 风控覆盖
- 月度/分市场 regime 表现明显不稳定
