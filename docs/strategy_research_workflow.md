# Strategy Research 工作流

最后更新：2026-07-01

## 目标

Strategy Research 工作流负责发现、验证和冻结更好的 TQQQ 日内策略候选。它不负责 daily paper runner 的工程稳定性。

当前研究范围：

- 标的：TQQQ only
- 副数据源：SQQQ / UVXY / QQQ / SPY 可作为上下文特征
- 低频 sleeve 的好策略单独存档备查，不作为本轮主结果
- 初始资金：20000 美元
- 手续费：TQQQ 单向每股 0.03 美元
- 目标胜率：>= 60%
- 最低月化：>= 1%
- 日最大亏损：不超过 500 美元
- 主优先级：main priority

## 当前候选

当前上线到 SIM paper 的候选：

`tqqq_snapback_smc_pct_native_futu_replay_pctclip0088_maq052_monthfix_20260630_v1`

它是一个 frozen candidate，不应在 daily runner 里边跑边改。研究线要产生新候选时，必须走 candidate promotion contract。

## 研究与系统分离

研究线可以改：

- 特征集合
- label
- target / stop / hold
- pct / ATR / volatility scaling
- threshold
- market regime gate
- ETH/RTH 上下文
- SMC 概念特征
- no-leakage 审计
- walk-forward 切分方式
- 信号频率目标

研究线不能直接改：

- daily paper/live launcher 的执行安全逻辑
- Futu broker sync 的订单规则
- REAL gate / kill switch
- 当前 daily runner 正在加载的 frozen candidate

## 必须避免未来函数

任何候选必须明确证明：

- 入场信号只使用 signal time 之前可见的数据
- ETH 特征只使用已经结束的 extended-hours bar
- RTH 特征只使用当前时点之前的 RTH bar
- 不使用当天后续最高分、最低点、最终日内形态等未来信息
- train / validation / live feature builder 字段一致
- replay 与 live 生成逻辑一致

如果一个逻辑需要“当天所有候选里最高分”才能选单，它默认视作未来函数，除非实现为实时到达时的 causal selection。

## 核心研究问题

下一阶段优先研究：

- 当前策略是否过于稀疏，为什么 `2026-06-30` 全天没有信号
- threshold 是否过高，是否需要拆成 high-confidence 与 medium-confidence 两层
- market regime 特征是否能提升触发质量，而不是只减少交易数
- ETH low / premarket drawdown / premarket recovery 是否能解释开盘后 snapback
- SMC 特征里哪些真正有贡献，哪些只是噪声
- target/stop 是否应从固定价格距离改为 pct 或 volatility-aware
- 低频高胜率候选和主线候选是否应分开评估

## 标准研究输出

每一轮研究至少输出：

- 策略说明
- 数据范围
- 特征列表
- no-leakage 说明
- 训练/验证切分
- 月度表现
- 胜率、月化、最大日亏损
- 信号频率
- 最近 30 天交易 review
- 弱月份/弱时间段分析
- 与当前 frozen candidate 的对比

只有满足晋级契约后，才允许交给 Trading System。

## 当前优先 Backlog

- 分析 `2026-06-30` 无信号原因：是无 raw candidate、阈值过滤、feature gate，还是 model score 不达标
- 输出一份 current candidate signal-frequency audit
- 测试更温和的阈值层，但保持 no-leakage
- 对 pct target/stop 与固定 target/stop 做 walk-forward 对比
- 重新审计 SMC 特征贡献，删掉弱特征，保留能跨月份稳定改善的特征
