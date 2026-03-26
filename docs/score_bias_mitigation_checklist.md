# Score Bias Mitigation Checklist

这是顺序执行用的临时 copy。每完成一步，就在这里回写状态、结果和下一步决定。

## 使用规则

- 只按顺序推进，不跳步。
- 每步执行完之后，必须先回写本文件，再决定是否进入下一步。
- 如果某一步已经证明方向错误，就在这里写清楚停止原因，不继续烧算力。

## 状态图例

- `[ ]` 未开始
- `[-]` 进行中
- `[x]` 已完成
- `[!]` 已终止/回退

## A. 不重训先修信号

- [x] A1 实现并比较 `mean_score / last_step_score / slope_score`
  - 输入：现有预测路径
  - 产出：诊断对比 + 回测对比
  - 通过门槛：相关性显著回升到接近零，或回测明显改善
- [x] A2 对 score 做过去 `5/10/20d` 收益去暴露
  - 输入：A1 最佳 score
  - 产出：raw vs debiased 对照
  - 通过门槛：Pearson/Spearman 明显改善，回测不恶化
- [-] A3 用三态 `long / flat / short` 代替硬多空
  - 输入：A1/A2 最佳 score
  - 产出：阈值表 + 回测
  - 通过门槛：回撤改善且不过度牺牲收益

## B. 再修训练目标

- [ ] B1 增加未来收益方向辅助目标
  - 输入：未来 1d/5d/10d 收益标签
  - 产出：多任务训练 smoke run
  - 通过门槛：训练稳定，偏置诊断改善
- [ ] B2 尝试排序损失
  - 输入：横截面未来收益排序
  - 产出：排序版训练结果
  - 通过门槛：诊断与回测双改善

## C. 最后改输入表示

- [ ] C1 把价格 level 改成相对量表示
  - 输入：OHLC level
  - 产出：相对量/收益率版输入分支
  - 通过门槛：训练稳定，偏置减弱，回测提升
- [ ] C2 用 `1d -> 15m -> 1m` 顺序验证迁移
  - 输入：C1 最佳方案
  - 产出：跨频率验证结论
  - 通过门槛：改进不是只在单一频率有效

## 执行日志

| step | date | status | key variant | diagnostics | backtest | decision |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 2026-03-19 | [x] | raw_mean vs raw_last | raw_mean pearson_abs_sum=1.0392; raw_last=1.2362 | raw_last excess_sharpe=1.5020 > raw_mean=0.8622 | 交易主分数选 raw_last |
| A2 | 2026-03-19 | [x] | residualized mean / residualized last | resid_mean pearson_abs_sum≈0; resid_last pearson_abs_sum≈0 | resid_mean excess_sharpe=0.6461; resid_last=0.2431，均明显弱于 raw_last | residualized 作为监控，不直接作交易分数 |
| A3 | 2026-03-19 | [-] | three-state thresholding | 待执行 | 待执行 | 先进入 15m 定向微调，后续再补策略层风险闸门 |
| B1 |  |  |  |  |  |  |
| B2 |  |  |  |  |  |  |
| C1 |  |  |  |  |  |  |
| C2 |  |  |  |  |  |  |

## 当前结论占位

- 当前默认下一步：B1 前的 15m 定向微调执行
- 当前禁止跳步：不要把 residualized score 直接当交易主信号
- 当前回写要求：每一步都要补诊断指标和回测指标，不接受只写“感觉更好”

- 当前已确认的合理方案：
  - 交易主信号使用 `last-step score`。
  - `residualized score` 仅作为反动量偏置监控，不直接用于选股/排序。
  - 下一步用 `15m` 数据做定向 staged finetune，并用 `last-step score` 的 holdout backtest 选模。
