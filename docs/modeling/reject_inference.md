# 拒绝推断

> 在信贷风控建模中，我们只能观测到历史放款通过客户（Known Good/Bad）的真实还款表现，而大量被历史策略拒绝的申请样本缺乏违约标签。直接仅用通过样本建模会引入显著的样本选择偏差（Sample Selection Bias）。拒绝推断（Reject Inference）旨在合理利用拒绝样本信息，还原全量申请客群的风险排序。

## 1. 拒绝推断基本概念

1. **已知好坏标签样本（Known Good Bad，KGB）**：历史上通过准入与风控审批、具备真实贷后表现标签的样本集。仅由 KGB 样本训练的模型称为 **KGB 模型**。
2. **未知标签拒绝样本（Inferred Good Bad，IGB）**：历史申请中被规则或模型拒绝、因而无法观测真实违约表现的样本集。拒绝推断方法会为其赋予推断伪标签或样本权重，使其参与全量建模。
3. **全量申请样本（All Good Bad，AGB）**：由 `KGB` 与 `IGB` 合并构成的全量申请客群样本集。基于 AGB 训练得到的模型称为 **AGB 模型**。

## 2. 硬截断法（Hard Cutoff）

### 2.1 基本假设与步骤

- **基本假设**：假设客户违约与历史是否放款相互独立（条件于可观测特征）。
- **实施步骤**：
  1. 先利用通过样本训练基准 **KGB 模型**，并用该模型对拒绝样本（IGB）打分或预测违约概率；
  2. 将拒绝样本中预测风险最高的一段（例如分数最低的 $20\%$ 或由业务经验标定比例）标记为**坏样本（Bad）**，其余拒绝样本视具体策略分别处理：要么标记为灰样本剔除，要么标记为好样本（Good），随后与 KGB 样本合并重新拟合 AGB 模型。

### 2.2 截断法效果分析

::::{div} doc-figure-pair
:::{figure} ../img/score_card/reject_inference_01.png
:align: center
:alt: 硬截断法不同坏样本标记比例下的模型区分度迭代曲线视角一

截断比例与模型效果迭代曲线（视角一）
:::

:::{figure} ../img/score_card/reject_inference_02.png
:align: center
:alt: 硬截断法不同坏样本标记比例下的模型区分度迭代曲线视角二

截断比例与模型效果迭代曲线（视角二）
:::
::::

> 如上图所示：红线为仅用通过样本训练的 KGB 基准模型效果，蓝线为将拒绝样本按不同比例 $n\%$ 标记为坏样本迭代后的 AGB 模型效果。从真实数据曲线看：
>
> - **整体排序能力基本持平**：AGB 的验证集 AUC 与 OOT KS 在 $n \approx 55\%\text{–}65\%$ 区间达到峰值，也只是追平 KGB 基准（AUC 0.7211、OOT KS 0.3407）；验证集 KS 全程未超过基准。$n$ 过小时 AGB 明显劣于基准，$n$ 过大时同样会回落。
> - **头部风险捕获在合理比例附近略有提升**：当 $n$ 接近拒绝客群真实坏率（$n \approx 30\%$）时，OOT 头部 10% Lift 由基准的 2.61 提升至约 2.64，即对最高风险客群的识别更集中。
>
> 这与第 4 节的 MAR vs MNAR 提示一致：若拒绝决策主要由已入模特征决定，硬截断很难在整体 AUC/KS 上带来实质增益；其价值更多体现为在标记比例贴近真实拒绝坏率时修正头部风险排序，且该比例必须借助外部表现（如 Swap-in 样本或三方事后表现）校准，而不能仅凭 AUC/KS 曲线择优。

## 3. 模糊展开法（Fuzzy Augmentation / Parceling）

与「非黑即白」的硬截断法不同，模糊展开法为每条拒绝样本赋予连续的概率权重，避免因单一截断阈值引入剧烈偏差：

- **基本假设**：拒绝样本在相同特征或相同分数段下的真实违约率与 KGB 模型预测概率成比例（常引入风险乘数 $\lambda \ge 1$ 反映拒绝客群的隐性额外风险）。
- **核心步骤**：
  1. 使用 KGB 模型预测每条拒绝样本的违约概率 $\hat{p}_i$（或按等频/等宽分数段估计各段违约率，称为分段法 Parceling）；
  2. 将每条拒绝样本复制为两条记录：一条标签为 `1`（坏），权重设为 $w_{i,1} = \min(\lambda \hat{p}_i, 1)$；另一条标签为 `0`（好），权重设为 $w_{i,0} = 1 - w_{i,1}$；
  3. 将加权后的 IGB 样本与原始 KGB 样本合并，进行带权逻辑回归拟合。

## 4. 拒绝推断的适用时机

实务中并非所有建模项目都需要引入拒绝推断，通常在以下情形下收益更显著：

1. **历史拒绝率较高**（例如审批通过率低于 $50\%$），通过样本与全量申请客群的特征分布（PSI）存在明显差异；
2. **计划下沉客群或放宽准入阈值**，需要将模型排序能力向原先被拒绝的次优分数段外推；
3. **具备部分外部验证锚点**（如放开小比例随机「放水测试组 / Swap-in 样本」，或借助多头/三方征信事后表现校准拒绝客群的真实违约率），能够客观检验拒绝推断是否真正提升了全量排序能力。

:::{important}
**理论前提与避坑提示（MAR vs MNAR）**：如果历史审批拒绝完全由已入模的可观测特征 $X$ 决定（即满足随机缺失假设 MAR），理论上基于 KGB 样本拟合的逻辑回归条件概率 $P(Y \mid X)$ 已经是一致的；此时在缺乏外部真实违约锚点（如 Swap-in 样本或三方征信事后表现）的情况下，强行使用硬截断或模糊展开往往只是在放大 KGB 模型自身的推断误差，反而可能拉低 OOT 区分度。拒绝推断真正发挥价值的场景在于存在不可观测选择偏差（MNAR，如人工信审或未入模规则拦截）且配合外部实证校准。
:::

## 5. 配套 `kivi` 拒绝推断实操示例

以下示例演示使用 `kivi.reject_inference` 对被拒申请样本（`approved=False`）执行**模糊展开（Fuzzy Augmentation）**与**分段法（Parceling）**伪标签构造：

```python
from kivi.datasets import make_applications
from kivi.binning import bin_edges
from kivi.reject_inference import fuzzy_augmentation, parceling

apps = make_applications(n_applicants=5_000, include_risk=True, rng=42)
booked = apps.loc[apps["approved"]].reset_index(drop=True)
rejected = apps.loc[~apps["approved"]].reset_index(drop=True)

# 1. 模糊展开法：每条被拒样本展开为好/坏两条带权记录（factor=1.3 反映隐性风险溢价）
fa_weights = fuzzy_augmentation(rejected["incumbent_pd"], factor=1.3)
print("模糊展开记录数:", len(fa_weights), "，加权坏样本率:", round(float((fa_weights["target"] * fa_weights["weight"]).sum() / fa_weights["weight"].sum()), 4))

# 2. 分段法（Parceling）：以通过样本分位边界切段，将各段违约率放大后映射至被拒样本
edges = bin_edges(booked["age"], bins=4)
parc = parceling(
    booked["age"],
    booked["target"].astype(int),
    rejected["age"],
    bins=edges,
    factor=1.2,
    rng=42,
)
print("Parceling 推断拒绝样本数:", len(parc))
```

## 延伸阅读

- 拒绝样本的规范留存字段设计：参见 {doc}`sample_design`
- 评分卡完整建模与验证流程：参见 {doc}`scorecard`
- 放水测试组（Swap-in）边界与置换矩阵评估：参见 {doc}`../strategy/strategy_experimentation`
- 配套 Python 实现可参阅 [kivi 拒绝推断指南](https://gchensy.github.io/kivi/zh/user_guide/reject_inference.html)

---

## 参考资料

1. [如何量化样本偏差对信贷风控模型的影响？](https://zhuanlan.zhihu.com/p/350616539)
2. [风控建模中的样本偏差与拒绝推断](https://zhuanlan.zhihu.com/p/88624987)
3. [模型偏差与拒绝推断的 Python 实现](https://zhuanlan.zhihu.com/p/162724703)
