# 评分卡模型监控与主标尺检验

> 对线上模型表现的持续监控预警与影响分析至关重要。模型分数分布的漂移会直接削弱决策阈值（Cut-off）的准确性，及时的模型监控既可以帮助团队迅速定位异常根因（特征偏移还是客群结构变化），也能为「重校准（Recalibration）」还是「重建模型（Refit）」提供客观量化依据。

:::{tip}
本章节整理模型前后端监控指标体系与主标尺统计检验方法。若需直接调用现成的 Python 函数计算 PSI、CSI、Vintage、二项检验与赫芬达尔指数，请参阅 [kivi 模型监控与验证指南](https://gchensy.github.io/kivi/zh/user_guide/monitoring.html)。
:::

## 1. 模型监控双视角：前端分析 vs 后端分析

评分卡模型监控按时间滞后性与观测对象分为**前端分析（Front-End）**和**后端分析（Back-End）**。

### 1.1 前端分析（Front-End）

在客户尚未进入完整表现期前，监控开发样本与最新线上样本在分数分布、特征分布及审批流量上的差异，重点评估**稳定性**：

1. **群体稳定性指标（Population Stability Index，PSI）**：衡量线上申请/放款客群的模型总分分布相较于开发基准样本的偏移程度；
2. **特征稳定性指标（Characteristic Stability Index，CSI）**：下钻至每个入模特征层面，定位引发总分 PSI 漂移的具体指标；
3. **拒绝瀑布流（Selection Process / Reject Waterfall）**：跟踪申贷放款链路中各个环节（反欺诈拒绝、准入政策拒绝、人工信审拒绝、评分卡模型拒绝等）的逐层通过率与拒绝流量变化，检验整体审批漏斗稳定性；
4. **推翻/撤销分析（Override Analysis）**：分析最终审批决策与模型建议不一致的客群（尤其是模型建议通过但人工信审拒绝、或模型拒绝但特批通过的样本）及其原因分布；
5. **一致性分析（Concordance Analysis）**：衡量模型评分决策与独立策略规则决策（不依赖模型分的规则集）之间的一致程度，检验双方识别出的高风险客群是否高度重合。

### 1.2 后端分析（Back-End）

待线上放款客群逐步进入表现期后，直接评估评分卡的**真实风险区分能力与违约预测精度**：

1. **账龄分析（Vintage Analysis）**：按放款月份（Cohort）追踪各期账龄（MOB）下的累计逾期/不良率走势，对比不同放款批次的资产质量演变；
2. **组合分析（Portfolio Analysis）**：监测在贷资产组合的整体风险结构，核心包含**逾期分布（Delinquency Distribution）**与**状态迁徙/转移矩阵（Transition Matrix）**；
3. **排序性与准确性（Ranking & Accuracy）**：利用 **Lift（提升度）**、**Odds**、**KS**、**AUC** 与 **Gini** 量化评分卡在线上客群中的实际风险排序强度；
4. **特征边际信息值（Marginal IV on Characteristic）**：监控单个入模特征的线上 IV 衰减情况，建议与 CSI 联动排查；
5. **客群与概念漂移检测（Concept Drift Detection）**：识别客群行为模式与违约映射关系的系统性变化；
6. **分数错配分析（Score Misalignment）**：对比各分数段预期违约率与实际观测违约率的偏离幅度，判断是否仅需截距校准或需要重新开发（Refit）模型。

## 2. 按治理目标分类：表现监控 vs 影响分析

从模型治理视角，上述指标亦可归类为两大模块：

| 治理维度 | 核心监控项 | 核心回答的问题 |
| :--- | :--- | :--- |
| **模型表现监控** | Ranking & Accuracy、PSI、CSI、Vintage Analysis、Portfolio Analysis、Marginal IV、Concept Drift、Score Misalignment | 模型是否依然稳定、区分度是否衰减、预测违约率是否准确？ |
| **模型影响分析** | Reject Waterfall、Concordance Analysis、Override Analysis | 模型在实际审批策略与人工干预下是否按预期发挥作用？ |

### 2.1 PSI / CSI 量化公式与红黄绿灯治理阈值

群体稳定性指标（PSI）与特征稳定性指标（CSI）均基于预期分布（开发样本 $E_i$）与实际分布（线上样本 $A_i$）的对称散度构造：

$$
\text{PSI} = \sum_{i=1}^{k} \left(A_i - E_i\right) \ln\left(\frac{A_i}{E_i}\right), \qquad
\text{CSI}_j = \sum_{i=1}^{k_j} \left(A_{j,i} - E_{j,i}\right) \times \text{Points}_{j,i}
$$

*(注：实务中亦有将单个特征各分箱占比直接套用 PSI 公式记为特征分布 PSI，而将加权分值变化量 $\sum (A_{j,i} - E_{j,i})\text{Points}_{j,i}$ 记为打分偏移 CSI，报表口径须预先统一。)*

| 监控信号 | 绿灯（正常） | 黄灯（预警观察） | 红灯（触发干预） | 典型处置动作 |
| :--- | :--- | :--- | :--- | :--- |
| **总分 PSI** | `< 0.10` | `0.10 ～ 0.25` | `> 0.25` | 下钻 CSI 定位漂移特征与渠道变化 |
| **KS / AUC 相对衰减** | `< 10%` | `10% ～ 20%` | `> 20%` | 排序显著恶化时启动模型重开发（Refit） |
| **实际/预测 PD 偏离（排序稳定）** | 落在二项检验置信区间内 | 单边轻度偏离 | 连续多期突破检验边界 | 优先执行截距重校准（Recalibration）或调 Cut-off |
| **人工推翻率（Override Rate）** | `< 5%` | `5% ～ 10%` | `> 10%` | 复核推翻样本真实违约率，校准审批权限与规则 |

## 3. 主标尺准确度检验：二项检验（Binomial Test）

对于已映射至主标尺的内部评级模型，需逐级检验预测违约概率 $PD_k$ 与实际观测违约率之间是否存在统计显著偏差。

假设同一信用等级 $k$ 内各债务人的违约事件相互独立，提出假设检验：

- 原假设 $H_0$：评级等级 $k$ 的违约概率估计值 $PD_k$ 是准确的；
- 备择假设 $H_1$：评级等级 $k$ 的违约概率估计值 $PD_k$ 存在显著偏差。

在 $H_0$ 成立下，等级 $k$ 的实际违约客户数 $D_k$ 服从二项分布 $B(N_k,\ PD_k)$。给定显著性水平 $\alpha$（默认 $\alpha = 0.05$），上临界值 $d_{k,\,U_{\alpha/2}}$ 与下临界值 $d_{k,\,L_{\alpha/2}}$ 定义为：

$$
d_{k,\,U_{\alpha/2}} = \min \left\{ d : \sum_{i=d}^{N_k} \binom{N_k}{i} PD_k^i (1 - PD_k)^{N_k - i} \le \frac{\alpha}{2} \right\}
$$

$$
d_{k,\,L_{\alpha/2}} = \max \left\{ d : \sum_{i=0}^{d} \binom{N_k}{i} PD_k^i (1 - PD_k)^{N_k - i} \le \frac{\alpha}{2} \right\}
$$

使得原假设下观测违约数落在开区间内的覆盖概率满足：

$$
P\left(d_{k,\,L_{\alpha/2}} < D_k < d_{k,\,U_{\alpha/2}}\right) \ge 1 - \alpha
$$

**判定准则**：若实际违约客户数 $D_k \ge d_{k,\,U_{\alpha/2}}$（实际违约显著高于预测，保守度不足）或 $D_k \le d_{k,\,L_{\alpha/2}}$（预测显著高估），则在显著性水平 $\alpha$ 下拒绝原假设 $H_0$，判定该级别 $PD$ 估计失准，需启动校准或复评（实务中从监管审慎视角亦常仅执行单边右侧检验 $D_k \ge d_{k,\,U_\alpha}$）。

:::{note}
**方法假设局限提示**：标准二项检验假设同一等级内债务人违约相互独立；在经济周期共振下，小微企业往往存在正向资产相关性（$\rho > 0$），会导致违约数方差显著大于二项分布方差、检验过严。监管与进阶验证中可配合 **单因子 Vasicek 扩展二项检验**、**Jeffreys 检验** 或组合层面 **Hosmer-Lemeshow / Brier Score** 交叉印证。
:::

符号说明：

- $\alpha$：显著性水平（常取 $0.05$，亦可根据监管保守原则做单边右侧检验）；
- $PD_k$：信用等级 $k$ 的标定违约概率；
- $N_k$：落入信用等级 $k$ 的评级客户总数；
- $D_k$：信用等级 $k$ 在观察窗口内实际违约的客户数。

## 4. 评级分布集中度检验：赫芬达尔指数（Herfindahl Index）

监管指引要求信用风险暴露在各债务人等级间应保持合理分散，避免客户过度堆积于少数级别。**赫芬达尔指数（Herfindahl-Hirschman Index，HHI）**用于量化评级分布集中度：

$$
H = \sum_{i=1}^{k} \alpha_i^2
$$

其中：

- $k$：非违约信用等级总数（例如 $k = 16$）；
- $\alpha_i$：第 $i$ 个等级的客户数（或敞口额）占总体的比例，$\sum_{i=1}^{k} \alpha_i = 1$。

**取值与判读标准**：

- $H$ 的理论取值范围为 $\left[\dfrac{1}{k},\ 1\right]$；
- $H$ 越小表明评级分布越均匀分散，区分利用效率越高；
- 实务中通常要求评级分布的赫芬达尔指数控制在 **$20\%$（即 $0.20$）以下**（该指数为描述性集中度统计量，通常配合最大单级占比不超过 $30\%$ 的监管红线共同使用）。

## 5. 配套 `kivi` 模型监控与主标尺检验示例

以下代码演示利用 `kivi.stability` 与 `kivi.calibration` 快速计算总分 PSI、单级别二项检验 p 值与组合赫芬达尔指数（详见 [kivi PSI/CSI 指南](https://gchensy.github.io/kivi/zh/user_guide/psi.html) 与 [kivi 监控指南](https://gchensy.github.io/kivi/zh/user_guide/monitoring.html)）：

```python
import numpy as np
from kivi.datasets import make_applications
from kivi.binning import bin_edges, cut
from kivi.stability import psi_table
from kivi.calibration import binomial_test, herfindahl_index

# 1. 构造开发基准期与线上观测期评分分布，计算总分 PSI
apps = make_applications(n_applicants=4_000, include_risk=True, rng=42)
pd_ref = apps.loc[apps["approved"], "incumbent_pd"].to_numpy()
score_ref = 600 - 40 * np.log(pd_ref / (1.0 - pd_ref))
score_cur = score_ref + np.random.default_rng(7).normal(-10, 20, len(score_ref))

edges = bin_edges(score_ref, bins=5)
psi_df = psi_table(cut(score_ref, edges), cut(score_cur, edges))
print(psi_df[["reference_share", "current_share", "psi"]].round(4))
print("总分 PSI =", round(float(psi_df["psi"].sum()), 4))

# 2. 主标尺某等级二项检验（样本 500 户、标定 PD=1.5%、实际违约 12 户）
p_val = binomial_test(event=[12], total=[500], probability=[0.015])
print("二项检验双边 p 值 =", round(float(p_val[0]), 4))

# 3. 评级分布集中度赫芬达尔指数
grade_counts = [180, 420, 680, 740, 520, 310, 150]
print("评级分布 HHI =", round(float(herfindahl_index(grade_counts)), 4))
```

## 6. 延伸阅读

- 关于 15 套落地业务监控报表的具体口径与模板：参见 [风控监控报表体系](monitoring_reports.md)
- 关于主标尺设计与长期平均违约率 CT 校准：参见 [概率校准、分数调整与主标尺设计](../modeling/calibration_and_master_scale.md)
