# 评分卡建设全流程

> 系统阐述标准信用评分卡（A/B/C 卡）的逻辑回归数学原理、自动分箱与单调性校验、WOE/分数转换、单变量分析、相关性与 VIF 共线性筛选、模型拟合评估以及权重/概率分数映射的完整实务流程。

:::{tip}
本章节系统拆解标准信用评分卡的业务方法论与完整流程。若需在 Python 中直接调用成熟 API 完成分箱、WOE、VIF、评分卡构建与 JSON 生产化导出，请参阅配套开源风控分析库 [kivi 官方文档](https://gchensy.github.io/kivi/)。
:::

## 1. 逻辑回归与评分卡数学原理

### 1.1 风控与评分卡分类

信用评分卡模型是最经典的金融风控建模工具之一，根据客户属性与历史行为数据量化其信用风险。按信贷生命周期阶段可分为三类：

1. **贷前**：申请评分卡（Application Scorecard），简称 **A 卡**；
2. **贷中**：行为评分卡（Behavior Scorecard），简称 **B 卡**；
3. **贷后**：催收评分卡（Collection Scorecard），简称 **C 卡**。

### 1.2 逻辑回归与线性分数映射

**逻辑回归具有良好的概率校准特性，其输出概率与真实违约概率之间存在较好的一致性**，因此可直接通过赔率（Odds）的对数将违约概率线性映射为易读的整数信用分。

记客户违约概率为 $p$，正常履约概率为 $1 - p$：

$$
p(y = 1 \mid \theta, X, b) = \frac{1}{1 + e^{-(\theta^T X + b)}}
$$

整理得对数赔率（Log-Odds）形式：

$$
\ln\left(\frac{p}{1 - p}\right) = \theta^T X + b
$$

定义赔率 $\text{Odds}$ 及正刻度常数 $A, B$：

$$
\begin{cases}
A > 0,\ B > 0 \\
\text{Odds} = \dfrac{p}{1 - p}
\end{cases}
$$

将 $\text{Odds}$ 代入逻辑回归方程：

$$
\ln(\text{Odds}) = \theta^T X + b
$$

评分卡分值定义为对数赔率的线性函数：

$$
\begin{aligned}
\text{Score} &= A - B \times \ln(\text{Odds}) \\
&= A - B \left[\theta^T \text{WOE}(X) + b\right]
\end{aligned}
$$

其中 $A$ 称为**补偿（Offset）**，$B$ 称为**刻度（Factor）**。$B$ 前面的负号保证违约概率越低、得分越高（即「高分低风险、低分高风险」）。求解 $A$ 与 $B$ 通常需设定三个业务标定参数：

1. **基准 Odds（$\text{Odds}_0$）**：与目标基准违约概率一一对应的坏好比；
2. **基准分数（$\text{Base\_score}$）**：当赔率为 $\text{Odds}_0$ 时对应的预期信用分；
3. **PDO（Points to Double the Odds）**：赔率（坏好比）翻倍时信用分减少的分数。

联立方程即可解出 $A$ 与 $B$：

$$
\begin{aligned}
\text{Base\_score} &= A - B \times \ln(\text{Odds}_0) \\
\text{Base\_score} - \text{PDO} &= A - B \times \ln(2\,\text{Odds}_0) \\
B &= \frac{\text{PDO}}{\ln 2} \\
A &= \text{Base\_score} + B \times \ln(\text{Odds}_0)
\end{aligned}
$$

生产落地上线时，可将总评分拆解为**基础分（Base Points）**与**各特征对应分箱得分**之和，便于以静态评分表形式部署到决策引擎：

$$
\begin{aligned}
\text{BasePoints} &= A - B \cdot b \\
\text{Points}_{i, j} &= -B \cdot \theta_i \cdot \text{WOE}_{i, j} \\
\text{Score} &= \text{BasePoints} + \sum_{i=1}^{n} \text{Points}_{i, j(x_i)}
\end{aligned}
$$

其中 $\theta_i$ 为第 $i$ 个特征的逻辑回归系数，$\text{WOE}_{i, j}$ 为该特征第 $j$ 个分箱的证据权重，$j(x_i)$ 表示样本特征值 $x_i$ 所落入的分箱编号。

## 2. 评分卡建设全流程实践

在正式进入建模前，需先完成样本构建与四大基础检查（违约迁徙、违约标签、观察期、表现期），详见 [标签定义与样本构造](sample_design.md)。

:::{note}
**示例数据说明**：以下数值表格与图表沿用公开银行数据集（UCI Bank Marketing：`age`、`balance`、`campaign`、`duration`、`previous`、`pdays` 等字段）演示分箱、WOE、VIF 与逻辑回归评分卡的标准工作流。实际小微企业信贷生产建模须替换为脱敏企业经营与征信宽表（参见 {doc}`../data/indicator_practice`），并严格剔除类似营销通话时长 `duration` 这类事后信息泄露变量。
:::

### 2.1 指标自动分箱与业务判别

#### 2.1.1 自动分箱策略

实务中常优先采用**有监督决策树分箱**，分箱数量可自 5 箱（不含缺失值空箱）逐级递减至 2 箱，直至各箱 `WOE`（或坏账率）满足单调递增或单调递减；同时记录因全缺失或单一取值导致分箱失败的字段（`fault_cols`）以便单独核查。

:::{figure} ../img/score_card/woe.png
:width: 680px
:align: center
:alt: 评分卡自动分箱结果表示例，含分箱区间、好坏样本数、违约率、WOE与IV

分箱结果表示例（展示分箱区间、好坏样本数、违约率、WOE 与 IV）
:::

#### 2.1.2 分箱效果分析要点

**一、分箱单调性校验**

分箱 `WOE` 趋势应尽量保持单调；若呈现 U 型或倒 U 型非单调分布，必须确认拐点具备明确经济含义，且警惕未来样本漂移导致拐点偏移的风险：

1. **单调递增**：
   - 如企业存款指标得分 `[0, 10, 50, 80, 90, 100]`，符合业务直觉；
   - 若出现相邻分箱得分相同（如 `[0, 10, 50, 50, 90, 100]`），应合并分箱或重新切分。
2. **单调递减**：
   - 如企业历史违约次数指标得分 `[100, 80, 50, 40, 10, 0]`，符合业务直觉。
3. **先增后减（倒 U 型）**：
   - 如企业主年龄得分 `[0, 50, 100, 80, 50, 0]`，需重点确认峰值区间是否落在 `25～45` 岁等符合经验直觉的区间，并评估拐点稳定性。
4. **先减后增（U 型）**：判别原则同先增后减。

**二、分箱业务合理性与区分能力**

1. **审慎处理空箱得分**：客户某项指标缺失（`NaN`）意味着信息不足，从审慎原则出发空箱分值不宜过高；
2. **区分比率型指标的缺失语义**：例如「资产负债率 = 负债 / 资产」，需明确 `NULL` 是源于负债为空（通常资质较好）还是资产为空（通常资质较差），必要时拆箱或按客群分模型建模；
3. **周期匹配**：在长周期指标上应匹配长周期的违约观察口径；
4. **警惕双义性规模指标**：同一类指标应指示明确且一致的风险方向。例如单纯的「担保笔数多」或「贷款总额高」既可能反映授信认可度高，又可能意味着风险敞口大，通常应改用比率或杠杆类指标替代纯规模指标；
5. **同族指标口径统一**：同类衍生指标（如近 3/6/12 个月）的分箱切分方向与赋分逻辑不应相互冲突。

#### 2.1.3 原始值转换为 WOE / 分箱分值

完成分箱后，需将每条样本的原始数值映射为对应分箱的 `WOE` 值或标准化分箱分值，作为后续逻辑回归的输入特征。

::::{div} doc-figure-pair
:::{figure} ../img/score_card/row_val.png
:align: center
:alt: 分箱映射前的原始连续指标数值表

原始指标数值示例
:::

:::{figure} ../img/score_card/score_val.png
:align: center
:alt: 分箱映射后的特征WOE与分箱分值表

映射后的指标分数值示例
:::
::::

### 2.2 单变量区分能力分析

将指标映射为 WOE / 分值后，对每个候选变量单独拟合单变量统计评估，重点观察缺失率、**KS** 与 **AUC**（以及 IV）：

| 序号 | 变量名 (`var_name`) | 缺失率 (`missing`) | KS | AUC |
| ---: | :--- | ---: | ---: | ---: |
| 0 | `campaign` | 0 | 0.0872 | 0.5586 |
| 1 | `duration` | 0 | 0.4786 | 0.8098 |
| 2 | `previous` | 0 | 0.1952 | 0.6002 |
| 3 | `age` | 0 | 0.0863 | 0.5431 |
| 4 | `balance` | 0 | 0.1342 | 0.5671 |
| 5 | `day` | 0 | 0.0402 | 0.5201 |
| 6 | `pdays` | 0 | 0.1946 | 0.5973 |

### 2.3 指标人工重分箱

自动分箱结果未必完全贴合业务切点（如年龄习惯以 30 岁、50 岁为界，或企业经营年限以 1 年、3 年、5 年为界），因此需要对重点变量进行人工重分箱并复核单调性与 IV。

:::{figure} ../img/score_card/mon_rebin.png
:width: 780px
:align: center
:alt: 单个指标人工重分箱后的单调性与WOE分布分析图

单个指标重分箱分析示例
:::

:::{important}
重分箱修改了变量的切分边界与各箱 WOE 值之后，**必须重新执行一次特征值映射转换**，确保后续相关性检验与模型拟合使用的是最新的重分箱映射结果。
:::

### 2.4 特征筛选与多变量拟合

#### 2.4.1 相关性筛选（Pearson 与 Spearman）

建模前应剔除高度相关的冗余指标（经验相关系数阈值通常设在 `0.6`～`0.8` 之间，组内保留 IV/KS 更高或业务解释更强的变量）。

**Pearson 相关系数矩阵示例：**

| 变量 | `campaign` | `duration` | `previous` | `target` | `age` | `balance` | `day` | `pdays` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `campaign` | 1.0000 | 0.1427 | 0.1219 | -0.0732 | 0.0487 | 0.0478 | 0.1537 | 0.1275 |
| `duration` | 0.1427 | 1.0000 | 0.0329 | -0.3287 | 0.0467 | 0.0681 | 0.0694 | 0.0320 |
| `previous` | 0.1219 | 0.0329 | 1.0000 | -0.1681 | 0.0435 | 0.0738 | 0.0983 | **0.9657** |
| `target` | -0.0732 | -0.3287 | -0.1681 | 1.0000 | -0.1217 | -0.0857 | -0.0263 | -0.1627 |
| `age` | 0.0487 | 0.0467 | 0.0435 | -0.1217 | 1.0000 | 0.0637 | 0.0174 | 0.0527 |
| `balance` | 0.0478 | 0.0681 | 0.0738 | -0.0857 | 0.0637 | 1.0000 | 0.0072 | 0.0766 |
| `day` | 0.1537 | 0.0694 | 0.0983 | -0.0263 | 0.0174 | 0.0072 | 1.0000 | 0.0996 |
| `pdays` | 0.1275 | 0.0320 | **0.9657** | -0.1627 | 0.0527 | 0.0766 | 0.0996 | 1.0000 |

> `Spearman` 秩相关系数是非参数单调性度量，不假设正态分布；当存在极端值或非线性单调关系时，可结合 Spearman 矩阵交叉核验（上述示例中 `previous` 与 `pdays` 的 Spearman 相关性高达 `0.9834`，存在显著冗余）。

#### 2.4.2 多重共线性检验（VIF）

使用方差膨胀因子（VIF）度量多变量共线性：一般认为 $\text{VIF} > 10$ 存在严重共线性，生产评分卡建议将全部入模变量控制在 $\text{VIF} < 5$（更严格时 `< 3`）。

逐步剔除最高 VIF 变量的迭代轨迹示例：

| 特征 (`feature`) | Step 1 | Step 2 | Step 3 | Step 4 |
| :--- | ---: | ---: | ---: | ---: |
| `campaign` | 1.7369 | 1.7369 | 1.7264 | 1.6553 |
| `duration` | 3.7767 | 3.7412 | 2.9616 | 2.2503 |
| `previous` | **95.0685** | — | — | — |
| `age` | 8.0095 | **7.3204** | — | — |
| `balance` | 2.0277 | 2.0257 | 1.9218 | 1.7468 |
| `day` | 1.6877 | 1.6861 | 1.6664 | 1.5828 |
| `pdays` | 81.3612 | 5.0707 | **3.4380** | — |

依次剔除 `previous` → `age` → `pdays` 后，剩余变量的数值 VIF 均降至 3 以下。

:::{caution}
**工程排坑提示（VIF 计算务必包含常数项）**：观察上表可发现一个极具教学意义的反常现象——在相关性矩阵中 `age` 与其余所有特征的 Pearson 相关系数均小于 `0.06`，其真实共线性应接近 `1.0`，但在 Step 1 中的 VIF 却高达 `8.01`。根因在于直接对非零均值特征（如正向分箱分值）调用 `statsmodels.variance_inflation_factor` 时**未添加截距列（`sm.add_constant(X)`）**，导致无截距回归虚高放大 VIF 并误删有效特征。在生产代码中计算 VIF 前务必显式补加常数列，同时保留 `previous` 与 `pdays` 中 IV 更高的一个即可。
:::

#### 2.4.3 多变量逻辑回归全变量初拟合与符号检验

为直观展示多重共线性与无效特征对系数符号的影响，下表列出**未剔除冗余变量前的全量特征初拟合**统计汇总：

| 变量 | 系数 (`coef`) | 标准误 (`std err`) | $z$ 统计量 | $P > \lvert z \rvert$ | 95% 置信区间 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `const` | 2.3481 | 0.228 | 10.288 | 0.000 | `[1.901, 2.795]` |
| `campaign` | -0.0065 | 0.003 | -2.340 | 0.019 | `[-0.012, -0.001]` |
| `duration` | -0.0672 | 0.003 | -21.129 | 0.000 | `[-0.073, -0.061]` |
| `previous` | -0.0146 | 0.005 | -3.081 | 0.002 | `[-0.024, -0.005]` |
| `age` | -0.0104 | 0.002 | -5.767 | 0.000 | `[-0.014, -0.007]` |
| `balance` | -0.0033 | 0.001 | -3.008 | 0.003 | `[-0.005, -0.001]` |
| `day` | **+0.0007** | 0.001 | 0.614 | 0.540 | `[-0.002, 0.003]` |
| `pdays` | **+0.0012** | 0.004 | 0.272 | 0.785 | `[-0.007, 0.010]` |

:::{warning}
**回归系数符号一致性原则**：
- 当输入为指标的 **WOE 值**（按 $\ln(\text{Bad\%}/\text{Good\%})$ 定义）时，所有入模变量回归系数均应为**正数**；
- 当输入为 **WOE-Score（高分代表低风险）** 时，所有入模变量回归系数均应为**负数**。

上表中 `day` 与 `pdays` 出现正系数且 p 值不显著，应予以剔除并重新拟合。
:::

### 2.5 模型评估与可解释性审查

#### 2.5.1 排序与区分度指标（ROC / AUC / KS / Recall）

:::{figure} ../img/score_card/roc.png
:width: 480px
:align: center
:alt: 逻辑回归评分卡ROC曲线与KS区分度评估图

逻辑回归评分卡 ROC 曲线示例（示例中 AUC = 0.86，KS = 0.56）
:::

除了关注 AUC 与 KS，策略切割还常评估不同切点下的 **Recall（召回率）** 与 Precision（精确率）：

$$
\text{Recall} = \frac{TP}{TP + FN}
$$

- `TP`：实际为违约且被正确识别为违约的样本数；
- `FN`：实际为违约却被误判为正常的样本数；
- `FP`：实际为正常却被误拒的样本数；
- `TN`：实际为正常且被正确通过的样本数。

通常阈值（Cut-off）定得越严格，坏客户召回率越高，但好客户误拒率随之上升，需结合收益与损失矩阵寻找最优切点。

#### 2.5.2 模型可解释性检查清单

**分箱可解释性**
1. 各分箱截断点应符合一般经济与行业常识；
2. 各分箱之间的分数梯度应相对分散，避免得分过度集中在少数箱内导致分辨力丧失。

**权重可解释性**
1. 理想状态下，单变量区分能力（IV / KS）较强的指标在模型中的权重贡献也应更高；
2. 权重分布需相对均衡，避免某单个变量垄断绝大部分得分或存在权重接近于零的无效变量；
3. 系数符号必须全部一致；
4. 重点核验**全量字段均为 `NaN` 时客户的默认得分**及其在总体分数分布中的位置，避免信息空白客户获得虚高分数。

### 2.6 模型的分数映射与权重转换

#### 2.6.1 权重分数线性映射

在多层子模型架构或专家加权评分卡中，常将各指标经过 WOE 转换后的分值与对应权重加权求和，再线性缩放至目标分数区间（例如 `[300, 700]` 或 `[300, 850]`）。核心要素包括：

- 经过 WOE 转换的指标分值矩阵；
- 各指标权重向量（可由逻辑回归标准化系数、AHP 层次分析或业务专家标定得到）；
- 目标分值边界 `score_border`（如 `[300, 700]`）。

::::{div} doc-figure-pair
:::{figure} ../img/score_card/score_dist.png
:align: center
:alt: 评分卡映射后好坏样本信用分数分布直方图

映射后的信用分数好坏样本分布
:::

:::{figure} ../img/score_card/score_roc.png
:align: center
:alt: 映射后信用分数的ROC与KS区分度曲线

映射后分数的 ROC / KS 评估曲线
:::
::::

#### 2.6.2 概率对数映射（PDO 标准评分卡）

基于第 1.2 节的公式 $\text{Score} = A - B \ln(\text{Odds})$，给定 `Base_score`、`Odds_0` 与 `PDO` 即可将模型预测概率严格映射为标准评分卡分数，进一步配合分段 **Lift（提升度）** 检验头部高风险客群的抓取效率。

## 3. 工程实务要点总结

1. **入模指标数量**：受限于逻辑回归线性结构与业务可解释性要求，单个评分卡模型通常纳入 **5～30 个** 核心变量；
2. **样本切分规范**：严格划分 **训练集（Train）**、**同时间测试集（Test）** 与 **跨时间验证集（OOT）**，严防信息泄露；
3. **总模型与子模型结构**：针对小微企业多数据源、覆盖率参差不齐的特点，建议拆分为「基础工商、流水存款、税票经营、征信负债、关联风险」等子模型，再按数据可用性动态加权汇聚为总模型分。

## 4. 配套 `kivi` 评分卡端到端实操示例

以下示例演示如何使用 `kivi` 在 25 行内完成单调分箱、WOE 编码、VIF 共线性检查、逻辑回归拟合、标准 PDO 评分表生成及单样本评分计算（完整教程请参阅 [kivi 评分卡指南](https://gchensy.github.io/kivi/zh/user_guide/scorecard.html)）：

```python
import pandas as pd
from kivi.datasets import make_applications
from kivi.binning import monotonic_edges, cut
from kivi.woe import woe_table, woe_transform
from kivi.selection import vif, logistic_regression
from kivi.scorecard import points_table, woe_to_points

# 1. 加载模拟放款样本
apps = make_applications(n_applicants=5_000, rng=42)
booked = apps.loc[apps["approved"]].reset_index(drop=True)
cols = ["age", "income", "debt_to_income", "inquiries"]
y = booked["target"].astype(int)

# 2. 单调分箱与 WOE 映射
woe_tables, woe_df = {}, pd.DataFrame(index=booked.index)
for c in cols:
    edges = monotonic_edges(booked[c], y, max_bins=5)
    binned = cut(booked[c], edges)
    tbl = woe_table(binned, y)
    woe_tables[c] = tbl
    woe_df[c] = woe_transform(binned, tbl)

# 3. 多重共线性检查（VIF）与逻辑回归拟合
print("VIF:\n", vif(woe_df).round(3))
lr = logistic_regression(woe_df, y)
coefs = lr.loc[cols, "coef"]
intercept = float(lr.loc["intercept", "coef"])

# 4. 生成标准 PDO 评分卡对照表并计算逐变量得分（基础分 600，基准 Odds=0.05，PDO=40）
card_table = points_table(woe_tables, coefs, intercept, pdo=40, base_score=600, base_odds=0.05)
sample_points = woe_to_points(woe_df, coefs, intercept, pdo=40, base_score=600, base_odds=0.05)
print(card_table.head(6))
print("样本总分均值:", round(float(sample_points.sum(axis=1).mean()), 1))
```

## 延伸阅读

- 非线性树模型（GBDT）与 SHAP 可解释性协同：参见 {doc}`gbdt_and_shap`
- 样本选择偏差修正方法：参见 {doc}`reject_inference`
- 模型概率校准、长期中心趋势 CT 与主标尺映射：参见 {doc}`calibration_and_master_scale`
- 上线后 PSI/CSI 与区分度监控：参见 {doc}`../operations/model_monitoring`
