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
**统一合成小微企业数据集说明**：以下全流程表格、图表与指标均基于仓库自包含演示脚本 `scripts/sme_end_to_end_demo.py`（固定随机种子 `SEED = 20240630`）生成的合成小微企业面板数据实跑得到。全量开发期申请样本 `20,000` 户，按约 `70%` 审批通过率切分后：

- **放款训练集（KGB）**：`9,835` 户（违约 `437` 户，坏账率 `4.44%`）；
- **全量申请验证集（TTD）**：`5,941` 户（违约 `424` 户，坏账率 `7.14%`）；
- **候选核心特征（7 个）**：`tax_burden_12m`（近 12 个月综合税负率）、`income_level_12m`（收入负债杠杆率 = `loan_mean_12m / income_sum_12m`）、`income_trend_3m_12m`（近 3 月回款占近 12 月比重）、`income_months_12m`（近 12 个月有效回款月数）、`year`（企业经营年限）、`tax_sum_12m_industry_pct`（近 12 个月纳税额行业内百分位排名）、`income_sum_12m_industry_pct`（近 12 个月回款额行业内百分位排名）。

比率型指标使用负数哨兵码独立表达缺失语义：`-999` 表示双缺失（无回款/无贷款或无本行流水）、`-998` 表示有贷无回款、`-997` 表示有回款无贷款（参见 {doc}`../data/indicator_practice`）。所有数据均为合成数据，不含任何真实客户信息，也不含事后泄露字段或敏感个人属性。
:::

### 2.1 指标自动分箱与业务判别

#### 2.1.1 自动分箱策略

实务中常优先采用**有监督单调分箱**（如 `kivi.binning.monotonic_edges`），将最多 5 个常规数值分箱与负数哨兵码（`-999`、`-998`、`-997`）独立分箱，确保常规区间内各箱 `WOE`（或违约率）严格单调；同时记录因全缺失或单一取值导致分箱失败的字段（`fault_cols`）以便单独核查。

以下两表分别展示 `tax_burden_12m` 与 `income_level_12m` 在 KGB 训练集（`n = 9,835`）上的自动单调分箱结果（WOE 按 $\ln(\text{Bad\%}/\text{Good\%})$ 定义，**WOE 越大代表风险越高**）：

**表 1：`tax_burden_12m`（近 12 个月综合税负率）单调分箱结果（总 IV = `0.3867`）**

| 分箱区间 (`bin`) | 正常户 (`non_event`) | 违约户 (`event`) | 合计 (`total`) | 违约率 (`event_rate`) | WOE | IV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `-999.0`（无本行回款流水） | 336 | 18 | 354 | 5.08% | +0.1416 | 0.0008 |
| `(-inf, 0.0215]` | 418 | 57 | 475 | 12.00% | +1.0759 | 0.0925 |
| `(0.0215, 0.0301]` | 2,657 | 187 | 2,844 | 6.58% | +0.4145 | 0.0602 |
| `(0.0301, 0.0336]` | 1,822 | 74 | 1,896 | 3.90% | -0.1353 | 0.0033 |
| `(0.0336, 0.0376]` | 1,826 | 70 | 1,896 | 3.69% | -0.1931 | 0.0066 |
| `(0.0376, inf]` | 2,339 | 31 | 2,370 | 1.31% | -1.2552 | 0.2234 |

**表 2：`income_level_12m`（收入负债杠杆率）单调分箱结果（总 IV = `0.2353`）**

| 分箱区间 (`bin`) | 正常户 (`non_event`) | 违约户 (`event`) | 合计 (`total`) | 违约率 (`event_rate`) | WOE | IV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `-999.0`（双缺失：无贷无回款） | 147 | 4 | 151 | 2.65% | -0.5358 | 0.0035 |
| `-998.0`（有贷无回款） | 189 | 14 | 203 | 6.90% | +0.4656 | 0.0056 |
| `-997.0`（有回款无贷款） | 3,633 | 149 | 3,782 | 3.94% | -0.1255 | 0.0057 |
| `(-inf, 0.0631]` | 1,127 | 13 | 1,140 | 1.14% | -1.3940 | 0.1257 |
| `(0.0631, 0.121]` | 2,185 | 94 | 2,279 | 4.12% | -0.0778 | 0.0014 |
| `(0.121, 0.173]` | 1,074 | 66 | 1,140 | 5.79% | +0.2788 | 0.0102 |
| `(0.173, 0.287]` | 790 | 65 | 855 | 7.60% | +0.5707 | 0.0369 |
| `(0.287, inf]` | 253 | 32 | 285 | 11.23% | +1.0007 | 0.0463 |

可以看到：在剔除哨兵码后，综合税负率越高违约率越低（`12.00% → 1.31%`），收入负债杠杆率越高违约率越高（`1.14% → 11.23%`），且 `-998`（有贷无回款，违约率 `6.90%`）的风险显著高于 `-997`（有回款无贷款，违约率 `3.94%`），印证了拆分缺失语义的业务必要性。

#### 2.1.2 分箱效果分析要点

**一、分箱单调性校验**

分箱 `WOE` 趋势应尽量保持单调；若呈现 U 型或倒 U 型非单调分布，必须确认拐点具备明确经济含义，且警惕未来样本漂移导致拐点偏移的风险：

1. **单调递增**：
   - 如收入负债杠杆率 `income_level_12m` 的违约率从 `1.14%` 递增至 `11.23%`（对应 `WOE` 从 `-1.39` 递增至 `+1.00`），符合业务直觉；
   - 若出现相邻分箱得分相同，应合并分箱或重新切分。
2. **单调递减**：
   - 如企业经营年限 `year` 或综合税负率 `tax_burden_12m` 的风险随数值增大单调下降，符合业务直觉。
3. **先增后减（倒 U 型）**：
   - 如企业主年龄等特定人口属性指标，需重点确认峰值区间是否符合经验直觉，并评估拐点稳定性。
4. **先减后增（U 型）**：判别原则同先增后减。

**二、分箱业务合理性与区分能力**

1. **审慎处理空箱得分**：客户某项指标缺失（`NaN`）意味着信息不足，从审慎原则出发空箱分值不宜过高；
2. **区分比率型指标的缺失语义**：如上表 `income_level_12m`（`loan_mean_12m / income_sum_12m`），必须区分 `-998`（有贷无回款，高风险）与 `-997`（有回款无贷款，低风险）；
3. **周期匹配**：在长周期指标上应匹配长周期的违约观察口径；
4. **警惕双义性规模指标**：单纯的「回款绝对额高」或「贷款总额高」在不同行业之间量纲差异巨大（如批发业与零售业），通常应改用比率类指标或行业内百分位排名替代纯规模指标；
5. **同族指标口径统一**：同类衍生指标（如近 3/6/12 个月）的分箱切分方向与赋分逻辑不应相互冲突。

#### 2.1.3 原始值转换为 WOE / 分箱分值

完成分箱后，需将每条样本的原始数值映射为对应分箱的 `WOE` 值（直接输入逻辑回归）或归一化 `0–100` 的单指标分箱分值（高分低风险，便于业务直观核验）。以下展示 KGB 训练集前 5 户企业的映射前后对照：

**原始指标数值示例（前 5 户）：**

| `uuid` | `year` | `income_months_12m` | `income_level_12m` | `tax_burden_12m` | `income_trend_3m_12m` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `D00000` | 4.5 | 10 | -997.0000 | 0.0336 | 0.2821 |
| `D00004` | 3.2 | 12 | 0.0942 | 0.0291 | 0.2851 |
| `D00005` | 3.3 | 9 | -997.0000 | 0.0462 | 0.3211 |
| `D00007` | 10.0 | 12 | -997.0000 | 0.0455 | 0.2490 |
| `D00009` | 9.2 | 12 | 0.0893 | 0.0319 | 0.2438 |

**映射后的 WOE 值（左）与归一化分箱分值 `0–100`（右，高分低风险）：**

| `uuid` | `year` (WOE / 分) | `income_months_12m` (WOE / 分) | `income_level_12m` (WOE / 分) | `tax_burden_12m` (WOE / 分) | `income_trend_3m_12m` (WOE / 分) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `D00000` | `+0.0903` / `57.0` | `+0.0298` / `54.4` | `-0.1255` / `47.0` | `-0.1931` / `54.4` | `-0.2030` / `100.0` |
| `D00004` | `+0.0903` / `57.0` | `-0.3178` / `100.0` | `-0.0778` / `45.0` | `+0.4145` / `28.4` | `-0.2030` / `100.0` |
| `D00005` | `+0.0903` / `57.0` | `+0.3235` / `15.9` | `-0.1255` / `47.0` | `-1.2552` / `100.0` | `-0.2030` / `100.0` |
| `D00007` | `-0.3688` / `100.0` | `-0.3178` / `100.0` | `-0.1255` / `47.0` | `-1.2552` / `100.0` | `-0.1888` / `98.3` |
| `D00009` | `-0.3688` / `100.0` | `-0.3178` / `100.0` | `-0.0778` / `45.0` | `-0.1353` / `52.0` | `-0.1888` / `98.3` |

### 2.2 单变量区分能力分析

将指标映射为 WOE 后，在 KGB 训练集（`n = 9,835`）上对每个候选变量单独评估哨兵码/特殊值占比、**IV**、**KS** 与 **AUC**（全部 7 个变量 IV 均大于 `0.02`，达到候选入模门槛）：

| 序号 | 变量名 (`var_name`) | 哨兵码占比 | IV | KS | AUC |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | `tax_burden_12m` | 3.60% | 0.3867 | 0.2366 | 0.6586 |
| 2 | `tax_sum_12m_industry_pct` | 0.00% | 0.2496 | 0.2139 | 0.6362 |
| 3 | `income_level_12m` | 42.05% | 0.2353 | 0.1597 | 0.6139 |
| 4 | `income_sum_12m_industry_pct` | 0.00% | 0.1915 | 0.1869 | 0.6187 |
| 5 | `year` | 0.00% | 0.0823 | 0.1173 | 0.5763 |
| 6 | `income_months_12m` | 0.00% | 0.0728 | 0.1102 | 0.5742 |
| 7 | `income_trend_3m_12m` | 3.60% | 0.0667 | 0.1121 | 0.5654 |

### 2.3 指标人工重分箱

自动等频分箱结果未必完全贴合业务切点，且可能出现统计抖动导致的局部非单调。下图对比企业经营年限 `year` 的**等频自动分箱**（切点 `2.4, 3.8, 5.4, 7.7` 年，在 `(3.8, 5.4]` 与 `(5.4, 7.7]` 之间出现 `WOE` 从 `-0.16` 反弹至 `-0.12` 的非单调波动，IV = `0.0626`）与按业务习惯切分的**人工单调重分箱**（切点 `1, 2, 5, 8` 年，`WOE` 严格单调递减 `+0.68 → +0.32 → +0.01 → -0.10 → -0.43`，IV 提升至 **`0.0728`**）：

:::{figure} ../img/score_card/mon_rebin.png
:width: 780px
:align: center
:alt: 企业经营年限year等频自动分箱与业务人工单调重分箱WOE对比图

企业经营年限（`year`）等频自动分箱与人工单调重分箱对比（KGB 训练集 `n = 9,835`）
:::

:::{important}
重分箱修改了变量的切分边界与各箱 WOE 值之后，**必须重新执行一次特征值映射转换**，确保后续相关性检验与模型拟合使用的是最新的重分箱映射结果。
:::

### 2.4 特征筛选与多变量拟合

#### 2.4.1 相关性筛选（Pearson 与 Spearman）

建模前应剔除高度相关的冗余指标（经验相关系数阈值通常设在 `0.6`～`0.8` 之间，组内保留 IV/KS 更高或业务解释更强的变量）。下表为 7 个候选特征 WOE 值在 KGB 训练集上的 Pearson 相关系数矩阵（列名缩写：`tax_burden` = `tax_burden_12m`，`tax_pct` = `tax_sum_12m_industry_pct`，`inc_level` = `income_level_12m`，`inc_pct` = `income_sum_12m_industry_pct`，`inc_mon` = `income_months_12m`，`inc_trend` = `income_trend_3m_12m`）：

| 变量 | `tax_burden` | `tax_pct` | `inc_level` | `inc_pct` | `year` | `inc_mon` | `inc_trend` | `target` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tax_burden` | 1.0000 | 0.7203 | 0.4731 | 0.5983 | 0.0193 | 0.0328 | 0.0111 | 0.1174 |
| `tax_pct` | 0.7203 | 1.0000 | 0.4842 | **0.9236** | 0.0101 | 0.3057 | 0.0516 | 0.0993 |
| `inc_level` | 0.4731 | 0.4842 | 1.0000 | 0.4396 | 0.0006 | 0.2086 | 0.0231 | 0.0893 |
| `inc_pct` | 0.5983 | **0.9236** | 0.4396 | 1.0000 | 0.0018 | 0.3493 | 0.0449 | 0.0877 |
| `year` | 0.0193 | 0.0101 | 0.0006 | 0.0018 | 1.0000 | 0.0117 | 0.0275 | 0.0620 |
| `inc_mon` | 0.0328 | 0.3057 | 0.2086 | 0.3493 | 0.0117 | 1.0000 | 0.2795 | 0.0566 |
| `inc_trend` | 0.0111 | 0.0516 | 0.0231 | 0.0449 | 0.0275 | 0.2795 | 1.0000 | 0.0566 |
| `target` | 0.1174 | 0.0993 | 0.0893 | 0.0877 | 0.0620 | 0.0566 | 0.0566 | 1.0000 |

> `Spearman` 秩相关系数是非参数单调性度量，不假设正态分布；当存在极端值或非线性单调关系时，可结合 Spearman 矩阵交叉核验（上述样本中 `tax_sum_12m_industry_pct` 与 `income_sum_12m_industry_pct` 的 Spearman 相关系数同样高达 **`0.9209`**，`tax_burden_12m` 与 `tax_sum_12m_industry_pct` 为 `0.7408`，存在明显冗余）。

#### 2.4.2 多重共线性检验（VIF）

使用方差膨胀因子（VIF）度量多变量共线性：一般认为 $\text{VIF} > 10$ 存在严重共线性，生产评分卡建议将全部入模变量控制在 $\text{VIF} < 5$（更严格时 `< 3`）。

使用 `kivi.selection.vif` 对 7 个 WOE 特征逐步剔除最高 VIF 变量的迭代轨迹如下：

| 特征 (`feature`) | Step 1 | Step 2（最终通过） |
| :--- | ---: | ---: |
| `tax_burden_12m` | 2.5068 | 1.8395 |
| `tax_sum_12m_industry_pct` | **9.8378** | —（剔除） |
| `income_level_12m` | 1.3924 | 1.3852 |
| `income_sum_12m_industry_pct` | 7.3919 | 1.9275 |
| `year` | 1.0016 | 1.0015 |
| `income_months_12m` | 1.3499 | 1.3414 |
| `income_trend_3m_12m` | 1.0934 | 1.0930 |

仅剔除最高 VIF 的 `tax_sum_12m_industry_pct`（`9.8378`）后，剩余 6 个特征的 VIF 全部降至 `2.0` 以下（最大值 `1.9275`）。

:::{caution}
**工程排坑提示（VIF 计算务必包含常数项）**：以归一化 `0–100` 正向分箱分值矩阵为例，企业经营年限 `year` 与其余所有特征的 Pearson 相关系数均不超过 `0.0275`，其真实 VIF 为 **`1.00`**。但若在未添加常数项（`sm.add_constant(X)`）且关闭标准化（`standardize=False`，注：`statsmodels <= 0.14` 默认行为）的情况下直接调用 `variance_inflation_factor`，无截距回归会把所有非零均值特征的 VIF 虚高放大，导致误删完全独立的有效变量：

| 特征 | 未加常数项 (`standardize=False`) | 显式 `sm.add_constant`（真实值） |
| :--- | ---: | ---: |
| `year` | **5.59**（误报共线性！） | **1.00** |
| `income_months_12m` | **5.53** | 1.35 |
| `income_trend_3m_12m` | **6.88** | 1.09 |
| `income_level_12m` | **6.80** | 1.39 |
| `tax_burden_12m` | **10.59** | 2.51 |
| `income_sum_12m_industry_pct` | **21.72** | 7.39 |
| `tax_sum_12m_industry_pct` | **33.19** | 9.83 |

因此在生产代码中计算 VIF 时，建议直接使用内置中心化/截距项的 `kivi.selection.vif`，或在调用 `statsmodels` 时显式执行 `sm.add_constant(X)`（或确认 `statsmodels >= 0.15` 默认 `standardize=True`）。
:::

#### 2.4.3 多变量逻辑回归拟合与符号检验

为直观展示多重共线性对系数符号与显著性的破坏作用，先列出**未剔除冗余变量前的 7 特征全量初拟合**统计汇总：

| 变量 | 系数 (`coef`) | 标准误 (`std err`) | $z$ 统计量 | $P > \lvert z \rvert$ | 95% 置信区间 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `const` | -3.0691 | 0.053 | -58.283 | 0.000 | `[-3.172, -2.966]` |
| `tax_burden_12m` | 0.9533 | 0.135 | 7.064 | 0.000 | `[0.689, 1.218]` |
| `tax_sum_12m_industry_pct` | **-0.2871** | 0.304 | -0.944 | 0.345 | `[-0.883, 0.309]` |
| `income_level_12m` | 0.3683 | 0.126 | 2.916 | 0.004 | `[0.121, 0.616]` |
| `income_sum_12m_industry_pct` | 0.1708 | 0.303 | 0.565 | 0.572 | `[-0.422, 0.764]` |
| `year` | 0.9932 | 0.166 | 5.974 | 0.000 | `[0.667, 1.319]` |
| `income_months_12m` | 0.6637 | 0.219 | 3.035 | 0.002 | `[0.235, 1.092]` |
| `income_trend_3m_12m` | 0.7502 | 0.191 | 3.930 | 0.000 | `[0.376, 1.124]` |

:::{warning}
**回归系数符号一致性原则**：
- 当输入为指标的 **WOE 值**（按 $\ln(\text{Bad\%}/\text{Good\%})$ 定义）时，所有入模变量回归系数均应为**正数**；
- 当输入为 **WOE-Score（高分代表低风险）** 时，所有入模变量回归系数均应为**负数**。

在 7 特征初拟合中，`tax_sum_12m_industry_pct` 因与 `income_sum_12m_industry_pct` 强共线（$r = 0.9236$）出现**负系数**且不显著；按 VIF 剔除 `tax_sum_12m_industry_pct` 后，`income_sum_12m_industry_pct` 的系数也转为 `-0.0709`（$p = 0.656$）。继续剔除后得到最终 **5 特征稳定评分卡模型**：
:::

**最终 5 特征逻辑回归模型汇总（KGB 训练集 `n = 9,835`）：**

| 变量 | 系数 (`coef`) | 标准误 (`std err`) | $z$ 统计量 | $P > \lvert z \rvert$ | 95% 置信区间 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `const` | -3.0689 | 0.053 | -58.310 | 0.000 | `[-3.172, -2.966]` |
| `tax_burden_12m` | 0.8647 | 0.102 | 8.479 | 0.000 | `[0.665, 1.065]` |
| `year` | 0.9891 | 0.166 | 5.955 | 0.000 | `[0.664, 1.315]` |
| `income_trend_3m_12m` | 0.7552 | 0.191 | 3.954 | 0.000 | `[0.381, 1.129]` |
| `income_months_12m` | 0.5984 | 0.197 | 3.037 | 0.002 | `[0.212, 0.984]` |
| `income_level_12m` | 0.3506 | 0.124 | 2.828 | 0.005 | `[0.108, 0.594]` |

全部 5 个入模特征系数均严格为正且高度显著（$p \le 0.005$），所有 VIF 均低于 `2.0`。

### 2.5 模型评估与可解释性审查

#### 2.5.1 排序与区分度指标（ROC / AUC / KS / Recall）

在放款训练集（KGB，`n = 9,835`）上，最终 5 特征评分卡取得 `AUC = 0.7064`、`KS = 0.3010`；在全量申请验证集（TTD，`n = 5,941`，含未被拒绝的潜在高风险客群）上取得 **`AUC = 0.7432`、`KS = 0.3757`**（在按风险降序排列的前 `39.2%` 客群处达到最大区分间隔）：

:::{figure} ../img/score_card/roc.png
:width: 760px
:align: center
:alt: 逻辑回归评分卡ROC曲线与KS区分度曲线，TTD验证集AUC=0.7432，KS=0.3757

逻辑回归评分卡 ROC 与 K-S 曲线（TTD 全量验证集 AUC = 0.7432，KS = 0.3757；KGB 训练集 AUC = 0.7064，KS = 0.3010）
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
4. 重点核验**全量字段均为哨兵码/零值时客户的默认得分**及其在总体分数分布中的位置——在本评分卡中，若某企业三项比率均触发 `-999` 哨兵码、经营年限与有效回款月数为 `0`，其总分为 **`546.6` 分**，稳居全量分布最低五分位区间（`≤ 565` 分）内，避免信息空白客户获得虚高分数。

### 2.6 模型的分数映射与权重转换

#### 2.6.1 概率对数映射（PDO 标准评分卡）

基于第 1.2 节的公式 $\text{Score} = A - B \ln(\text{Odds})$，设定基准分 `base_score = 600`、基准好坏比 `base_odds = 20`（即好坏比 `20:1`，对应违约概率约 `4.76%`）、`PDO = 40`（好坏比每翻倍加 40 分），生成标准整数评分卡（部分分箱示例）：

| 变量 | 分箱区间 (`bin`) | WOE | 对应分值 (`points`) |
| :--- | :--- | ---: | ---: |
| `tax_burden_12m` | `-999.0` | +0.14 | 113.78 |
| `tax_burden_12m` | `(-inf, 0.0215]` | +1.08 | 67.16 |
| `tax_burden_12m` | `(0.0215, 0.0301]` | +0.41 | 100.16 |
| `tax_burden_12m` | `(0.0301, 0.0336]` | -0.14 | 127.60 |
| `tax_burden_12m` | `(0.0336, 0.0376]` | -0.19 | 130.48 |
| `tax_burden_12m` | `(0.0376, inf]` | -1.26 | 183.48 |
| `income_level_12m` | `-999.0` | -0.54 | 131.68 |
| `income_level_12m` | `-998.0` | +0.47 | 111.42 |
| `income_level_12m` | `-997.0` | -0.13 | 123.38 |
| `income_level_12m` | `(-inf, 0.0631]` | -1.39 | 149.05 |
| `income_level_12m` | `(0.0631, 0.121]` | -0.08 | 122.42 |
| `income_level_12m` | `(0.121, 0.173]` | +0.28 | 115.20 |
| `income_level_12m` | `(0.173, 0.287]` | +0.57 | 109.30 |
| `income_level_12m` | `(0.287, inf]` | +1.00 | 100.60 |

映射后，在 TTD 全量验证集（`n = 5,941`）上：

- **总体信用分均值**：**`605.7`** 分，区间 **`[448, 736]`**（KGB 训练集均值 `620.4` 分，区间 `[462, 736]`）；
- **好坏客户分布**：正常履约客户均值 **`608.5`** 分，违约客户均值 **`568.8`** 分，均值差距 **`39.7`** 分；
- **排序一致性**：线性 PDO 映射严格保序，分数评估的 `AUC = 0.7432`、`KS = 0.3757` 与原始预测概率完全一致；五等分违约率自低分段至高分段呈 **`17.80% → 8.75% → 4.80% → 2.95% → 1.35%`** 严格单调下降（最低五分位 Lift = **`2.49×`**）。

::::{div} doc-figure-pair
:::{figure} ../img/score_card/score_dist.png
:align: center
:alt: TTD全量验证集好坏客户PDO信用分分布直方图

映射后的信用分好坏客户分布（TTD 均值 `605.7`，范围 `[448, 736]`）
:::

:::{figure} ../img/score_card/score_roc.png
:align: center
:alt: 映射后信用分数的ROC曲线与五等分违约率阶梯图

映射后分数的 ROC 曲线与五等分违约率（`AUC = 0.7432`, `KS = 0.3757`）
:::
::::

#### 2.6.2 权重分数线性映射

在多层子模型架构或专家加权评分卡中，也可将各指标经过 WOE 转换后的 `0–100` 分值与对应权重向量（由逻辑回归标准化系数、AHP 层次分析或业务专家标定得到）加权求和，再线性缩放至目标分数区间（如 `[300, 700]` 或 `[300, 850]`）。

## 3. 工程实务要点总结

1. **入模指标数量**：受限于逻辑回归线性结构与业务可解释性要求，单个评分卡模型通常纳入 **5～30 个** 核心变量；
2. **样本切分规范**：严格划分 **训练集（Train）**、**同时间测试集（Test）** 与 **跨时间验证集（OOT）**，严防信息泄露；
3. **总模型与子模型结构**：针对小微企业多数据源、覆盖率参差不齐的特点，建议拆分为「基础工商、流水存款、税票经营、征信负债、关联风险」等子模型，再按数据可用性动态加权汇聚为总模型分。

## 4. 配套 `kivi` 评分卡端到端实操示例

以下脚本复现本文全部指标，直接使用仓库 `scripts/sme_end_to_end_demo.py` 中的合成小微企业面板数据，完成单调分箱、WOE 编码、VIF 共线性剔除、逻辑回归拟合与标准 PDO 评分卡构建（完整教程请参阅 [kivi 评分卡指南](https://gchensy.github.io/kivi/zh/user_guide/scorecard.html)）：

```python
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from kivi.binning import cut, monotonic_edges
from kivi.metrics import ks, roc_auc
from kivi.scorecard import points_table, woe_to_points
from kivi.selection import logistic_regression, vif
from kivi.woe import woe_table, woe_transform

# 1. 加载与全书一致的合成小微企业面板数据（SEED = 20240630）
sys.path.insert(0, str(Path("scripts").resolve()))
import sme_end_to_end_demo as demo

rng = np.random.default_rng(demo.SEED)
ent_dev, acc_dev, loan_dev = demo.make_dwd(20_000, "2023-12-31", rng, drift=0.0, prefix="D")
ent_oot, acc_oot, loan_oot = demo.make_dwd(8_000, "2024-06-30", rng, drift=0.25, prefix="O")
ads_dev = demo.build_ads(demo.build_dws(ent_dev, acc_dev, loan_dev))

incumbent = demo.sigmoid(
    -3.0 - 0.8 * ads_dev["_health"] + rng.normal(0, 0.6, len(ads_dev)) + 0.5 * ads_dev["_hidden"]
)
ads_dev["approved"] = incumbent < np.quantile(incumbent, 0.70)
is_train = rng.random(len(ads_dev)) < 0.7
kgb = ads_dev[ads_dev["approved"] & is_train].reset_index(drop=True)
ttd = ads_dev[~is_train].reset_index(drop=True)
y_kgb, y_ttd = kgb["target"].astype(int), ttd["target"].astype(int)

# 2. 单调分箱与 WOE 映射（哨兵码 -999/-998/-997 独立成箱）
edges, tables, iv = {}, {}, {}
for col in demo.FEATURES:
    edges[col] = monotonic_edges(kgb[col], y_kgb, max_bins=5, special=demo.SPECIAL, min_bin_share=0.05)
    tables[col] = woe_table(cut(kgb[col], edges[col], special=demo.SPECIAL), y_kgb)
    iv[col] = float(tables[col]["iv"].sum())

def to_woe(frame: pd.DataFrame, cols) -> pd.DataFrame:
    return pd.DataFrame(
        {c: woe_transform(cut(frame[c], edges[c], special=demo.SPECIAL), tables[c], unseen=0.0) for c in cols},
        index=frame.index,
    ).astype(float)

# 3. 逐步剔除 VIF > 5 与系数非正/不显著变量
selected = sorted(demo.FEATURES, key=lambda c: -iv[c])
woe_kgb = to_woe(kgb, selected)
while True:
    v = vif(woe_kgb[selected])
    if v.max() <= 5 or len(selected) <= 2:
        break
    selected.remove(v.idxmax())
print("VIF:\n", v.round(4))

while True:
    lr = logistic_regression(woe_kgb[selected], y_kgb)
    bad = lr.drop("intercept").query("coef <= 0 or p_value > 0.05")
    if bad.empty or len(selected) <= 2:
        break
    selected.remove(bad["p_value"].idxmax())

coefs, intercept = lr.loc[selected, "coef"], float(lr.loc["intercept", "coef"])
print(lr[["coef", "se", "z", "p_value"]].round(4))

# 4. 生成 PDO 评分卡对照表并验证全量申请集 TTD 效果（Base=600, Odds0=20:1, PDO=40）
card_table = points_table({c: tables[c] for c in selected}, coefs, intercept, pdo=40, base_score=600, base_odds=20)
score_ttd = woe_to_points(to_woe(ttd, selected), coefs, intercept, pdo=40, base_score=600, base_odds=20).sum(axis=1)
print(card_table.head(6).round(2))
print(f"TTD AUC={roc_auc(-score_ttd, y_ttd):.4f}, KS={ks(-score_ttd, y_ttd):.4f}, "
      f"均值={score_ttd.mean():.1f}, 区间=[{score_ttd.min():.0f}, {score_ttd.max():.0f}]")
```

## 延伸阅读

- 非线性树模型（GBDT）与 SHAP 可解释性协同：参见 {doc}`gbdt_and_shap`
- 样本选择偏差修正方法：参见 {doc}`reject_inference`
- 模型概率校准、长期中心趋势 CT 与主标尺映射：参见 {doc}`calibration_and_master_scale`
- 上线后 PSI/CSI 与区分度监控：参见 {doc}`../operations/model_monitoring`
