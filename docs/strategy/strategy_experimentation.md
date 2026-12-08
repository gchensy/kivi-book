# 策略实验、A/B 测试与 Swap Set 置换矩阵

> 离线回测指标再亮眼，也无法完全替代真实客群中的线上因果验证——样本选择偏差（拒绝客群无表现）、客群渠道漂移与宏观环境波动都会让纸面收益缩水。本篇系统阐述小微信贷风控策略迭代的标准闭环：**冠军-挑战者（Champion-Challenger）A/B 实验设计、Swap Set 置换矩阵定量拆解、放水测试（Swap-in）边界与灰度熔断机制**。

## 1. 为什么风控策略迭代必须依托线上实验

信贷风控策略（新规则上线、模型版本升级、Cut-off 阈值调优、额度矩阵迭代）面临三类独特的验证难题：

1. **反馈强滞后**：电商点击率几小时即见分晓，而信贷违约表现需观察 `FPD`（1～2 个月）乃至 `MOB6–MOB12` 才能定型；
2. **单边观测截断**：被策略拒绝的客户不会产生还款表现，离线对比新旧策略时只能精确计算「原本通过、新策略拒绝（Swap-out）」客群的真实坏账率，却无法直接观测「原本拒绝、新策略放行（Swap-in）」客群的真实坏账率；
3. **不可逆资损风险**：策略放宽若触发黑产口子套利，短时间内即可造成难以挽回的大额坏账，必须借助严格的小流量灰度实验控损。

## 2. 冠军-挑战者（Champion-Challenger）实验设计

**冠军策略（Champion）**代表当前线上稳定运行的主策略，承担绝大多数流量（如 80%～95%）；**挑战者策略（Challenger）**代表拟验证的新模型、新规则或新阈值，分配受控小流量（如 5%～20%）。

```mermaid
flowchart LR
    IN["实时进件流量"] --> HASH["确定性哈希分流<br/>Hash(统一社会信用代码 / 实控人证件号)"]
    HASH -- "85% 主流量" --> CHAMP["冠军策略（Champion）<br/>线上基准模型与规则"]
    HASH -- "10% 实验流量" --> CHAL["挑战者策略（Challenger）<br/>新模型 / 新阈值 / 新规则"]
    HASH -- "5% 探索流量（可选）" --> SWAPIN["受控放水组（Swap-in）<br/>次优边缘客群风险摸底"]

    CHAMP --> LOG["双路影子打分 + 决策留痕落库"]
    CHAL --> LOG
    SWAPIN --> LOG

    LOG --> MON["分阶段观测<br/>T+1 通过率/件均 → M1 FPD → MOB6/12 Vintage"]
    MON -- "风险达标且净收益提升" --> PROMOTE["灰度放量至 100% 晋升新冠军"]
    MON -- "触发熔断红线" --> ROLLBACK["一键切回原冠军策略"]
```

### 2.1 实验设计四大铁律

1. **客户级确定性分流（严禁按单次请求随机）**：必须基于企业统一社会信用代码或实控人身份证号做稳定哈希分流，确保同一企业重复申请或跨产品进件始终落入同一实验桶，杜绝「反复刷单蹭进宽松桶」的串组污染；
2. **正交分层与同质性检验（A/A 校验）**：实验启动前先校验冠军组与挑战者组在渠道、行业、企业规模、开票额与 A 卡分上的分布一致（PSI `< 0.02`），避免渠道结构差异扭曲结论；
3. **双路影子打分（Shadow Scoring）**：每笔进件无论实际走冠军还是挑战者执行决策，决策引擎均同步计算并落库另一套策略的模拟结果，为事后构造完整的 **Swap Set 置换矩阵** 提供精确数据底座；
4. **样本量与统计显著性核算**：在低违约率（如 `2%～4%`）场景下，若需在显著性水平 $\alpha = 0.05$、检验效能 $1 - \beta = 0.80$ 下检验 `0.5%` 的不良率绝对降幅，单组至少需要数千笔放款样本，切忌在仅几十笔逾期样本时仓促下结论。

## 3. Swap Set（置换矩阵）定量评估方法

当用新模型/新策略（Challenger）替换旧模型/旧策略（Champion）时，所有历史或实验申请样本按两套策略的通过/拒绝结论自然落入 $2 \times 2$ 的**置换矩阵（Swap Set）**：

| 冠军策略（旧） \ 挑战者策略（新） | 新策略：**通过（Approve）** | 新策略：**拒绝（Reject）** |
| :--- | :--- | :--- |
| **旧策略：通过（Approve）** | **Keep-in（共同通过）**<br/>双方均认可的稳健客群 | **Swap-out（新策略剔除）**<br/>旧放新拒：具备真实贷后表现 |
| **旧策略：拒绝（Reject）** | **Swap-in（新策略捞回）**<br/>旧拒新放：需借实验组/放水组验证真实坏账率 | **Keep-out（共同拒绝）**<br/>双方均拦截的高危客群 |

### 3.1 核心判别指标与盈亏平衡点

评估新策略是否真正优于旧策略，核心不是比较全量总体均值，而是**直接对决 `Swap-in` 与 `Swap-out` 两个增量象限**：

1. **同等通过率对决（等量置换）**：调节新策略切点使 `Swap-in` 与 `Swap-out` 人数/金额相当，若 $\text{BadRate}_{\text{Swap-in}} < \text{BadRate}_{\text{Swap-out}}$，则证明新策略在不损失业务规模的前提下实现了纯粹的风险质量净提升；
2. **边际盈亏平衡坏账率（Break-even Bad Rate）**：对于单纯扩量（仅新增 `Swap-in` 放款）或收紧（仅剔除 `Swap-out` 客群），须将其边际预期违约率与产品单户净收益覆盖极限对比：

$$
\text{Break-even PD} \approx \frac{\text{单笔净息差收益（利息收入 − 资金成本 − 变动营销/数据成本）}}{\text{违约损失率 } LGD \times \text{敞口系数} + \text{违约损失息差}}
$$

只有当 `Swap-in` 客群的实际观测不良率**显著低于**边际盈亏平衡违约率（并留出宏观波动安全垫）时，放宽策略才创造真实经济利润；反之，凡实际不良率高于盈亏平衡点的 `Swap-out` 拦截均属于高价值止损。

## 4. 放水测试组（Swap-in Exploration）的合规与风控边界

为解决拒绝推断（参见 {doc}`../modeling/reject_inference`）与策略下沉缺乏真实坏样本标签的难题，成熟机构常在受控额度内开设小比例**放水测试组（随机抽样通过边缘拒件）**，但必须严守四条红线：

- **严禁放行反欺诈与监管禁入红线**：仅对「信用评分临界灰区」或「软性查询/规模阈值」做受控放行；涉黑名单、司法失信、伪冒欺诈、禁入行业与当前实质逾期客户**绝对不参与放水**；
- **严格设置资损预算天花板**：按月限定放水组最大放款总敞口（如不超过当月总放款的 `1%～3%`）与单户降额上限（如给予正常额度的 `30%～50%`）；
- **事前设定自动熔断阈值**：密切追踪放水组 `FPD7` / `FPD30` 与多头激增异常，一旦超出预设容忍度立即自动关停测试池。

## 5. 使用 `kivi` 执行阈值扫描与 Swap Set 分析

以下代码演示如何直接调用配套开源库 `kivi.strategy` 完成切点收益扫描与新旧评分卡的 Swap Set 置换矩阵对比：

```python
import numpy as np
from kivi.datasets import make_applications
from kivi.strategy import cutoff_table, swap_set

# 1. 构造模拟已放款样本及冠军/挑战者两版违约风险预测（kivi.strategy 约定分数越高风险越高）
apps = make_applications(n_applicants=6_000, include_risk=True, rng=7)
booked = apps.loc[apps["approved"]].reset_index(drop=True)
y = booked["target"].astype(int).to_numpy()

rng = np.random.default_rng(7)
pd_champion = booked["incumbent_pd"].to_numpy()
pd_challenger = np.clip(
    1.0 / (1.0 + np.exp(-(booked["risk"].to_numpy() - 2.3))) + rng.normal(0, 0.005, len(y)),
    1e-4,
    0.99,
)

# 2. 按不同风险切点扫描通过率、坏账率与单笔净收益（每笔正常收益 1.2 万，违约净损失 6.5 万）
ct = cutoff_table(
    pd_challenger,
    y,
    cutoffs=5,
    loss=y * 65_000.0,
    revenue=(1 - y) * 12_000.0,
)
print(ct[["approval_rate", "approved_event_rate", "profit"]])

# 3. 等通过率（均取 75% 分位切点）下对比新旧策略的 Swap Set 四象限坏账率
sw = swap_set(
    pd_champion,
    pd_challenger,
    y,
    current_cutoff=float(np.quantile(pd_champion, 0.75)),
    new_cutoff=float(np.quantile(pd_challenger, 0.75)),
)
print(sw)
```

## 延伸阅读

- 浅层决策树规则挖掘与多规则一致性校验：参见 {doc}`decision_tree_rules`
- 拒绝推断（硬截断与模糊展开）及 Swap-in 外部验证锚点：参见 {doc}`../modeling/reject_inference`
- 线上拒绝瀑布流与人工推翻（Override）监控：参见 {doc}`../operations/model_monitoring`
- 信贷产品盈利测算与 RAROC 风险定价底线：参见 {doc}`../operations/profitability_analysis`
- 配套 Python 策略分析工具：参阅 [kivi 策略与 Swap Set 指南](https://gchensy.github.io/kivi/zh/user_guide/strategy.html)
