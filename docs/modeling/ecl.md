# 预期信用损失（ECL）与三要素测算

> 在金融信贷领域，预期损失测算是风险定价、拨备计提与资本管理的核心罗盘。本篇系统介绍预期损失（EL）与 IFRS 9 准则下的预期信用损失（ECL）框架，以及 PD、EAD、LGD 三大核心风险参数的定义与测算方法。

## 1. 预期损失核心公式

**预期损失（Expected Loss，EL / ECL）**指银行或金融机构在一定时期内因借款人违约而预期可能遭受的信用损失：

```mermaid
flowchart LR
    subgraph PD_BOX["PD：违约概率（违约的先兆）"]
        PD1["驱动因素<br/>(信用评分 / 现金流 / 负债 / 多头)"]
        PD2["估计方法<br/>(评分卡 / 生存模型 / 迁移矩阵)"]
        PD3["关键口径<br/>(12M vs Lifetime / PIT vs TTC)"]
    end

    subgraph EAD_BOX["EAD：违约风险敞口（潜在最大损失）"]
        EAD1["非循环授信<br/>(未偿本金 + 应付利息)"]
        EAD2["循环授信<br/>(已用余额 + CCF × 未用额度)"]
    end

    subgraph LGD_BOX["LGD：违约损失率（损失的深度）"]
        LGD1["现金流回收<br/>(催收 / 担保 / 抵质押变现)"]
        LGD2["扣减回收成本<br/>(直接诉讼处置 + 间接运营成本)"]
        LGD3["折现与审慎性<br/>(EIR 折现 / 衰退期 Downturn LGD)"]
    end

    EL["预期损失<br/>EL = PD × EAD × LGD"]

    subgraph USE["核心管理应用"]
        U1["风险定价底线"]
        U2["IFRS 9 减值拨备<br/>(多期折现 ECL)"]
        U3["巴塞尔 IRB 资本<br/>与经济资本管理"]
    end

    PD_BOX --> EL
    EAD_BOX --> EL
    LGD_BOX --> EL
    EL --> U1
    EL --> U2
    EL --> U3
```

单期基础计算公式为：

$$
EL = PD \times EAD \times LGD
$$

其中：

- **PD（Probability of Default）**：违约概率；
- **EAD（Exposure at Default）**：违约风险敞口（违约风险暴露）；
- **LGD（Loss Given Default）**：违约损失率。

## 2. 违约概率（PD）：违约的先兆

**违约概率（PD）**衡量客户在未来一定时期内发生违约的可能性，在信贷实务中常界定为客户最终转化为不良资产（如逾期状态达到 `M3+`）的概率。

- **影响维度**：信用评分、收入与现金流状况、资产负债比例、历史履约与多头征信记录等；
- **估计方法**：采用逻辑回归评分卡、统计生存模型或基于历史经验迁移矩阵估算；
- **关键口径**：测算 PD 时须明确违约定义、时间窗长度（如 12 个月 PD 与存续期 Lifetime PD）以及时点特征（PIT 时点违约率 vs TTC 跨周期违约率）。

## 3. 违约风险敞口（EAD）：潜在的最大损失

**违约风险暴露（EAD）**是指债务人发生违约时，预期表内项目与表外项目的风险暴露总额，包括已使用的授信余额、应收未收利息、未使用授信额度的预期提取部分以及可能产生的相关费用。

实务中 EAD 区分两类授信结构：

1. **非循环授信（分期/一次性提款贷款）**：根据巴塞尔协议规定，违约风险暴露不得小于当前已用敞口，故 EAD 通常取当前未偿还本金与应付利息之和；
2. **循环授信（信用卡、循环额度经营贷）**：除表内已用敞口外，还须考虑表外未使用额度的潜在提款，通过**信用转换系数（CCF，$\text{CCF} \ge 0$）**折算为表内等值敞口：

$$
EAD = \text{已用授信余额} + \text{CCF} \times \text{未使用授信额度}
$$

## 4. 违约损失率（LGD）：损失的深度

**违约损失率（LGD）**衡量债务人一旦违约，银行最终无法收回的损失金额占违约时风险敞口总额的比例：

$$
LGD = \frac{\text{潜在或实际损失金额}}{\text{违约时风险敞口总额}} = \frac{\text{违约时风险敞口总额} - \text{可回收资金现值总额}}{\text{违约时风险敞口总额}}
$$

从现金流折现（Workout LGD）视角，基本计算公式为 $LGD = 1 - \text{回收率}$，需综合考量回收金额、清收成本与资金时间价值：

$$
LGD = 1 - \frac{\displaystyle \sum_{t} \frac{\text{回收金额}_t - \text{回收成本}_t}{(1 + r)^t}}{EAD}
$$

三大关键评估要素：

- **回收现金流**：通过构建历史累积回收率表现窗口，动态追踪违约债项的回收轨迹；当累积回收率趋于收敛稳定时，确定回收观察截止点；
- **回收成本**：既涵盖直接成本（清收外包费、诉讼与执行费、抵押物处置费用），也包含间接成本（管理或催收违约债项分摊的通用运营成本）；
- **折现率（$r$）**：反映资金的时间价值，在 IFRS 9 下采用贷款初始确认时的**实际利率（EIR）**折现；在巴塞尔内部评级法（IRB）资本计量中，还需额外测算经济下行周期的**衰退期 LGD（Downturn LGD）**以体现监管审慎性。

## 5. IFRS 9 预期信用损失（ECL）计算

在新金融工具会计准则（IFRS 9 / CAS 22）框架下，金融机构须依据金融资产自初始确认后信用风险的变化将其划分为三个阶段，并结合乐观/基准/悲观等多宏观情景概率加权计量预期信用损失：

| 信用风险阶段 | 典型判定标准 | 减值计量期限 |
| :--- | :--- | :--- |
| **Stage 1（正常阶段）** | 初始确认后信用风险未显著增加（如当前正常或逾期 < 30 天） | 未来 **12 个月**预期信用损失 |
| **Stage 2（风险显著增加 · SICR）** | 信用风险显著增加但尚未发生减值（如逾期 ≥ 30 天兜底红线，或评级显著下迁/PD 相对增幅突破阈值） | **整个存续期（Lifetime）**预期信用损失 |
| **Stage 3（已发生信用减值）** | 已实质违约或发生信用减值（如逾期 ≥ 90 天或五级分类进入不良） | **整个存续期**预期信用损失（$PD = 100\%$） |

多期存续期预期信用损失计算公式如下：

$$
ECL = \sum_{t=1}^{T} EAD_t \cdot PD_t \cdot LGD_t \cdot DF_t
$$

其中 $PD_t = S(t-1) - S(t)$ 为第 $t$ 期的**条件/边际违约概率**（由多期存活曲线 $S(t)$ 差分得到），$DF_t = (1 + \text{EIR})^{-t}$ 为按实际利率计算的折现因子。

:::{tip}
关于多期存活曲线、Stage 划分及 IFRS 9 存续期 ECL 的 Python 工程计算方法，可参考 [kivi 存续期 PD 与预期信用损失指南](https://gchensy.github.io/kivi/zh/user_guide/lifetime.html) 与 [kivi LGD 建模指南](https://gchensy.github.io/kivi/zh/user_guide/lgd.html)。
:::

## 6. 配套 `kivi` 阶段划分与多期 ECL 测算示例

```python
from kivi.lifetime import significant_increase, assign_stages, expected_credit_loss

# 1. 判定信用风险是否显著增加（SICR：相对增幅 >= 2 倍且绝对增幅 >= 2%）并分配 IFRS 9 Stage
sicr = significant_increase(
    probability=[0.01, 0.04, 0.08],
    origination_probability=[0.01, 0.01, 0.02],
    relative=2.0,
    absolute=0.02,
)
stages = assign_stages(sicr, days_past_due=[0, 15, 95])
print("三笔贷款 IFRS 9 阶段划分:", list(stages))

# 2. 计算 3 期存续期折现预期信用损失（二维输入：账户数 × 期数）
ecl = expected_credit_loss(
    probability=[[0.01, 0.015, 0.02]],
    lgd=[[0.45, 0.45, 0.45]],
    ead=[[100_000.0, 70_000.0, 35_000.0]],
    rate=0.06,
)
print(f"3 期存续期折现 ECL = {float(ecl[0]):,.2f} 元")
```

## 延伸阅读

- 违约概率校准、长期中心趋势 CT 与主标尺映射：参见 {doc}`calibration_and_master_scale`
- 基于预期信用损失的产品盈利性与风险定价测算：参见 {doc}`../operations/profitability_analysis`
- 非预期损失（UL）、巴塞尔 IRB 监管资本与 RWA 计量：参见 {doc}`basel_irb_capital`

---

## 参考资料

- [预期损失测算](https://mp.weixin.qq.com/s/QuohS7v1Tfku92xbhyPbyQ)
