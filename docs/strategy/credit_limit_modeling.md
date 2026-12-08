# 额度模型构建与限额框架

> 在明确额度业务战略（参见 [额度策略与生命周期管理](credit_limit_strategy.md)）后，工程落地的核心是将企业的经营流入流出、纳税稳定性、历史履约、同业授信、流动资产及 A 卡综合评分整合为可解释、可参数化的多模块限额体系。

## 1. 额度模型理论框架与建模方法

### 1.1 四大理论决定因素

小微企业合理授信额度的测算需同时平衡四个约束面：

1. **金融机构自身放款能力**（资金规模、资本充足率与行业集中度限额）；
2. **风险偏好**（容忍不良率与收益覆盖目标）；
3. **客户实际资金需求**（经营周期与旺季备货资金缺口）；
4. **企业实际经营与偿债状况**（真实流水、税票与负债杠杆）。

### 1.2 常见定量建模路径

| 建模方法 | 核心思路 | 业务特点 |
| :--- | :--- | :--- |
| 决策树分段预测（回归 / 分类） | 按风险与经营变量切分叶子节点并赋予区间额度 | 规则直观，天然适配策略矩阵 |
| Softmax 多分类回归 | 预测客户落入各额度档位的概率分布 | 便于离散额度档位审批 |
| 线性回归 | 以收入、资产、负债等直接拟合目标额度 | 经济含义清晰，系数可直接解释边际贡献 |
| 逻辑回归 + 系数映射 | 先估计违约概率 / A 卡评分，再驱动限额乘数 | 银行最主流架构，风控与定价解耦 |

### 1.3 额度业务考量与数据输入

- **业务考量要素**：利率、期限、已用授信、所属行业、企业规模、企业杠杆率、担保与抵质押情况；
- **模型数据输入**：主模型综合分数、各子模型分数（流水/税务/负债/关联）、现有债务程度；
- **可用历史标签**：历史合同金额、执行利率、贷款期限（需核查实际提前还款与展期口径）；
- **效果验证标准**：对比模型输出额度分布与真实放款/履约表现分布的差异，并检验额度与逾期率的负相关单调性。

## 2. 基础流动性限额与最终额度约束

在实际小微经营贷规则引擎中，最基础的「流动资金需求上限 + 取整与阈值约束」计算流如下：

```mermaid
flowchart TB
    subgraph ldzjxqsx["流动资金需求上限"]
        param_amount_in["经营性流入限额参数"] --> amount_jylred["经营性流入限额"]
        val_amount_in["经营性流入金额"] --> amount_jylred
        param_amount_out["经营性流出限额参数"] --> amount_jylced["经营性流出限额"]
        val_amount_out["经营性流出金额"] --> amount_jylced
        param_tax["纳税恢复限额参数"] --> amount_nsed["纳税额度"]
        val_tax["纳税金额"] --> amount_nsed

        amount_jylred -- "min" --> amount_flow["流入流出取小"]
        amount_jylced -- "min" --> amount_flow
        amount_flow -- "max" --> amount_ldzjxqsx["流动资金需求上限"]
        amount_nsed -- "max" --> amount_ldzjxqsx
    end

    subgraph Amount["最终额度输出"]
        amount_ldzjxqsx --> amount["综合限额"]
        amount -- "按千元取整" --> amount_thousand["取整额度"]
        amount_thousand -- "阈值约束：5万至300万" --> amount_thres["最终授信额度"]
    end
```

## 3. 六大维度综合限额决策架构

针对具备对公流水、税务申报、人行征信与行内历史数据的成熟小微经营贷产品，可将授信额度拆解为三大步骤与**六大限额模块**，最终取六大限额的最小值，并由 A 卡综合分数动态驱动各模块限额参数：

1. **流动资金限额**：综合经营性流入（剔除回流）、经营性流出（剔除回流）与纳税还原额度；
2. **新增流动资金空间**：结合对公交易规模、活期流动资产及现有未结清贷款余额扣除已有负债占用；
3. **稳定性与同业锚定**：引入纳税稳定性限额、历史履约还款乘数限额与同业最大信用授信对比限额。

```mermaid
flowchart LR
    %% 第一部分：经营流动性限额
    subgraph AmountLiquidity["1. 流动性限额"]
        param_amount_in["经营性流入限额参数"] --> amount_jylred["经营性流入限额"]
        val_amount_in["经营性流入（剔除回流）"] --> amount_jylred

        param_amount_out["经营性流出限额参数"] --> amount_jylced["经营性流出限额"]
        val_amount_out["经营性流出（剔除回流）"] --> amount_jylced

        param_tax["纳税恢复限额参数"] --> amount_nsed["纳税还原额度"]
        val_tax["纳税金额"] --> amount_nsed

        amount_jylred -- "min" --> amount_min_liquidity["经营性流入流出限额"]
        amount_jylced -- "min" --> amount_min_liquidity

        amount_min_liquidity -- "max" --> amount_base_liq["流动资金需求基数"]
        amount_nsed -- "max" --> amount_base_liq
        amount_base_liq -- "× 需求系数" --> amount_ldzjxqsx["流动资金需求上限"]
    end

    %% 第二部分：纳税稳定性限额
    subgraph TaxAmount["2. 纳税稳定性限额"]
        val_tax_a["纳税金额 = 0 时"] --> amount_nswdxxe["纳税稳定性限额"]
        param_amount_tax_a["无纳税最大额度参数"] -- "兜底封顶" --> amount_nswdxxe
        val_tax_quant["有效纳税季度数"] -- "分档映射（100万-300万）" --> amount_nswdxxe
    end

    %% 第三部分：对公交易限额
    subgraph TransWithCom["3. 对公交易限额"]
        val_in_com["COM 对公流入金额"] -- "求和" --> com_in["对公流入总额"]
        val_in_gov["GOV 对公流入金额"] -- "求和" --> com_in
        com_in -- "×" --> amount_dgjyxe["对公交易限额"]
        param_amount_in_B["经营性流入限额参数"] -- "×" --> amount_dgjyxe
    end

    %% 第四部分：履约历史限额
    subgraph history_credit["4. 履约历史限额"]
        param_history_mult["限额乘数"] -- "×" --> amount_history_credit_a["履约历史限额 A"]
        val_history_credit["过去一年还款额"] -- "×" --> amount_history_credit_a
        amount_history_credit_a -- "max" --> amount_history_credit["履约历史限额"]
        param_max_credit["基础保底/最大授信参数"] -- "max" --> amount_history_credit
    end

    %% 第五部分：同业对比限额
    subgraph GuildAmount["5. 同业对比限额"]
        val_bank_max_credit["同业最大信用授信"] -- "×2 / 锚定" --> amount_guild["同业授信限额"]
        val_bank_max_credit_zero["无同业记录时兜底"] --> param_max_credit_b["分数额度限额兜底"]
        param_max_credit_b -- "max" --> amount_guild
    end

    %% 第六部分：流动资产净额限额
    subgraph AssetAmount["6. 流动资产限额"]
        val_asset["一年日均活期存款"] -- "折算放大" --> amount_asset_a["流动资产限额 A（扣总贷款余额）"]
        val_loan["未结清贷款总余额"] -- "扣减" --> amount_asset_a
        val_asset -- "折算放大" --> amount_asset_b["流动资产限额 B（扣信用贷余额）"]
        val_credit_loan["未结清非抵质押余额"] -- "扣减" --> amount_asset_b
        amount_asset_a -- "min" --> amount_asset["净流动资产限额"]
        amount_asset_b -- "min" --> amount_asset
    end

    %% 分数参数驱动
    subgraph SCORE["分数额度策略参数"]
        score["A 卡综合分数 Score"] --> param_total_liquidity["流动贷款需求系数"]
        score --> param_score_cap["分数额度天花板"]
        score --> param_amount_tax["无纳税最大额度"]
        param_total_liquidity --> amount_ldzjxqsx
        param_score_cap --> param_max_credit_b
        param_amount_tax --> param_amount_tax_a
    end

    %% 最终额度汇聚
    subgraph Amount["最终额度（六维取小）"]
        amount_ldzjxqsx -- "min" --> final_amount["最终核定额度"]
        amount_nswdxxe -- "min" --> final_amount
        amount_dgjyxe -- "min" --> final_amount
        amount_history_credit -- "min" --> final_amount
        amount_guild -- "min" --> final_amount
        amount_asset -- "min" --> final_amount
    end
```

### 各限额模块设计要点

- **剔除资金回流**：经营性流入与流出计算必须先剥离同名账户互转、关联方对倒与过桥资金，防止虚假流水撑高授信；
- **多维交叉封顶（取 `min`）**：单一维度数据容易被黑产定向包装（如突击刷流水或短期存定期），通过「流动性、纳税稳定性、对公交易、历史履约、同业授信、净流动资产」六维联动取小，可显著抬高造假成本；
- **评分动态联动**：A 卡综合分数不直接凭空吐出额度，而是通过调节**需求系数**、**无纳税上限**与**最大授信天花板**间接控制最终额度，保证业务高度可解释、策略可灰度调参。

## 延伸阅读

- 基础额度测算原理与全生命周期调额策略：参见 {doc}`credit_limit_strategy`
- 小企业经营性贷款模型与规则协同架构：参见 {doc}`sme_loan_strategy`
- A 卡信用评分与分数映射方法论：参见 {doc}`../modeling/scorecard`
