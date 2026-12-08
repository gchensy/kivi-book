# 策略、授信额度与反欺诈

聚焦小微信贷决策落地的四大核心战场：小企业经营贷多模型策略编排、基础额度与六维限额模型设计、决策树信贷规则挖掘，以及渠道风控、小微反欺诈、供应链上下游与关联风险图谱传导分析。

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 小企业经营性贷款模型策略
:link: sme_loan_strategy
:link-type: doc

面向普惠小微经营贷的贷前模型与策略协同架构设计及审批决策矩阵落地思路。
:::

:::{grid-item-card} 额度策略与生命周期管理
:link: credit_limit_strategy
:link-type: doc

净利润与营运资金周转基础额度测算、授信初始额度矩阵、贷中动态调额与风险回报矩阵。
:::

:::{grid-item-card} 额度模型构建与限额框架
:link: credit_limit_modeling
:link-type: doc

定量额度建模方法与六大限额模块（流动性、纳税稳定性、对公交易、历史履约、同业对比、流动资产）决策流图。
:::

:::{grid-item-card} 决策树生成信贷规则
:link: decision_tree_rules
:link-type: doc

利用浅层决策树自动挖掘高风险阈值边界、转译为可执行规则代码以及多规则体系概率一致性校验。
:::

:::{grid-item-card} 策略实验与 Swap Set 评估
:link: strategy_experimentation
:link-type: doc

冠军-挑战者（Champion-Challenger）A/B 分流实验、Swap Set 置换矩阵定量拆解、放水边界与灰度熔断。
:::

:::{grid-item-card} 渠道风控管理
:link: channel_risk
:link-type: doc

剖析小微贷款获客渠道生态（直客、助贷、中介收单）与渠道准入、分润考核及黑产隔离策略。
:::

:::{grid-item-card} 小微反欺诈体系
:link: anti_fraud
:link-type: doc

系统总结小微企业信贷常见伪冒、包装、中介团伙欺诈手法与 17 类关键反欺诈排查指标。
:::

:::{grid-item-card} 关联关系与下游客户风险
:link: relationship_graph
:link-type: doc

穿透小微企业股权、担保与上下游核心交易对手，识别下游大客户失信/诉讼引发的信用风险传导。
:::

:::{grid-item-card} 普惠金融关联风险图谱与传导
:link: associated_risk
:link-type: doc

构建普惠金融风险地图，通过图谱可视化揭示关联担保圈、隐性实控人与多跳风险传染路径。
:::
::::

```{toctree}
:hidden:
:maxdepth: 2

sme_loan_strategy
credit_limit_strategy
credit_limit_modeling
decision_tree_rules
strategy_experimentation
channel_risk
anti_fraud
relationship_graph
associated_risk
```
