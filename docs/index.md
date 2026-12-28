---
html_theme.sidebar_secondary.remove: true
---

:::{rst-class} kivi-home
:::

# kivi-book · 中文小微风控业务知识库

:::{div} kivi-lead
系统沉淀面向银行与普惠金融实践的小微企业信用风险管理知识体系——覆盖信贷业务全景、征信/税务/发票与指标工程、评分卡与主标尺评级方法论、授信额度与反欺诈策略，以及贷后催收、15 套监控报表与盈利测算。
:::

::::{div} kivi-actions

:::{button-ref} intro/index
:ref-type: doc
:color: primary

从零开始阅读
:::

:::{button-ref} data/indicator_practice
:ref-type: doc
:color: primary
:outline:

小微指标体系实践
:::

:::{button-ref} modeling/scorecard
:ref-type: doc
:color: primary
:outline:

评分卡建设全流程
:::

:::{button-ref} operations/monitoring_reports
:ref-type: doc
:color: primary
:outline:

15 套风控监控报表
:::

::::

## 知识体系全景

全库按小微信贷业务与量化风控的自然演进链路划分为五大模块，共计 33 篇专题文档，支持按业务阶段循序精读或作为一线策略/建模手册随时检索。

::::{grid} 1 1 2 3
:gutter: 3
:class-container: kivi-steps

:::{grid-item-card} 入门与业务全景
建立小微金融全局框架：量化风控能力图谱、禁入行业政策、贷前/贷中/贷后流程、核心术语、信贷数据版图与客户标签体系。

```{rst-class} kivi-guides
```

- {doc}`风控入门与行业准入 <intro/risk_basics>`
- {doc}`信贷全流程 <intro/credit_process>`
- {doc}`风控核心术语 <intro/glossary>`
- {doc}`信贷数据概览 <intro/credit_data_overview>`
- {doc}`普惠客户标签 <intro/inclusive_customer_tags>`
:::

:::{grid-item-card} 数据源与小微指标体系
拆解小微核心数据源（多头征信查询、增值税申报、销项/进项发票与行为埋点），并手把手落地 DWD → DWS → ADS 大数据指标体系实践。

```{rst-class} kivi-guides
```

- {doc}`实控人个人征信 <data/personal_credit_report>`
- {doc}`征信查询画像 <data/credit_bureau_queries>`
- {doc}`税务数据与应用 <data/tax_data>`
- {doc}`发票数据与风控 <data/invoice_data>`
- {doc}`数据埋点 <data/data_tracking>`
- {doc}`小微指标体系实践 <data/indicator_practice>`
:::

:::{grid-item-card} 评分卡与信用评级方法论
掌握标准信用风险建模闭环：标签定义与表现期检验、评分卡分箱与逻辑回归、拒绝推断、长期 CT 概率校准与主标尺、IFRS 9 预期信用损失（ECL）与巴塞尔 IRB 监管资本计量。

```{rst-class} kivi-guides
```

- {doc}`标签与样本构造 <modeling/sample_design>`
- {doc}`评分卡建设全流程 <modeling/scorecard>`
- {doc}`树模型与 SHAP <modeling/gbdt_and_shap>`
- {doc}`拒绝推断 <modeling/reject_inference>`
- {doc}`概率校准与主标尺 <modeling/calibration_and_master_scale>`
- {doc}`预期信用损失 ECL <modeling/ecl>`
- {doc}`巴塞尔 IRB 与资本计量 <modeling/basel_irb_capital>`
:::

:::{grid-item-card} 策略、授信额度与反欺诈
深入决策落地与风险攻防：小微经营贷策略编排、基础额度与六维限额框架、决策树规则挖掘、渠道风控、反欺诈指标与上下游关联风险图谱。

```{rst-class} kivi-guides
```

- {doc}`经营贷模型策略 <strategy/sme_loan_strategy>`
- {doc}`额度策略管理 <strategy/credit_limit_strategy>`
- {doc}`额度模型框架 <strategy/credit_limit_modeling>`
- {doc}`决策树信贷规则 <strategy/decision_tree_rules>`
- {doc}`策略实验与 Swap Set <strategy/strategy_experimentation>`
- {doc}`渠道风控 <strategy/channel_risk>`
- {doc}`小微反欺诈 <strategy/anti_fraud>`
- {doc}`关联关系 <strategy/relationship_graph>`
- {doc}`关联风险图谱 <strategy/associated_risk>`
:::

:::{grid-item-card} 贷后、监控与盈利分析
打通资产全周期经营闭环：贷后催收与 C 卡、前后端模型监控与主标尺检验、15 套核心监控报表、APR/IRR 盈利测算、AI/RPA 与隐私计算新场景。

```{rst-class} kivi-guides
```

- {doc}`贷后催收与 C 卡 <operations/post_loan_collection>`
- {doc}`模型监控与检验 <operations/model_monitoring>`
- {doc}`监控报表体系 <operations/monitoring_reports>`
- {doc}`信贷盈利分析 <operations/profitability_analysis>`
- {doc}`AI 与 RPA <operations/ai_and_rpa>`
- {doc}`隐私计算与新场景 <operations/new_scenarios>`
:::

:::{grid-item-card} 配套开源工具：kivi
本知识库聚焦业务原理、实务经验与方法论沉淀；若需配套的 Python 开源风控建模与监控工具包，欢迎访问姊妹项目 **kivi**。

```{rst-class} kivi-guides
```

- [kivi GitHub 仓库](https://github.com/gchensy/kivi)
- [kivi 官方使用文档](https://gchensy.github.io/kivi/)
:::
::::

## 按角色推荐阅读路径

不同岗位的风控从业者可按如下精选路径高效切入：

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 刚入行 / 业务转风控
按 {doc}`intro/risk_basics` → {doc}`intro/credit_process` → {doc}`intro/glossary` → {doc}`intro/credit_data_overview` 顺序通读，先建立小微业务全局框架、核心术语与六大数据源地图。
:::

:::{grid-item-card} 建模与信用评级方向
按 {doc}`data/indicator_practice` → {doc}`modeling/sample_design` → {doc}`modeling/scorecard` → {doc}`modeling/gbdt_and_shap` → {doc}`modeling/reject_inference` → {doc}`modeling/calibration_and_master_scale` → {doc}`modeling/ecl` → {doc}`modeling/basel_irb_capital` 串联全链路建模、评级与资本计量闭环。
:::

:::{grid-item-card} 风控策略与反欺诈方向
重点精读 {doc}`data/personal_credit_report`、{doc}`data/credit_bureau_queries`、{doc}`data/tax_data`、{doc}`data/invoice_data`，再进入 {doc}`strategy/credit_limit_strategy`、{doc}`strategy/decision_tree_rules`、{doc}`strategy/strategy_experimentation`、{doc}`strategy/channel_risk`、{doc}`strategy/anti_fraud` 与 {doc}`strategy/relationship_graph`。
:::

:::{grid-item-card} 贷后运营、监控与产品经理
聚焦 {doc}`operations/post_loan_collection` → {doc}`operations/model_monitoring` → {doc}`operations/monitoring_reports` → {doc}`operations/profitability_analysis`，掌握资产质量巡检、模型治理红黄绿灯与 RAROC 盈利测算。
:::
::::

```{toctree}
:hidden:
:maxdepth: 2

intro/index
data/index
modeling/index
strategy/index
operations/index
```
