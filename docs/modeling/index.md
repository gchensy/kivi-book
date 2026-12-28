# 评分卡与信用评级方法论

系统覆盖信用风险建模全链路方法论：从样本空间构建与表现期检验，到逻辑回归评分卡分箱、WOE、共线性筛选与分数映射，再到拒绝推断、长期中心趋势（CT）概率校准、全行主标尺设计、IFRS 9 预期信用损失（ECL）测算与巴塞尔内部评级法（IRB）监管资本计量。

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 标签定义与样本构造
:link: sample_design
:link-type: doc

客群细分、五级分类与逾期标签界定、表现期充足性分析、状态迁徙检验与全量客群评分落表规范。
:::

:::{grid-item-card} 评分卡建设全流程
:link: scorecard
:link-type: doc

逻辑回归与 PDO 线性映射公式、自动分箱单调性校验、人工重分箱、相关性与 VIF 筛选及分数映射评估。
:::

:::{grid-item-card} 树模型（GBDT）与 SHAP 可解释性
:link: gbdt_and_shap
:link-type: doc

XGBoost / LightGBM 单调性约束、浅树正则化、SHAP 拒贷理由码与「评分卡 + GBDT」融合落地架构。
:::

:::{grid-item-card} 拒绝推断
:link: reject_inference
:link-type: doc

KGB / IGB / AGB 样本概念、硬截断法与模糊展开法（Fuzzy Augmentation）及样本选择偏差修正适用条件。
:::

:::{grid-item-card} 概率校准、分数调整与主标尺设计
:link: calibration_and_master_scale
:link-type: doc

样本校准、长期平均违约率（CT）集中趋势校准、算法可靠性曲线、主标尺监管原则与开发应用流程。
:::

:::{grid-item-card} 预期信用损失（ECL）与三要素测算
:link: ecl
:link-type: doc

违约概率（PD）、循环与非循环违约敞口（EAD/CCF）、现金流折现违约损失率（LGD）与 IFRS 9 预期信用损失公式。
:::

:::{grid-item-card} 巴塞尔 IRB 与资本计量
:link: basel_irb_capital
:link-type: doc

Vasicek 单因子模型、资产相关性与小微规模调整、期限调整、非预期损失资本要求 K 与 RWA 计量，衔接 RAROC 风险定价。
:::
::::

:::{note}
本章节聚焦从样本构造到评分卡开发、拒绝推断、主标尺校准与预期信用损失测算的完整定量建模闭环；关于模型上线后的前后端监控与统计检验，请进一步参阅 {doc}`../operations/model_monitoring`。
:::

```{toctree}
:hidden:
:maxdepth: 2

sample_design
scorecard
gbdt_and_shap
reject_inference
calibration_and_master_scale
ecl
basel_irb_capital
```
