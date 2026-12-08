# 数据源与小微指标体系

深入拆解小微信贷最核心的外部与行为数据源（多头征信查询、增值税申报与税务数据、销项/进项发票数据、客户端数据埋点），并通过端到端大数据数仓分层实践（DWD → DWS → ADS）演示小微特征指标体系的工程落地。

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 实控人个人征信报告解读
:link: personal_credit_report
:link-type: doc

拆解人行二代个人信用报告六大模块、R1/R4/D1 账户防重算口径、硬查询去重与小微实控人衍生指标。
:::

:::{grid-item-card} 征信查询与产品画像
:link: credit_bureau_queries
:link-type: doc

主流银行与金融机构小微产品的征信多头查询次数门槛与偏好客群画像横向对照。
:::

:::{grid-item-card} 税务数据与应用
:link: tax_data
:link-type: doc

税贷准入要点、增值税申报表八大销售额口径拆解以及财税数据包装造假的典型识别案例。
:::

:::{grid-item-card} 发票数据与风控应用
:link: invoice_data
:link-type: doc

开票金额、连续性、红冲作废、上下游集中度分析以及发票贷中的欺诈模式识别。
:::

:::{grid-item-card} 数据埋点与行为分析
:link: data_tracking
:link-type: doc

客户端埋点方案设计、事件模型与漏斗转化分析，连接用户前端行为与反欺诈/留存优化。
:::

:::{grid-item-card} 小微指标体系构建框架与大数据实践
:link: indicator_practice
:link-type: doc

基于模拟对公流水与贷款台账，完整实践 DWD/DWS/ADS 分层、流水打标、滚动时间窗口、杠杆率交叉衍生与行业排名。
:::
::::

```{toctree}
:hidden:
:maxdepth: 2

personal_credit_report
credit_bureau_queries
tax_data
invoice_data
data_tracking
indicator_practice
```
