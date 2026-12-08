# 决策树生成信贷规则

> 规则引擎（准入规则、反欺诈规则、风险拦截规则）是信贷风控的第一道防线。与黑盒模型不同，浅层决策树可以基于历史违约样本自动挖掘具有明确阈值边界的高风险客群子空间，并将其直接转译为可上线、可解释的信贷决策规则。

## 1. 数据说明

本文以公开经典信贷违约数据集 **Default of Credit Card Clients**（台湾地区信用卡客户违约支付数据集）为例，演示决策树挖掘与提取信贷规则的完整流程。

- **预测标签（Target）**：`default payment next month`，次月是否违约支付（`1` = 违约，`0` = 正常）。
- **解释变量（23 个特征）**：

| 变量 ID | 变量名称 | 业务含义 | 取值说明 / 示例 |
| :--- | :--- | :--- | :--- |
| `X1` | `LIMIT_BAL` | 给定信用额度（新台币） | 连续数值 |
| `X2` | `SEX` | 性别 | `1` = 男性；`2` = 女性 |
| `X3` | `EDUCATION` | 教育程度 | `1` = 研究生；`2` = 大学；`3` = 高中；`4` = 其他 |
| `X4` | `MARRIAGE` | 婚姻状况 | `1` = 已婚；`2` = 单身；`3` = 其他 |
| `X5` | `AGE` | 年龄 | 连续数值 |
| `X6-X11` | `PAY_0`～`PAY_6` | 2005 年 4～9 月历史还款状态 | `-2` = 无消费，`-1` = 全额按期还清，`0` = 使用循环信用正常还款，`1` = 延迟 1 个月，…，`9` = 延迟 9 个月及以上 |
| `X12-X17` | `BILL_AMT1`～`BILL_AMT6` | 2005 年 4～9 月账单金额（新台币） | 连续数值 |
| `X18-X23` | `PAY_AMT1`～`PAY_AMT6` | 2005 年 4～9 月前次还款金额（新台币） | 连续数值 |

:::{note}
**公平信贷合规提示**：上表按公开数据集原字段列出；在真实银行信贷生产规则与模型开发中，`SEX`（性别）等受保护/敏感个人属性严禁作为拒绝或定价依据。
:::

## 2. 构建浅层决策树挖掘规则

### 2.1 决策树构建函数

为了保证提取出的信贷规则简明、稳健且避免过拟合，通常将树的最大深度限制在 `max_depth ∈ [1, 3]`，并合理设置最小分裂样本占比（`min_samples_split`）与叶节点最小样本占比（`min_samples_leaf`）：

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, _tree


def fit_rule_tree(
    X: pd.DataFrame,
    y: pd.Series,
    model_type: str = "Regression",
    splitter: str = "best",
    max_depth: int = 2,
    min_samples_split: float = 0.1,
    min_samples_leaf: float = 0.1,
):
    """使用浅层决策树进行信贷规则挖掘。"""
    cls = DecisionTreeClassifier if model_type == "Classifier" else DecisionTreeRegressor
    estimator = cls(
        random_state=0,
        splitter=splitter,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
    )
    estimator.fit(X, y)
    return estimator
```

核心超参数业务含义：

- `criterion`：节点分裂纯度度量标准（分类树常用 `gini` / `entropy`，回归树用均方误差直接输出叶节点违约率）；
- `splitter`：节点切分策略（`best` 最优切分 / `random` 随机切分）；
- `max_depth`：最大树深，直接控制单条规则组合的条件个数（一般不超过 3 层）；
- `min_samples_split`：内部节点再分裂所需的最小样本量/比例；
- `min_samples_leaf`：叶节点最小样本量/比例，防止挖掘出样本过少、统计不稳的「孤立规则」。

### 2.2 决策树规则路径可视化

对上述数据集拟合深度为 2 的回归决策树后，自动挖掘出以 `PAY_0`（最近一期还款延迟状态）和 `PAY_AMT2`（前两期还款金额）为核心分裂变量的三组客户分群及其对应违约率：

```mermaid
flowchart TD
    Root["根节点：PAY_0 <= 0.5 ?<br/>（最近一期是否无实质逾期）"]
    Root -- "是（<= 0.5）" --> N1["PAY_AMT2 <= 1500.5 ?<br/>（前两期还款金额是否偏低）"]
    Root -- "否（> 0.5）" --> Leaf3["高风险拒绝规则区<br/>预测违约率 ≈ 50.29%"]

    N1 -- "是（<= 1500.5）" --> Leaf1["中风险观察/关注区<br/>预测违约率 ≈ 19.48%"]
    N1 -- "否（> 1500.5）" --> Leaf2["低风险优质通过区<br/>预测违约率 ≈ 10.93%"]
```

### 2.3 自动将决策树转译为可执行规则代码

通过递归遍历 `sklearn` 内部 `tree_` 对象，可直接将树结构导出为可读、可落地的规则函数（或改写为 SQL / Drools / 决策引擎表达式）：

```python
def tree_to_code(model, feature_names):
    """将拟合好的决策树模型转译为可执行 Python 规则函数。"""
    tree_ = model.tree_
    used_features = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]
    active_cols = sorted({feature_names[i] for i in tree_.feature if i >= 0})
    print(f"def credit_rule({', '.join(active_cols)}):")

    def recurse(node: int, depth: int) -> None:
        indent = "    " * depth
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = used_features[node]
            threshold = tree_.threshold[node]
            print(f"{indent}if {name} <= {threshold:.1f}:")
            recurse(tree_.children_left[node], depth + 1)
            print(f"{indent}else:  # {name} > {threshold:.1f}")
            recurse(tree_.children_right[node], depth + 1)
        else:
            raw = tree_.value[node].ravel()
            # 回归树单值直接为叶节点平均违约率；二分类树需计算正类（class 1）占比
            val = float(raw[1] / raw.sum()) if raw.size >= 2 else float(raw[0])
            print(f"{indent}return {val:.4f}")

    recurse(0, 1)
```

导出规则输出示例：

```python
def credit_rule(PAY_0, PAY_AMT2):
    if PAY_0 <= 0.5:
        if PAY_AMT2 <= 1500.5:
            return 0.1948
        else:  # PAY_AMT2 > 1500.5
            return 0.1093
    else:  # PAY_0 > 0.5
        return 0.5029
```

**规则解读**：

1. **强拦截规则**：`PAY_0 > 0.5`（最近一期已发生逾期）客群违约率高达 **50.29%**，远超整体均值，适合作为硬性准入拒绝规则；
2. **细分风险分层**：在近期无逾期客群（`PAY_0 <= 0.5`）中，还款金额较高者（`PAY_AMT2 > 1500.5`）违约率进一步降至 **10.93%**，而低还款额组违约率为 **19.48%**，可用于差异化授信额度或利率定价。

## 3. 规则模型评估与监控要点

### 3.1 规则选取原则

1. **业务经济含义明确**：入模规则变量必须具备清晰、可解释的风险逻辑；
2. **阈值符合直觉且具备因果性**：尽量将算法切点取整为符合业务常识的整数阈值（例如 `PAY_0 >= 1`、`PAY_AMT2 <= 1500`），避免因统计巧合产生不可解释的脆弱切点。

### 3.2 规则上线前必查分析

1. **风险表现维度**：统计每条规则命中客群的违约率、违约客户数量、Lift（提升度）及预期违约损失率；
2. **业务影响维度**：评估规则集的整体拒绝率（命中率）、边际新增拒绝量（排除其他已生效规则后的独立拦截贡献）以及对放款规模的影响。

### 3.3 规则上线后持续监控

- 定期监控单条规则的**命中率波动**与**误杀率**；
- 引入**反事实推断（Counterfactual / Swap-set / 放水实验组）**定期抽样检验高命中规则在最新客群上的真实坏账率，防止过时规则长期误伤优质客户。

## 4. 局限性与多规则体系演进

单棵浅层决策树在特征缺失或客群异质时容易出现覆盖盲区，工程实践中通常从两方面优化：

1. **精选强相关核心变量**：优先选择与违约强相关的指标，力求在较少层数（2～3 层）与较少叶节点下获得高 Lift，确保规则简洁易维护；
2. **构建多维度并行规则体系**：按数据源维度（如工商司法、征信多头、税票经营、行内流水）分别构建独立规则集并设定逻辑组合关系（如任一强风险命中即拒，或按风险评分加权汇总），从而在单一数据源缺失时依然具备稳健的决策兜底能力。

```mermaid
flowchart LR
    App["进件申请客户"] --> R1["规则集 A：工商与司法规则"]
    App --> R2["规则集 B：人行征信与多头规则"]
    App --> R3["规则集 C：税票与经营流水规则"]
    R1 --> Gate["多规则逻辑汇聚与概率一致性校验"]
    R2 --> Gate
    R3 --> Gate
    Gate -- "命中高危拒绝" --> Rej["规则拒绝并留存拒绝原因"]
    Gate -- "准入通过" --> Score["进入 A 卡评分与额度定价"]
```

:::{important}
当并行运行多个规则体系时，需执行**多规则体系违约概率一致性检验**，确保不同规则路径输出的风险等级与违约概率口径统一、横向可排序。
:::

## 延伸阅读

- 策略 A/B 实验与 Swap Set 置换矩阵定量评估：参见 {doc}`strategy_experimentation`
- 小微经营贷「评分 + 规则」协同策略设计：参见 {doc}`sme_loan_strategy`
- 规则命中率与拒绝瀑布流线上监控：参见 {doc}`../operations/model_monitoring` 与 {doc}`../operations/monitoring_reports`
- 配套 Python 规则挖掘与组合评估 API：参阅 [kivi 规则挖掘指南](https://gchensy.github.io/kivi/zh/user_guide/rules.html)

---

## 参考资料

1. [UCI Default of Credit Card Clients Data Set](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
2. [决策树生成信贷规则（原专栏整理）](https://zhuanlan.zhihu.com/p/434094403)
3. [决策树与 Jupyter 小部件的交互式可视化](https://blog.csdn.net/weixin_30241919/article/details/96558386)
