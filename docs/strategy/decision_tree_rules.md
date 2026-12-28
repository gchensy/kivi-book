# 决策树生成信贷规则

> 规则引擎（准入规则、反欺诈规则、风险拦截规则）是信贷风控的第一道防线。与黑盒模型不同，浅层决策树可以基于历史违约样本自动挖掘具有明确阈值边界的高风险客群子空间，并将其直接转译为可上线、可解释的信贷决策规则。

## 1. 数据说明

为与评分卡及全书端到端示例保持一致，本文复用 `scripts/sme_end_to_end_demo.py`（固定随机种子 `SEED = 20240630`）生成的**合成小微企业面板宽表（ADS 层，开发期全量申请样本 `n = 20,000` 户，基准违约率 `7.45%`）**，演示决策树挖掘与提取小微企业信贷规则的完整流程。

- **预测标签（Target）**：`target`，观察日后 12 个月内是否发生违约（`1` = 违约，`0` = 正常履约）。
- **候选核心特征（7 个）**：

| 变量名称 | 业务含义 | 数据口径与取值说明 |
| :--- | :--- | :--- |
| `year` | 企业经营年限 | 连续数值（年），区间 `[0.5, 25.0]` |
| `income_months_12m` | 近 12 个月有效回款月数 | 离散计数，`0`～`12` 月 |
| `income_level_12m` | 收入负债杠杆率（月均贷款余额 / 近 12 月回款总额） | 连续比率；哨兵码：`-999` 双缺失、`-998` 有贷无回款、`-997` 有回款无贷款 |
| `tax_burden_12m` | 近 12 个月综合税负率（纳税总额 / 回款总额） | 连续比率；哨兵码：`-999` 无本行回款流水 |
| `income_trend_3m_12m` | 近 3 月回款占近 12 月比重 | 连续比率（衡量营收扩张或萎缩）；哨兵码：`-999` 无本行回款流水 |
| `income_sum_12m_industry_pct` | 近 12 个月回款额行业内百分位排名 | 连续值 `[0, 1]`（越大表示回款规模越靠前，剥离行业量纲差异） |
| `tax_sum_12m_industry_pct` | 近 12 个月纳税额行业内百分位排名 | 连续值 `[0, 1]`（越大表示纳税贡献越靠前） |

:::{note}
**数据合规与公平信贷提示**：上述宽表全部为合成小微企业经营与流水指标，不含任何真实客户信息，也不含性别等受保护/敏感个人属性。在真实银行信贷生产规则与模型开发中，同样严禁将敏感个人属性或事后泄露字段作为拒绝或定价依据。
:::

## 2. 构建浅层决策树挖掘规则

### 2.1 决策树构建函数

为了保证提取出的信贷规则简明、稳健且避免过拟合，通常将树的最大深度限制在 `max_depth ∈ [1, 3]`，并合理设置最小分裂样本占比（`min_samples_split`）与叶节点最小样本占比（`min_samples_leaf`）：

```python
import sys
from pathlib import Path
import numpy as np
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


# 加载统一合成小微企业 ADS 宽表（n = 20,000，基准违约率 7.45%）
sys.path.insert(0, str(Path("scripts").resolve()))
import sme_end_to_end_demo as demo

rng = np.random.default_rng(demo.SEED)
ent_dev, acc_dev, loan_dev = demo.make_dwd(20_000, "2023-12-31", rng, drift=0.0, prefix="D")
ent_oot, acc_oot, loan_oot = demo.make_dwd(8_000, "2024-06-30", rng, drift=0.25, prefix="O")
ads_dev = demo.build_ads(demo.build_dws(ent_dev, acc_dev, loan_dev))

rule_tree = fit_rule_tree(
    ads_dev[demo.FEATURES],
    ads_dev["target"].astype(int),
    model_type="Regression",
    max_depth=2,
    min_samples_split=0.1,
    min_samples_leaf=0.1,
)
```

核心超参数业务含义：

- `criterion`：节点分裂纯度度量标准（分类树常用 `gini` / `entropy`，回归树用均方误差直接输出叶节点违约率）；
- `splitter`：节点切分策略（`best` 最优切分 / `random` 随机切分）；
- `max_depth`：最大树深，直接控制单条规则组合的条件个数（一般不超过 3 层）；
- `min_samples_split`：内部节点再分裂所需的最小样本量/比例；
- `min_samples_leaf`：叶节点最小样本量/比例，防止挖掘出样本过少、统计不稳的「孤立规则」。

### 2.2 决策树规则路径可视化

对上述 `20,000` 户小微企业样本拟合深度为 2 的回归决策树（`min_samples_leaf = 0.1`）后，自动挖掘出以 **`tax_burden_12m`（近 12 个月综合税负率）** 和 **`income_level_12m`（收入负债杠杆率）** 为核心分裂变量的四组风险分群：

```mermaid
flowchart TD
    Root["根节点：tax_burden_12m <= 0.0226 ?<br/>（全量 n = 20,000，基准违约率 7.45%）"]
    Root -- "是（<= 0.0226）" --> N1["income_level_12m <= 0.1749 ?<br/>（n = 4,294，违约率 16.56%）"]
    Root -- "否（> 0.0226）" --> N2["tax_burden_12m <= 0.0299 ?<br/>（n = 15,706，违约率 4.96%）"]

    N1 -- "是（<= 0.1749）" --> Leaf1["中高风险人工复核区（含哨兵码）<br/>n = 2,020（10.1%），违约率 11.63%（Lift = 1.56×）"]
    N1 -- "否（> 0.1749）" --> Leaf2["高风险拒绝规则区<br/>n = 2,274（11.4%），违约率 20.93%（Lift = 2.81×）"]

    N2 -- "是（<= 0.0299）" --> Leaf3["中风险观察区<br/>n = 6,028（30.1%），违约率 8.05%（Lift = 1.08×）"]
    N2 -- "否（> 0.0299）" --> Leaf4["低风险优质通过区<br/>n = 9,678（48.4%），违约率 3.04%（Lift = 0.41×）"]
```

### 2.3 自动将决策树转译为可执行规则代码

通过递归遍历 `sklearn` 内部 `tree_` 对象，可直接将树结构导出为可读、可落地的规则函数（或改写为 SQL / Drools / 决策引擎表达式）。注意比率型小微指标切点量级在 `0.01～0.30` 之间，导出阈值应保留 4 位小数（`{threshold:.4f}`），避免 `.1f` 截断导致切点失真：

```python
import sys
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeRegressor, _tree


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
            print(f"{indent}if {name} <= {threshold:.4f}:")
            recurse(tree_.children_left[node], depth + 1)
            print(f"{indent}else:  # {name} > {threshold:.4f}")
            recurse(tree_.children_right[node], depth + 1)
        else:
            raw = tree_.value[node].ravel()
            # 回归树单值直接为叶节点平均违约率；二分类树需计算正类（class 1）占比
            val = float(raw[1] / raw.sum()) if raw.size >= 2 else float(raw[0])
            print(f"{indent}return {val:.4f}")

    recurse(0, 1)


sys.path.insert(0, str(Path("scripts").resolve()))
import sme_end_to_end_demo as demo

rng = np.random.default_rng(demo.SEED)
ent_dev, acc_dev, loan_dev = demo.make_dwd(20_000, "2023-12-31", rng, drift=0.0, prefix="D")
ent_oot, acc_oot, loan_oot = demo.make_dwd(8_000, "2024-06-30", rng, drift=0.25, prefix="O")
ads_dev = demo.build_ads(demo.build_dws(ent_dev, acc_dev, loan_dev))

model = DecisionTreeRegressor(
    random_state=0, splitter="best", max_depth=2, min_samples_split=0.1, min_samples_leaf=0.1
).fit(ads_dev[demo.FEATURES], ads_dev["target"].astype(int))
tree_to_code(model, demo.FEATURES)
```

导出规则实跑输出：

```python
def credit_rule(income_level_12m, tax_burden_12m):
    if tax_burden_12m <= 0.0226:
        if income_level_12m <= 0.1749:
            return 0.1163
        else:  # income_level_12m > 0.1749
            return 0.2093
    else:  # tax_burden_12m > 0.0226
        if tax_burden_12m <= 0.0299:
            return 0.0805
        else:  # tax_burden_12m > 0.0299
            return 0.0304
```

**叶节点统计汇总与规则解读（基准违约率 `7.45%`）：**

| 叶节点分群 | 样本数 (`n`) | 占比 | 违约户数 | 实际违约率 | Lift（提升度） | 哨兵码混入情况 | 策略动作建议 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 低税负 + 高杠杆（`<= 0.0226` 且 `> 0.1749`） | 2,274 | 11.4% | 476 | **20.93%** | **2.81×** | 无哨兵码 | 强拦截拒绝规则候选 |
| 低税负 + 中低杠杆（`<= 0.0226` 且 `<= 0.1749`） | 2,020 | 10.1% | 235 | 11.63% | 1.56× | `tax=-999` 785 户；`level<0` 1,521 户 | 拆出缺失分支后人工复核 |
| 中低税负（`(0.0226, 0.0299]`） | 6,028 | 30.1% | 485 | 8.05% | 1.08× | `level<0` 1,884 户 | 观察定价 / 结合评分卡 |
| 较高税负（`> 0.0299`） | 9,678 | 48.4% | 294 | **3.04%** | **0.41×** | `level<0` 4,290 户 | 优质准入通过 |

1. **强拦截规则**：`tax_burden_12m <= 0.0226` 且 `income_level_12m > 0.1749`（低综合税负叠加上高收入负债杠杆）客群违约率高达 **20.93%**（Lift = `2.81×`），且完全不含哨兵码干扰，适合作为硬性准入拒绝或高风险降额规则；
2. **哨兵码工程排坑**：`tax_burden_12m <= 0.0226` 且 `income_level_12m <= 0.1749` 叶节点混入了 `785` 户 `tax_burden_12m == -999`（无本行回款流水）企业与 `1,521` 户负哨兵码杠杆企业。在规则引擎上线前，必须显式先剥离 `-999 / -998 / -997` 哨兵码（或在建模时用 `.mask(X.isin(SPECIAL))` 还原为 `NaN` 交给支持缺失分支的树模型），防止数据缺失客户被误归为低税负/低杠杆。例如将哨兵码还原为 `NaN` 后重新拟合 `max_depth=2` 树，根节点切点收敛至 `tax_burden_12m <= 0.0216`（违约率 **`19.67%`**），其余两档为 `(0.0216, 0.0299]`（**`8.42%`**）与 `> 0.0299`（**`3.04%`**）；
3. **细分风险分层**：高税负稳定经营客群（`tax_burden_12m > 0.0299`）占比近半（`48.4%`），违约率仅 **3.04%**，可给予自动化审批与差异化利率优惠。

## 3. 规则模型评估与监控要点

### 3.1 规则选取原则

1. **业务经济含义明确**：入模规则变量必须具备清晰、可解释的风险逻辑；
2. **阈值符合直觉且具备因果性**：上线时可将算法切点规整为便于业务沟通的阈值（例如综合税负率 `tax_burden_12m <= 0.023`、收入负债杠杆率 `income_level_12m > 0.17`），并核验规整前后的违约率与命中率变化，避免因统计巧合产生脆弱切点。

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

1. [决策树生成信贷规则（原专栏整理）](https://zhuanlan.zhihu.com/p/434094403)
2. 仓库端到端合成小微企业面板数据演示：`scripts/sme_end_to_end_demo.py`
