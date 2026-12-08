# 小微指标体系构建框架与大数据实践

> 基于银行对公/小微企业真实数据分层实践，系统演示从底层明细数据（DWD）到账户流水打标、时间窗口衍生（DWS）、交叉衍生与行业排名、样本宽表组装（ADS），再到单调性分箱与初步逻辑回归验证的完整指标体系建设链路。

:::{note}
本实践章节聚焦小微企业信贷风控的核心数据分层规范、业务逻辑、字段设计与可复用 Pandas 示例代码。若需在生产环境中直接调用成熟的分箱、WOE、评分卡及时间窗口特征 API，请参阅配套开源风控分析库 [kivi 官方文档](https://gchensy.github.io/kivi/)。
:::

## 1. 整体架构与数仓分层

在小微企业信贷建模中，底层明细表（交易流水、信贷台账、企业工商与财务基本信息）体量庞大且粒度各异。直接面向明细表开发模型容易导致口径不一致、特征难以复用及未来信息泄露。标准实践遵循 **DWD → DWS → ADS** 三层分层架构：

```mermaid
flowchart LR
    subgraph DWD["明细数据层 (DWD)"]
        B["dwd.t_ent_basic<br/>企业基本信息"]
        A["dwd.t_ent_account<br/>对公账户流水明细"]
        L["dwd.t_ent_loan<br/>贷款余额台账"]
        T["dwd.t_ent_loan_target<br/>违约标签表"]
    end

    subgraph TAG["业务语义加工"]
        R["流水打标<br/>借贷标志 + 对方户名 + 摘要"]
        AGG["按客户×月份×标签聚合<br/>金额 sum / 频次 count"]
    end

    subgraph DWS["汇总指标层 (DWS · 长表存储)"]
        IA["dws.t_ent_index_account<br/>近3/6/9/12个月流水衍生指标"]
        IL["dws.t_ent_index_loan<br/>近3/6/9/12个月贷款余额衍生"]
    end

    subgraph ADS["应用样本层 (ADS · 建模宽表)"]
        CROSS["技术衍生<br/>杠杆率交叉 / 行业内排名"]
        SAMPLE["ads.t_sample_credit_pre_a<br/>贷前 A 卡建模样本宽表"]
    end

    A --> R --> AGG --> IA
    L --> IL
    B --> CROSS
    IA --> CROSS
    IL --> CROSS
    CROSS --> SAMPLE
    T --> SAMPLE
```

各核心表设计规范如下：

| 数仓层级 | 表名 | 粒度 | 核心字段 | 业务用途 |
| :--- | :--- | :--- | :--- | :--- |
| DWD | `dwd.t_ent_basic` | 企业 × 日期 | `uuid`, `load_date`, `scope`, `year`, `ygrs`, `zzc`, `nsr`, `industry` | 企业静态属性与规模画像 |
| DWD | `dwd.t_ent_account` | 流水明细行 | `uuid`, `load_date`, `jyjdbz`, `dfhm`, `zy`, `je` | 对公账户借贷方向、对手方、摘要与金额 |
| DWD | `dwd.t_ent_loan` | 企业 × 日期 | `uuid`, `load_date`, `loan`, `dkzt` | 贷款余额与结清状态 |
| DWD | `dwd.t_ent_loan_target` | 企业 × 观察日 | `uuid`, `load_date`, `target` | 表现期违约标签（`0` 好 / `1` 坏） |
| DWS | `dws.t_ent_index_account` | 企业 × 日期 × 指标 | `uuid`, `load_date`, `var_name`, `values` | 长表存储，便于动态增删流水衍生指标 |
| DWS | `dws.t_ent_index_loan` | 企业 × 日期 × 指标 | `uuid`, `load_date`, `var_name`, `values` | 长表存储，便于动态增删负债衍生指标 |
| ADS | `ads.t_sample_credit_pre_a` | 企业 × 观察日 | 基本属性 + 时间窗口指标 + 衍生比率 + 行业排名 + `target` | 贷前申请评分卡（A 卡）建模宽表 |

## 2. 模拟数据构建（DWD 层）

为了在脱敏环境下完整演示全链路，构造包含 $5{,}000$ 家模拟小微企业、违约率约为 $2\%$、覆盖 `20190131` 至 `20191231` 共 12 个月末快照的面板数据集（共计 $60{,}000$ 条「企业 × 月末」观察记录）。

### 2.1 企业基础字段与业务映射

| 字段名 | 业务含义 | 数值范围 / 枚举示例（金额单位：元） |
| :--- | :--- | :--- |
| `scope` | 企业规模 | `1` 大、`2` 中、`3` 小、`4` 微 |
| `industry` | 国民经济行业分类 | `C`（制造业）、`F51`（批发业）、`F52`（零售业） |
| `nsr` / `zzc` | 年收入 / 总资产 | `[1e5, 1e7]` / `[5e5, 5e7]` |
| `ygrs` / `year` | 员工人数 / 经营年限 | `[1, 500]` / `[0, 15]` |
| `income` / `outcome` | 月度经营性回款 / 经营性支出 | `[1e4, 1e6]` |
| `tax` / `wages` | 月度缴税金额 / 代发工资金额 | `[0, 5e4]` |
| `loan` | 月末贷款余额（存量指标） | `[0, 2e6]` |

### 2.2 生成多月面板明细表与流水映射示例

```python
from hashlib import md5
from typing import List
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def make_uuid(x: int) -> str:
    """生成企业脱敏唯一标识。"""
    return md5(str(x).encode("utf-8")).hexdigest()


def month_end_dates(start_date: str, end_date: str) -> List[str]:
    """生成月末日期序列，如 ['20190131', ..., '20191231']。"""
    return (
        pd.date_range(start=start_date, end=end_date, freq="ME")
        .strftime("%Y%m%d")
        .tolist()
    )


def rescale(series: pd.Series, low: float, high: float, direction: int = 1) -> pd.Series:
    """线性映射至指定业务值域，direction=-1 时反转单调方向。"""
    s = series * direction
    return (low + (s - s.min()) / (s.max() - s.min()) * (high - low)).round(2)


# 1. 生成 5,000 家模拟小微企业基准画像（约 2% 坏样本）
n_entities = 5_000
X, y = make_classification(
    n_samples=n_entities,
    n_features=10,
    n_informative=10,
    n_redundant=0,
    n_clusters_per_class=1,
    weights=[0.98, 0.02],
    random_state=2,
)
cols = ["scope", "income", "loan", "wages", "year", "ygrs", "zzc", "tax", "outcome", "nsr"]
df_ent = pd.DataFrame(X, columns=cols)
df_ent["target"] = y

# 2. 映射至统一量纲（金额统一为元）
df_ent["scope"] = rescale(df_ent["scope"], 1, 4, direction=-1).astype(int)
df_ent["nsr"] = rescale(df_ent["nsr"], 1e5, 1e7, 1)
df_ent["zzc"] = rescale(df_ent["zzc"], 5e5, 5e7, 1)
df_ent["ygrs"] = rescale(df_ent["ygrs"], 1, 500, 1).astype(int)
df_ent["year"] = rescale(df_ent["year"], 0, 15, 1)
df_ent["wages"] = rescale(df_ent["wages"], 0, 5e4, 1)
df_ent["loan"] = rescale(df_ent["loan"], 0, 2e6, 1)
df_ent["income"] = rescale(df_ent["income"], 1e4, 1e6, -1)
df_ent["outcome"] = rescale(df_ent["outcome"], 1e4, 1e6, 1)
df_ent["tax"] = rescale(df_ent["tax"], 0, 5e4, -1)

rng = np.random.default_rng(42)
dates = month_end_dates("20190131", "20191231")
df_ent["uuid"] = [make_uuid(i) for i in range(n_entities)]
df_ent["industry"] = rng.choice(["C", "F51", "F52"], size=n_entities)

# 3. 展开为 12 个月末快照面板，并为月度流水与余额叠加合理月际波动
panel_frames = []
for dt in dates:
    m = df_ent.copy()
    m["load_date"] = dt
    for flow_col in ("income", "outcome", "tax", "wages", "loan"):
        m[flow_col] = (m[flow_col] * rng.uniform(0.85, 1.15, size=n_entities)).round(2)
    panel_frames.append(m)
df_data = pd.concat(panel_frames, ignore_index=True)

# 4. 拆分 DWD 明细表：基本信息、贷款台账、对公流水长表、观察日违约标签
df_basic = df_data[["uuid", "load_date", "scope", "year", "ygrs", "zzc", "nsr", "industry"]]
df_loan = df_data[["uuid", "load_date", "loan"]].assign(dkzt="未结清")
df_target = df_ent[["uuid", "target"]].assign(load_date="20191231")

df_account_long = df_data.melt(
    id_vars=["uuid", "load_date"],
    value_vars=["income", "wages", "outcome", "tax"],
    var_name="var_name",
    value_name="je",
)
df_account_long["jyjdbz"] = df_account_long["var_name"].map(
    {"income": "贷", "tax": "借", "outcome": "借", "wages": "借"}
)
df_account_long["dfhm"] = df_account_long["var_name"].map(
    {
        "income": "某下游客户公司",
        "tax": "某省国库",
        "outcome": "经营性支出对手方",
        "wages": "某银行代发工资户",
    }
)
df_account_long["zy"] = df_account_long["var_name"].map(
    {"income": "销售回款", "tax": "TIPS系统报税", "outcome": "原料采购支出", "wages": "工资发放"}
)
df_account_long = df_account_long.drop(columns="var_name")
```

## 3. 账户流水打标与标签聚合

真实银行对公流水并不自带「经营收入」「纳税」「工资」等语义标签，需要依据**借贷标志（`jyjdbz`）**、**对方户名（`dfhm`）**与**交易摘要（`zy`）**的业务规则词典进行流水清洗与打标（在生产环境中还需剔除同名互转、关联账户回流、保证金划转等非经营性资金流动）。

```python
# 1. 基于业务规则对流水打标
cond_tax = (
    (df_account_long["jyjdbz"] == "借")
    & (df_account_long["dfhm"].str.contains("国库"))
    & (df_account_long["zy"].str.contains("报税"))
)
cond_income = (df_account_long["jyjdbz"] == "贷") & (df_account_long["zy"].str.contains("回款"))
cond_outcome = (df_account_long["jyjdbz"] == "借") & (df_account_long["zy"].str.contains("支出"))
cond_wages = (df_account_long["jyjdbz"] == "借") & (df_account_long["zy"].str.contains("工资"))

df_account_long["tag"] = np.select(
    [cond_tax, cond_income, cond_outcome, cond_wages],
    ["tax", "income", "outcome", "wages"],
    default="other",
)

# 2. 按客户 × 月份 × 标签聚合金额与交易频次
df_account_agg = (
    df_account_long.groupby(["uuid", "load_date", "tag"], as_index=False)
    .agg(je=("je", "sum"), cnt=("je", "count"))
)

# 3. 透视为月度金额/频次宽表
wide_je = df_account_agg.pivot_table(index=["uuid", "load_date"], columns="tag", values="je")
wide_cnt = df_account_agg.pivot_table(index=["uuid", "load_date"], columns="tag", values="cnt")
df_account_wide = wide_je.join(wide_cnt, rsuffix="_cnt").reset_index()
```

## 4. 时间窗口衍生与长表沉淀（DWS 层）

以观察时点 `20191231` 回溯为例，对流水指标与贷款余额分别构造**近 3 个月、近 6 个月、近 9 个月、近 12 个月**四个滚动窗口。

:::{important}
1. **Point-in-Time（时点一致性）**：所有时间窗口聚合必须严格使用观察日当日及之前的历史快照，严禁跨观察日引入未来流水或贷后信息；
2. **区分流量与存量聚合口径**：账户回款、支出、纳税、工资等**流量（Flow）指标**适合按窗口求和（`sum`）；贷款余额等**时点存量（Stock）指标**严禁跨月直接求和，应按窗口取均值（`mean`）、峰值（`max`）或月末时点值（`last`）。
:::

```python
time_windows = [
    ("last_3m", dates[-3:]),
    ("last_6m", dates[-6:]),
    ("last_9m", dates[-9:]),
    ("last_12m", dates[-12:]),
]


def aggregate_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    windows: list[tuple[str, List[str]]],
    snapshot_date: str,
    agg_func: str = "sum",
) -> pd.DataFrame:
    """按多时间窗口汇总指标并转换为 DWS 长表格式。"""
    frames = []
    for wind_name, wind_dates in windows:
        sub = df.loc[df["load_date"].isin(wind_dates), ["uuid", *feature_cols]]
        agg = sub.groupby("uuid")[feature_cols].agg(agg_func)
        agg.columns = [f"{c}_{agg_func}_{wind_name}" for c in feature_cols]
        frames.append(agg)

    wide = pd.concat(frames, axis=1).reset_index()
    long_df = wide.melt(id_vars="uuid", var_name="var_name", value_name="values")
    long_df["load_date"] = snapshot_date
    return long_df


account_cols = [c for c in df_account_wide.columns if c not in ("uuid", "load_date")]
# 流量指标（流水金额与频次）按窗口求和
dws_account_long = aggregate_windows(
    df_account_wide, account_cols, time_windows, "20191231", agg_func="sum"
)
# 存量指标（贷款余额）按窗口取均值与峰值，避免跨月重复累加
dws_loan_mean = aggregate_windows(
    df_loan, ["loan"], time_windows, "20191231", agg_func="mean"
)
dws_loan_max = aggregate_windows(
    df_loan, ["loan"], time_windows, "20191231", agg_func="max"
)
dws_loan_long = pd.concat([dws_loan_mean, dws_loan_max], ignore_index=True)
```

使用**长表（`uuid`, `load_date`, `var_name`, `values`）**存储 DWS 指标有两大工程优势：

1. **表结构稳定**：新增或下线某个衍生指标无需 `ALTER TABLE` 修改宽表 Schema；
2. **多源统一拼接**：流水、贷款、税务、发票等不同主题域的 DWS 长表只需 `UNION ALL` / `pd.concat`，再按需透视成建模宽表。

## 5. 技术衍生与样本宽表组装（ADS 层）

在基础业务衍生之上，进一步通过**交叉比率衍生**与**同业横向排名**提取相对风险信号：

### 5.1 合并主题宽表

```python
df_index_long = pd.concat([dws_account_long, dws_loan_long], ignore_index=True)
df_index_wide = df_index_long.pivot_table(
    index=["uuid", "load_date"], columns="var_name", values="values"
).reset_index()

# 按 ["uuid", "load_date"] 联合主键关联，严格保证多期面板的时点一致性
df_index = df_basic.merge(df_index_wide, on=["uuid", "load_date"], how="inner")
```

### 5.2 交叉衍生（杠杆率）与缺失值特殊编码

小微风控中，比率类指标（如「月均贷款余额 / 累计经营回款」即收入杠杆率）常遇到分子或分母为空的情况。直接填 `0` 或直接置 `NaN` 会混淆不同缺失语义，**更切忌用极小正小数（如 `1e-8`）编码**——否则连续分箱会将「有贷无回款」的高危客户与真实低杠杆优质客户混入同一区间。标准做法是使用**互不重叠的负数哨兵码（`special_codes`）**，并在分箱阶段将其独立成箱：

| 分子（负债 `a`） | 分母（收入 `b`） | 哨兵编码约定 | 业务语义 |
| :--- | :--- | :--- | :--- |
| 缺失 | 缺失 | `-999.0` | 无负债且无回款记录（信息极少） |
| 缺失 | 正常 | `-997.0` | 有经营回款但无贷款余额（通常资质较好） |
| 正常 | 缺失或为 0 | `-998.0` | 有贷款余额但无经营回款（通常风险偏高） |
| 正常 | 正常（非零） | $a / b$ | 实际收入负债杠杆率（非负连续值） |

```python
def safe_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    """使用独立负数哨兵码区分分子/分母缺失语义的比率衍生。"""
    both_na = a.isna() & b.isna()
    a_na = a.isna() & b.notna()
    b_na = a.notna() & (b.isna() | (b == 0))
    return pd.Series(
        np.select([both_na, a_na, b_na], [-999.0, -997.0, -998.0], default=a / b),
        index=a.index,
    )


for w in ("last_3m", "last_6m", "last_9m", "last_12m"):
    df_index[f"income_level_{w}"] = safe_ratio(
        df_index[f"loan_mean_{w}"], df_index[f"income_sum_{w}"]
    )
```

### 5.3 同行业相对分位数衍生

不同行业的流水量级与税负率天然存在显著差异（例如批发业流水大、毛利低，制造业固定资产重）。构造**行业内百分位排名（`pct=True`，值域 $(0, 1]$）**而非绝对整数名次，既可剥离行业量纲干扰，又能避免训练集、OOT 与线上样本量变化引起的排名分布漂移（生产部署时可进一步锚定训练集的行业分位数切点）：

```python
rank_cols = (
    "loan_mean_last_12m",
    "income_sum_last_12m",
    "outcome_sum_last_12m",
    "tax_sum_last_12m",
)
for col in rank_cols:
    df_index[f"{col}_industry_pct"] = df_index.groupby("industry")[col].rank(
        ascending=False, pct=True
    )

# 按 ["uuid", "load_date"] 关联违约标签形成 ADS 建模宽表
df_sample = df_index.merge(df_target[["uuid", "load_date", "target"]], on=["uuid", "load_date"])
```

## 6. 分箱验证与初步模型拟合

完成 `ads.t_sample_credit_pre_a` 建模样本组装后，进入指标有效性检验闭环：

1. **批量自动分箱与单调性筛选**：对宽表内候选指标执行决策树或单调分箱，保留满足「单调上升」或「单调下降」且具备业务解释性的变量；
2. **WOE / 指标分值映射**：将原始特征值转换为 WOE（同时将 `-999/-998/-997` 等负数哨兵码独立成箱）；
3. **逻辑回归初步拟合与评估**：检查回归系数符号一致性、p 值显著性，并计算 AUC 与 KS 检验区分度。

以下承接第 5 节组装好的 `df_sample` 宽表，使用 `kivi` 完成端到端单调分箱、WOE 转换与初步逻辑回归验证：

```python
from kivi.binning import monotonic_edges, cut
from kivi.woe import woe_table, woe_transform
from kivi.selection import logistic_regression
from kivi.metrics import roc_auc, ks

candidate_cols = [
    "year",
    "income_sum_last_12m",
    "tax_sum_last_12m",
    "loan_mean_last_12m",
    "income_level_last_12m",
]
special_codes = [-999.0, -998.0, -997.0]

woe_X = pd.DataFrame(index=df_sample.index)
y_sample = df_sample["target"].astype(int)

for col in candidate_cols:
    edges = monotonic_edges(df_sample[col], y_sample, max_bins=5, special=special_codes)
    binned = cut(df_sample[col], edges, special=special_codes)
    tbl = woe_table(binned, y_sample)
    woe_X[col] = woe_transform(binned, tbl)

lr_summary = logistic_regression(woe_X, y_sample)
print(lr_summary[["coef", "p_value"]].round(4))

logit_pred = float(lr_summary.loc["intercept", "coef"]) + woe_X @ lr_summary.loc[candidate_cols, "coef"]
prob_pred = 1.0 / (1.0 + np.exp(-logit_pred))
print(f"ROC AUC = {roc_auc(prob_pred, y_sample):.4f}, KS = {ks(prob_pred, y_sample):.4f}")
```

:::{figure} ../img/practice/sme_indicator_roc_ks.png
:width: 680px
:align: center
:alt: 小微指标体系初步逻辑回归拟合效果ROC曲线与KS区分度

小微指标体系初步逻辑回归拟合效果示例（ROC 曲线与 KS 区分度）
:::

## 7. 实践总结与延伸方向

本实践串联了小微企业风控指标建设的八大核心环节：

1. **流水打标**（基于借贷方向、对手方与摘要识别经营现金流）
2. **标签聚合**（客户 × 月份 × 标签的金额与频次汇总）
3. **时间窗口衍生**（近 3/6/9/12 个月回溯并沉淀为 DWS 长表）
4. **交叉衍生**（构建杠杆率等比率特征并区分缺失语义）
5. **同业排名衍生**（在行业维度内消除量级偏差）
6. **样本宽表组装**（关联表现期违约标签形成 ADS 宽表）
7. **分箱与 WOE 筛选**（检验单调性与 IV/KS 区分能力）
8. **模型初步拟合**（验证指标体系整体预测能力）

后续生产化落地还需结合以下专题深入推进：

- 样本空间设计与表现期充足性验证：参见 [标签定义与样本构造](../modeling/sample_design.md)
- 评分卡分箱、共线性检验与分数映射：参见 [评分卡建设全流程](../modeling/scorecard.md)
- 线上模型稳定性监控与报表体系：参见 [评分卡模型监控](../operations/model_monitoring.md) 与 [风控监控报表体系](../operations/monitoring_reports.md)
- 配套 Python 时间窗口与分箱 API：参阅 [kivi 时点特征指南](https://gchensy.github.io/kivi/zh/user_guide/features.html) 与 [kivi 分箱指南](https://gchensy.github.io/kivi/zh/user_guide/binning.html)
