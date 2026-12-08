# 树模型（XGBoost / LightGBM）与 SHAP 可解释性

> 逻辑回归评分卡凭借高度可解释性与稳健外推能力，长期担任银行信用风险评级与监管内评的基石；而面对小微企业高维非线性数据（多时间窗口税票流水、图谱特征、埋点序列与高缺失率字段），梯度提升决策树（GBDT：XGBoost / LightGBM / CatBoost）往往能带来显著的区分度增益（通常提升 KS 3～8 个百分点）。本篇系统梳理 GBDT 在信贷风控中的工程约束、SHAP 可解释性落地及与评分卡的融合架构。

## 1. 逻辑回归评分卡 vs 梯度提升树（GBDT）

| 对比维度 | 逻辑回归评分卡（WOE + LR） | 梯度提升树（XGBoost / LightGBM） |
| :--- | :--- | :--- |
| **非线性与特征交互** | 依赖人工分箱与手工交叉衍生 | 自动捕捉高阶非线性与特征交互（如「高杠杆 × 营收下滑」） |
| **缺失值处理** | 需显式单独成箱并审慎校验空箱分值 | 原生学习缺失值最优分裂方向，适配小微多源数据覆盖不全场景 |
| **特征规模与共线性** | 通常精选 5～30 个变量，对多重共线性敏感（须控 VIF） | 可容纳数十至数百个特征，对共线性容忍度高 |
| **业务单调性与可解释性** | 天然具备逐箱加分表，审计与业务极易理解 | 须显式配置**单调性约束**并结合 **SHAP** 输出个体归因理由码 |
| **概率校准与外推稳定性** | 输出 Log-Odds 校准良好，跨期漂移较温和 | 原始预测概率易偏离真实违约率，且深树容易过拟合，须严控树深并做二次概率校准 |

## 2. 信贷风控场景下的 GBDT 关键工程约束

将通用机器学习树模型直接套用于金融信贷极易出现「训练集 AUC 0.95、OOT 断崖式暴跌、特征方向违背常识」的问题。生产级风控 GBDT 必须坚守五大约束：

### 2.1 强制单调性约束（Monotone Constraints）

对于业务方向高度明确的强风控特征（例如「历史逾期次数越多风险越高」「近 3 个月硬查询机构数越多风险越高」「稳定纳税年限越长风险越低」），在训练 XGBoost / LightGBM / `HistGradientBoostingClassifier` 时显式声明 `monotone_constraints`（`+1` 单调递增、`-1` 单调递减、`0` 不约束）：

- **防过拟合与抗黑产**：杜绝样本稀疏尾部出现「查询 15 次反比查询 10 次风险低」的锯齿反转；
- **提升 OOT 泛化能力**：显著缩小 Train 与 OOT 之间的 KS 衰减差距；
- **通过内控与监管审计**：确保特征边际风险方向完全贴合信贷逻辑。

### 2.2 浅树强正则化策略

信贷违约事件本身信噪比低、坏样本稀疏，与推荐/点击率模型不同，风控 GBDT 严禁构造过深树结构：

- **树深与叶子数**：`max_depth` 通常控制在 `3～5`（LightGBM `num_leaves` 控制在 `7～20`）；
- **叶节点最小样本量**：`min_child_samples`（或 `min_child_weight`）设为样本总量的 `1%～3%`（确保每个叶节点包含足够数量的坏样本，避免切出孤立噪音叶）；
- **行列采样与正则项**：开启 `subsample`（`0.7～0.8`）、`colsample_bytree`（`0.6～0.8`），加大 `reg_alpha`（L1）与 `reg_lambda`（L2）惩罚，并使用 **OOT 或时间切分验证集** 触发 Early Stopping，严禁随机 K-Fold 泄露未来宏观信息。

### 2.3 不平衡样本处理原则

小微违约率常在 `1%～5%` 之间。在 GBDT 中：

- 若开启 `scale_pos_weight` 或欠采样以加快收敛，模型输出的预测值**不再是真实违约概率**，上线前必须通过 {doc}`calibration_and_master_scale` 中的 Log-Odds 先验修正或保序回归/Platt Scaling 校准至真实 PD 与长期中心趋势（CT）；
- 实务中对 LightGBM / XGBoost 更推荐保持真实先验分布训练（不盲目 1:1 过采样），仅微调学习率与 `min_child_weight`，原生输出概率校准度更优。

## 3. SHAP 可解释性与拒贷理由码（Reason Codes）

为破解树模型「黑箱」痛点并满足监管可解释性及人工信审复核需求，风控团队广泛采用基于博弈论 Shapley 值的 **TreeSHAP**：

$$
f(x) = \phi_0 + \sum_{j=1}^{p} \phi_j(x)
$$

其中 $\phi_0$ 为全量客群基准对数赔率（Base Value），$\phi_j(x)$ 为第 $j$ 个特征对该客户预测风险的边际贡献（正值拉高违约风险、负值降低违约风险）。

**三大落地价值**：

1. **全局特征审计（Summary / Beeswarm Plot）**：横向检视核心特征的重要性排序、方向是否符合单调性预期及是否存在异常离散尾部；
2. **单客户拒贷理由码（Local Waterfall Explanation）**：对被模型拒绝或转人工复审的小微企业，自动提取 $\phi_j(x)$ 最大的 Top-3 风险推升因子并转译为可读业务原因（例如「近 3 个月非银查询机构数偏高」「近半年开票环比大幅下滑」「收入负债杠杆率偏高」），直接推送至信审工作台；
3. **线上漂移归因**：当总分 PSI 告警时，通过对比基期与当期各特征的平均 SHAP 贡献变化，快速定位真正拉动风险分偏移的元凶特征。

## 4. 生产落地融合架构

在银行小微信贷实务中，GBDT 与传统逻辑回归评分卡通常采用以下三种渐进式架构共存，而非简单取代：

```mermaid
flowchart LR
    F["多源小微特征宽表<br/>征信 / 税票 / 流水 / 埋点 / 关联"] --> LR["标准评分卡（A 卡）<br/>可解释 / 监管内评基石"]
    F --> ML["受约束 GBDT 模型<br/>高维非线性 / 强排序增益"]

    ML --> CAL["概率校准（Platt / CT）<br/>+ SHAP 理由码引擎"]
    LR --> BLEND["策略融合层<br/>① 影子验证 ② 二维决策矩阵 ③ 子模型融合入 LR"]
    CAL --> BLEND
    BLEND --> DEC["审批决策 / 额度分层 / 风险定价"]
```

1. **影子模式（Shadow Mode）**：新上线 GBDT 先不参与实盘拒绝，仅静默打分落表，待 6～12 个月表现期成熟后对比其与线上 A 卡的 OOT KS/Lift 增量；
2. **二维决策矩阵（Dual-Score Matrix）**：将传统 A 卡分作为横轴、GBDT 校准风险分作为纵轴，在 A 卡灰区（临界分数段）利用 GBDT 精准捞回优质客户（Swap-in）并拦截隐性高危客户（Swap-out）；
3. **子模型融合（Stacking / Nested Sub-model）**：将高维非标数据源（如对公流水时序、埋点序列或关联图谱）先用 GBDT 压缩输出单个经过交叉验证（Out-of-Fold）的子模型分，再作为子模块与核心财务/征信指标一同接入顶层逻辑回归总模型。

## 5. 可运行示例：带单调性约束的 GBDT 与概率校准

以下代码演示在 `scikit-learn` 生态（亦无缝对应 `lightgbm` / `xgboost`）中施加单调性约束训练梯度提升树，并使用 `kivi` 评估排序区分度与校准度：

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from kivi.datasets import make_applications
from kivi.metrics import roc_auc, ks, brier_score

# 1. 生成模拟信贷申请样本，选取已放款有表现样本（approved=True）按顺序切分训练与验证集
apps = make_applications(n_applicants=8_000, rng=42)
booked = apps.loc[apps["approved"]].reset_index(drop=True)
feature_cols = ["age", "income", "debt_to_income", "inquiries"]
# 业务单调性约束：+1 表示取值越大违约风险越高，-1 表示越高越安全，0 不约束
monotone_cst = [0, -1, 1, 1]

split = int(len(booked) * 0.75)
X_train, y_train = booked.loc[: split - 1, feature_cols], booked.loc[: split - 1, "target"].astype(int)
X_val, y_val = booked.loc[split:, feature_cols], booked.loc[split:, "target"].astype(int)

# 2. 训练浅树强正则 + 单调性约束 GBDT
gbdt = HistGradientBoostingClassifier(
    max_depth=3,
    max_leaf_nodes=8,
    min_samples_leaf=80,
    learning_rate=0.05,
    max_iter=200,
    l2_regularization=5.0,
    monotonic_cst=monotone_cst,
    random_state=42,
)
gbdt.fit(X_train, y_train)

# 3. 验证集排序能力与概率准确度评估（kivi.metrics 约定得分越大代表风险越高）
val_pd = gbdt.predict_proba(X_val)[:, 1]
print(f"Val AUC   = {roc_auc(val_pd, y_val):.4f}")
print(f"Val KS    = {ks(val_pd, y_val):.4f}")
print(f"Val Brier = {brier_score(val_pd, y_val):.4f}")
```

*(若在生产环境使用 `lightgbm.LGBMClassifier` 或 `xgboost.XGBClassifier`，只需将 `monotonic_cst` 替换为 `monotone_constraints`，并配合 `shap.TreeExplainer(model).shap_values(X_val)` 即可直接生成单样本 SHAP 归因解释。)*

## 延伸阅读

- 标准逻辑回归评分卡建设与分数映射：参见 {doc}`scorecard`
- 机器学习模型输出概率的 Platt / Isotonic 校准与主标尺对接：参见 {doc}`calibration_and_master_scale`
- 上线后 PSI/CSI 与概念漂移监控：参见 {doc}`../operations/model_monitoring`
- 配套 Python 模型评估与校准工具：参阅 [kivi 评估指标指南](https://gchensy.github.io/kivi/zh/user_guide/metrics.html) 与 [kivi 校准指南](https://gchensy.github.io/kivi/zh/user_guide/calibration.html)
