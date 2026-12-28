# kivi-book · 中文小微风控业务知识库

**kivi-book** 是面向银行与普惠金融小微企业信贷场景的开源中文风控业务知识库，基于 **Sphinx + MyST Markdown + PyData Sphinx Theme** 构建，配套开源风控分析工具包 [kivi](https://github.com/gchensy/kivi)。在线阅读：[gchensy.github.io/kivi-book](https://gchensy.github.io/kivi-book/)。

## 知识库目录结构

全库按小微信贷风控完整业务链路组织为五大核心板块（共 33 篇专题文档）：

```text
docs/
├── index.md                              # 知识库首页与全景导航
├── intro/                                # 1. 入门与业务全景
│   ├── risk_basics.md                    #    风控入门与信贷禁入行业
│   ├── credit_process.md                 #    信贷贷前/贷中/贷后全流程
│   ├── glossary.md                       #    风控核心专业术语手册
│   ├── credit_data_overview.md           #    企业与个人信贷数据版图概览
│   └── inclusive_customer_tags.md        #    普惠客户标签体系设计
├── data/                                 # 2. 数据源与小微指标体系
│   ├── personal_credit_report.md         #    实控人二代个人征信解读与多头衍生指标
│   ├── credit_bureau_queries.md          #    主流小微产品征信查询要求与客群画像
│   ├── tax_data.md                       #    税务数据口径与财税造假识别
│   ├── invoice_data.md                   #    发票数据分析与发票贷风控应用
│   ├── data_tracking.md                  #    客户端数据埋点与行为分析
│   └── indicator_practice.md             #    小微指标体系构建框架与大数据实践（DWD→DWS→ADS）
├── modeling/                             # 3. 评分卡与信用评级方法论
│   ├── sample_design.md                  #    标签定义、表现期验证与样本构造
│   ├── scorecard.md                      #    评分卡建设全流程与分数映射
│   ├── gbdt_and_shap.md                  #    树模型（XGBoost/LightGBM）与 SHAP 可解释性
│   ├── reject_inference.md               #    拒绝推断（截断法与模糊展开）
│   ├── calibration_and_master_scale.md   #    概率校准、长期 CT 与主标尺设计
│   ├── ecl.md                            #    预期信用损失（ECL）与 PD/EAD/LGD 测算
│   └── basel_irb_capital.md              #    巴塞尔 IRB 监管资本、RWA 计量与 RAROC 衔接
├── strategy/                             # 4. 策略、授信额度与反欺诈
│   ├── sme_loan_strategy.md              #    小企业经营性贷款模型策略设计
│   ├── credit_limit_strategy.md          #    小微额度策略与全生命周期额度管理
│   ├── credit_limit_modeling.md          #    额度模型构建与六维限额决策框架
│   ├── decision_tree_rules.md            #    决策树挖掘与转译信贷规则
│   ├── strategy_experimentation.md       #    策略实验、A/B 测试与 Swap Set 置换矩阵
│   ├── channel_risk.md                   #    渠道获客生态与渠道风控管理
│   ├── anti_fraud.md                     #    小微反欺诈体系与核心指标
│   ├── relationship_graph.md             #    企业关联关系与下游客户风险传导
│   └── associated_risk.md                #    普惠金融关联风险图谱可视化
└── operations/                           # 5. 贷后、监控与盈利分析
    ├── post_loan_collection.md           #    贷后催收分层策略与催收评分卡（C 卡）
    ├── model_monitoring.md               #    模型前后端监控、二项检验与赫芬达尔指数
    ├── monitoring_reports.md             #    风控监控报表体系（15 套核心报表）
    ├── profitability_analysis.md         #    信贷产品盈利分析（APR 与 IRR 双口径）
    ├── ai_and_rpa.md                     #    AI 与 RPA 在小微票税贷中的应用
    └── new_scenarios.md                  #    隐私计算、GAN 数据合成与小微风控新场景
```

## 本地构建与预览

推荐使用 [`uv`](https://docs.astral.sh/uv/) 创建隔离环境并严格构建文档（警告视为错误）：

```bash
# 1. 安装文档构建依赖至本地 .venv
uv sync --group docs --no-install-project

# 2. 严格模式构建静态 HTML（0 warnings / 0 errors）
.venv/bin/sphinx-build -W -b html docs docs/_build/html

# 3. 本地预览
python3 -m http.server -d docs/_build/html 8000
```

随后在浏览器打开 <http://127.0.0.1:8000> 即可查阅并体验中文全文检索、浅色/深色主题切换、LaTeX 公式与 Mermaid 流程图渲染。

## 端到端演示脚本

[`scripts/sme_end_to_end_demo.py`](scripts/sme_end_to_end_demo.py) 用一份固定种子的合成小微企业面板数据，基于 kivi 串联全书核心方法（DWD→DWS→ADS 指标加工 → 单调分箱与 WOE/IV → VIF + 逻辑回归评分卡 → 单调约束 GBDT → 拒绝推断 → CT 校准与主标尺 → IFRS 9 ECL → OOT PSI 与二项检验监控），并内置自检断言，可作为文档各章节示例的统一可运行参考（需已安装 kivi）：

```bash
python scripts/sme_end_to_end_demo.py
```

## 配套开源项目

- **[kivi](https://github.com/gchensy/kivi)**：开源 Python 信用风险分析工具包，提供时点窗口特征、分箱、WOE/IV、拒绝推断、评分卡、概率校准与主标尺、PSI/CSI 监控、Vintage 分析、巴塞尔监管资本与 IFRS 9 预期信用损失计算。
- **[kivi 使用文档](https://gchensy.github.io/kivi/)**：中英双语 API 参考与端到端建模教程。

## 开源许可与内容说明

- 本仓库的**文档构建配置、主题样式与自动化脚本**采用 [MIT License](LICENSE) 开源；
- 本仓库中**作者原创撰写与系统重构的知识库正文、代码与 Mermaid 图表**采用 **CC BY 4.0（署名 4.0 国际许可协议）** 发布，详见 [LICENSE](LICENSE)；
- 部分章节末尾标注了外部公开参考链接的行业资料整理笔记（含少量行业公开示例截图）仅用于非商业开源学习交流，原图文版权归对应原作者所有。如有版权疑义，请通过 GitHub Issue 联系移除或替换。
