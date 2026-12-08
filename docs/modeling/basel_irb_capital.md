# 巴塞尔内部评级法（IRB）监管资本与 RWA 计量

> 如果说预期信用损失（{doc}`ecl`）解决的是「正常年份里需要计提多少拨备、定价要覆盖多少均值风险成本」，那么巴塞尔内部评级法（Internal Ratings-Based Approach，IRB）解决的则是「在千年一遇的极端经济衰退冲击下，银行必须储备多少资本缓冲才不至于破产」。本篇从 Vasicek 单因子渐近模型出发，系统推导资产相关性 $R$（含小微企业规模调整）、期限调整因子 $b(\text{PD})$、非预期损失资本要求 $K$ 与风险加权资产（RWA）计量公式，并打通至 RAROC 风险底线定价与 `kivi.capital` Python 实战。

## 1. 预期损失（EL）、非预期损失（UL）与资本缓冲

在商业银行全面信用风险管理体系中，资产组合未来一年内的信用损失分布具有典型的**左高右拖尾（厚尾偏态）**特征，按损失区段划分为三层防线：

| 损失层级 | 数学含义 | 吸收机制与管理归口 | 对应核心模块 |
| :--- | :--- | :--- | :--- |
| **预期损失（EL）** | 损失分布的均值：$\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$ | 纳入贷款风险定价，并通过**贷款损失准备金（拨备 / IFRS 9 ECL）**按期计提核销 | {doc}`ecl` |
| **非预期损失（UL）** | 极端置信水平（巴塞尔 IRB 取 $q = 99.9\%$）下的条件损失减去预期损失：$\text{UL} = \text{VaR}_{99.9\%} - \text{EL}$ | 由银行**监管资本（RC）**或内部**经济资本（EC）**吸收，并要求资本回报（ROE / RAROC） | 本篇（IRB / RWA） |
| **极端尾部压力损失** | 超越 $99.9\%$ 置信区间的极端系统性灾难事件（$0.1\%$ 尾部） | 通过宏微观压力测试、储备资本（2.5%）与逆周期资本缓冲（0%～2.5%）及应急处置预案应对 | 全面压力测试与资本规划 |

根据巴塞尔协议 III 终稿（Basel Framework CRE31 / CRE32）及中国国家金融监督管理总局《商业银行资本管理办法》（2023 年第 4 号令，2024 年 1 月 1 日起施行），信用风险加权资产计量分为三档方法：

1. **权重法（Standardized Approach，SA）**：依据监管预设的风险权重表（如符合标准的小微企业债权 75%、一般公司债权 100%）直接乘以风险暴露计量 RWA；
2. **初级内部评级法（Foundation IRB，F-IRB）**：银行仅内部估计 **PD**，而 **LGD**（如中国 2023 新规下非金融机构一般公司高级无抵质押债权为 `40%`、金融机构为 `45%`、次级债权为 `75%`）、**EAD/CCF** 与有效期限 **$M$（默认 `2.5` 年）** 均采用监管设定值；
3. **高级内部评级法（Advanced IRB，A-IRB）**：银行内部自主估计 **PD、衰退期 LGD（Downturn LGD）、EAD/CCF** 及有效期限 **$M$**。需注意：巴塞尔 III 终稿与中国 2023 新规对大型企业（年营收超过 5 亿欧元 / 30 亿元人民币）和金融机构取消了 A-IRB 使用资格（仅允许 F-IRB），并对全部采用内部模型的银行施加 **72.5% 的资本底线（Output Floor）** 约束。

:::{note}
**监管资本缓冲与 $12.5$ 倍乘数由来**：巴塞尔最低总资本充足率红线为 $8\%$（核心一级资本 $4.5\%$ + 其他一级资本 $1.5\%$ + 二级资本 $2\%$），因此每 $1$ 元监管资本要求 $K \cdot \text{EAD}$ 折算为风险加权资产时需乘以 $1 / 8\% = 12.5$，即 $\text{RWA} = 12.5 \times K \times \text{EAD}$。在此之上，商业银行还须叠加坡度为 `2.5%` 的储备资本、`0%～2.5%` 的逆周期资本以及系统重要性银行附加资本。
:::

## 2. Vasicek 单因子渐近信用风险模型（ASRF）

巴塞尔 IRB 风险权重函数的理论基石是 Vasicek（2002）单因子组合模型与 Gordy（2003）提出的**渐近单风险因子（Asymptotic Single Risk Factor，ASRF）**框架。

### 2.1 结构化资产价值与条件违约概率

延续 Merton 结构化信用风险思想，令第 $i$ 个借款人的标准化资产收益率（潜在信用状况）$A_i \sim \mathcal{N}(0, 1)$ 由一个全经济共有的**系统性因子（宏观经济状态）$Z$** 与借款人自身的**特质风险因子 $\varepsilon_i$** 线性驱动：

$$
A_i = \sqrt{R}\,Z + \sqrt{1 - R}\,\varepsilon_i
$$

其中 $Z \sim \mathcal{N}(0, 1)$，$\varepsilon_i \sim \mathcal{N}(0, 1)$，且 $Z$ 与全部 $\varepsilon_i$、以及任意两借款人的特质因子 $\varepsilon_i, \varepsilon_j\,(i \ne j)$ 均相互独立。参数 $R \in [0, 1)$ 称为**资产相关性（Asset Correlation）**，度量借款人资产价值变动中由宏观系统性波动所解释的方差占比（任意两借款人资产收益的相关系数即为 $\text{Corr}(A_i, A_j) = R$）。

记借款人的长期无条件违约概率（跨周期 TTC PD）为 $\text{PD}$，则其违约阈值为 $c_i = \Phi^{-1}(\text{PD})$（$\Phi$ 为标准正态累积分布函数）。当且仅当 $A_i < \Phi^{-1}(\text{PD})$ 时该借款人违约。在给定宏观经济状态 $Z = z$（正值代表经济景气、负值代表经济衰退）的条件下，各借款人违约相互独立，且**条件违约概率（时点 PIT PD）**为：

$$
\text{PD}(z) = \mathbb{P}\!\left(A_i < \Phi^{-1}(\text{PD}) \mid Z = z\right)
= \Phi\!\left(\frac{\Phi^{-1}(\text{PD}) - \sqrt{R}\,z}{\sqrt{1 - R}}\right)
$$

反之，给定某年份观测到的真实组合违约率 $\text{DR}$，亦可反向解出该年度隐含的宏观系统性因子：

$$
z = \frac{\Phi^{-1}(\text{PD}) - \sqrt{1 - R}\,\Phi^{-1}(\text{DR})}{\sqrt{R}}
$$

### 2.2 组合不变性与 99.9% 置信分位数

Gordy（2003）证明，若满足两项核心假设——① 组合中存在单一系统性风险因子 $Z$；② 资产组合高度分散（单户风险暴露占比趋近于 0，即无限粒度组合）——则由大数定律，特质风险 $\varepsilon_i$ 在组合层面完全相互抵消，全组合违约损失率的 $q$ 分位数直接等于将宏观因子固定在最坏 $(1 - q)$ 下分位点 $z_q = -\Phi^{-1}(q)$ 时的条件期望损失。

巴塞尔监管将置信水平定为 **$q = 99.9\%$**（对应每 1,000 年一遇的极端衰退冲击，$z_{0.999} = -\Phi^{-1}(0.999) \approx -3.0902$），此时单笔资产的**压力违约概率**为：

$$
\text{PD}_{\text{stress}} = \Phi\!\left(\frac{\Phi^{-1}(\text{PD}) + \sqrt{R}\,\Phi^{-1}(0.999)}{\sqrt{1 - R}}\right)
$$

这一结论赋予了 IRB 公式极为宝贵的**组合不变性（Portfolio Invariance）**：新增一笔小微贷款所带来的边际资本要求，仅取决于该笔贷款自身的 $\text{PD}$、$\text{LGD}$、$M$ 与资产类别，而无需将其纳入全行数十万笔资产的联合协方差矩阵中重新计算，从而使监管规则具备跨银行可比性与工程可落地性。

:::{tip}
**从历史违约率序列估计资产相关性与低违约组合（LDP）校准**：
- 当拥有多年历史违约率序列时，可利用 Vasicek 矩估计（`kivi.capital.vasicek_fit`）求解二元正态方程 $\Phi_2(\Phi^{-1}(m), \Phi^{-1}(m); \rho) - m^2 = s^2$（其中 $m, s^2$ 为样本均值与样本方差），同时得到长期平均 PD 与实证资产相关性 $\rho$；
- 对于历史违约数极少甚至为零的高等级白名单组合（Low Default Portfolio，LDP），可采用 Pluto & Tasche（2005）**最审慎估计法**（`kivi.capital.most_prudent_pd`），在保证等级风险单调性的前提下，合并当前及更差等级的样本量与违约数，反推出指定置信度（如 90% 或 95%）下的 PD 保守上界。
:::

## 3. 资产相关性 $R$：公司、中小企业规模调整与零售对比

巴塞尔 IRB 并非对所有客群采用固定资产相关性，而是按资产类别分别设定，并针对**公司类**与**其他零售类**设计了随 PD 增大而单调递减的指数加权插值公式：

$$
w(\text{PD}; k) = \frac{1 - e^{-k \cdot \text{PD}}}{1 - e^{-k}}, \qquad
R = R_{\min} \cdot w(\text{PD}; k) + R_{\max} \cdot \left(1 - w(\text{PD}; k)\right)
$$

**为何 $R$ 与 $\text{PD}$ 呈负相关？** 实证研究表明，高信用等级大型企业（低 PD）的经营高度嵌入宏观产业链，违约主要由全经济系统性衰退诱发，故相关性接近上限（$0.24$）；而高违约概率的弱资质企业（高 PD）更容易因自身管理失误、单一大客户流失或现金流断裂等**个体特质原因**违约，受宏观单因子支配程度反而更低（相关性趋近下限 $0.12$）。这一机制也客观上平缓了高风险资产的资本陡升幅度。

### 3.1 五大资产类别相关性与期限适用规则对比

| IRB 资产类别（`asset_class`） | 适用客群与债项范围 | 资产相关性 $R$ 公式 / 取值 | 衰减系数 $k$ | 是否适用期限调整 |
| :--- | :--- | :--- | :---: | :---: |
| **一般公司、主权、银行（`corporate`）** | 大中型企业、中小企业、主权及银行等非零售机构 | $0.12\,w + 0.24\,(1 - w)$（可叠加 SME 规模调减或金融机构 $\times 1.25$ 调增） | $50$ | **是** |
| **高波动商用房地产（`hvcre`）** | 高波动商业地产项目融资 | $0.12\,w + 0.30\,(1 - w)$ | $50$ | **是** |
| **个人住房抵押贷款（`mortgage`）** | 居住用房地产抵押零售贷款 | 固定 $R = 0.15$ | — | 否 |
| **合格循环零售（`revolving`）** | 信用卡、无抵押个人循环授信额度 | 固定 $R = 0.04$ | — | 否 |
| **其他零售（`other_retail`）** | 个人消费贷、个体工商户及**符合监管零售标准的小微企业贷款** | $0.03\,w + 0.16\,(1 - w)$ | $35$ | 否 |

*(注：针对大型受监管金融机构或非受监管金融机构敞口，巴塞尔 III 与中国 2023 新规要求对相关性乘以 **1.25 倍**的系统性关联乘数，对应 `financial=True`，且不可与中小企业规模调减同时适用。)*

### 3.2 小微企业（SME）规模调整与「监管零售」资本红利

小微风控在资本计量层面享有两层逐级递增的政策红利，是商业银行大力发展普惠小微业务的重要财务动因：

1. **第一层：公司类项下的中小企业规模调整（Firm-Size Adjustment）**
   对于纳入公司风险暴露的中小企业（SME），监管认可其个体特质风险占比更高、对单一宏观因子敏感度低于巨头企业，允许按企业年营业收入 $S$ 对资产相关性最多扣减 **$0.04$**：

   $$
   R_{\text{SME}} = R_{\text{corp}}(\text{PD}) - 0.04 \times \left(1 - \frac{\min(\max(S, l), u) - l}{u - l}\right)
   $$

   - **巴塞尔国际口径（CRE31.8）**：年销售额区间 $[l, u] = [5, 50]$ 百万欧元（`turnover_range=(5.0, 50.0)`）；当 $S \le 500$ 万欧元时享受满额 $0.04$ 调减，当 $S \ge 5{,}000$ 万欧元时调减归零；
   - **中国 2023 年《商业银行资本管理办法》（附件 6）口径**：年营业收入区间为 **3,000 万元至 3 亿元人民币**，对应千万元单位 `turnover_range=(3.0, 30.0)`。

2. **第二层：划入「合格监管零售（`other_retail`）」的阶跃式资本节约**
   若小微企业授信满足监管零售准入标准（如中国 2023 新规要求的单户授信总额不超过 **1,000 万元人民币**、满足高度分散度及按组合池化管理条件），即可从公司类迁入「其他零售（`other_retail`）」：
   - 资产相关性 $R$ 从公司类的 $0.12 \sim 0.24$（SME 调减后 $0.08 \sim 0.20$）骤降至 **$0.03 \sim 0.16$**；
   - **彻底免除期限调整因子 $\text{MA}$**。
   在相同 $\text{PD} = 1.5\%$、$\text{LGD} = 45\%$、$M = 2.5$ 年条件下，单笔小微贷款的风险权重可从一般公司的 **`105.6%`** 降至 SME 规模调整（年营收 5,000 万元）后的 **`83.8%`**，若符合监管零售更可骤降至 **`53.4%`**（详见第 7 节代码实算），资本占用几乎减半！

## 4. 期限调整因子 $b(\text{PD})$ 与有效期限 $M$

Vasicek 单因子模型本身仅度量 **1 年期内是否发生违约** 的违约模式损失（Default Mode）。但对于期限超过 1 年的公司类贷款，即便借款人在第 1 年未违约，其信用评级仍可能发生显著下迁（Credit Migration），导致贷款信用利差走阔、市场公允价值（Mark-to-Market）受损；且剩余期限 $M$ 越长、初始信用等级越高（PD 越低），未来下迁空间与久期敏感度越大。

为此，巴塞尔 IRB 对公司类（`corporate`、`hvcre`）引入**平滑期限调整因子（Maturity Adjustment）**：

$$
b(\text{PD}) = \left(0.11852 - 0.05478 \cdot \ln \text{PD}\right)^2
$$

$$
\text{MA}(\text{PD}, M) = \frac{1 + (M - 2.5)\,b(\text{PD})}{1 - 1.5\,b(\text{PD})}
$$

实务执行要点：

- **有效期限 $M$ 的取值**：初级法（F-IRB）下统一取监管默认期限 $M = 2.5$ 年（此时分子为 $1$，仅保留 $1 / (1 - 1.5\,b)$ 的基准期限溢价）；高级法（A-IRB）下按合约现金流加权平均期限计算 $M = \frac{\sum_t t \cdot CF_t}{\sum_t CF_t}$，并按监管要求截断在 $[1, 5]$ 年区间内（部分短期自偿性贸易融资可豁免 1 年下限）；
- **零售敞口不适用期限调整**：由于零售小微贷款笔均小、无活跃二级交易市场且银行以持有到期摊余成本核算为主，三类零售资产均不乘以 $\text{MA}(\text{PD}, M)$；
- **PD 下限（PD Floor）与数学奇点规避**：注意到当 $\text{PD} \le 2.927 \times 10^{-6}$ 时，分母 $1 - 1.5\,b(\text{PD}) \le 0$ 会触发除零或负值发散（甚至在 $\text{PD} < 10^{-5}$ 时就会因斜率爆炸导致风险权重随 PD 降低反而上升）。巴塞尔 III 终稿（CRE32.4）与中国 2023 新规（第 91 条）强制设定公司及一般零售的 **PD 下限为 `0.05%`（5 bps）**（合格循环零售循环户为 `0.10%`，主权无下限），在工程实现中必须在调用资本公式前先执行 `np.maximum(pd, 0.0005)`。

## 5. 资本要求 $K$、RWA 计量与端到端架构流

综合第 2～4 节推导，非违约风险暴露（$0 < \text{PD} < 1$）的单位敞口监管资本要求 $K$ 为：

$$
K = \text{LGD}_{\text{downturn}} \cdot \left[\Phi\!\left(\frac{\Phi^{-1}(\text{PD}) + \sqrt{R}\,\Phi^{-1}(0.999)}{\sqrt{1 - R}}\right) - \text{PD}\right] \cdot \underbrace{\frac{1 + (M - 2.5)\,b(\text{PD})}{1 - 1.5\,b(\text{PD})}}_{\text{仅适用于公司类与 HVCRE}}
$$

对于**已违约风险暴露（$\text{PD} = 100\%$）**，不再套用 Vasicek 分布公式，其监管资本要求为衰退期违约损失率与当前最佳预期损失估计（ELBE）之差的非负部分：

$$
K_{\text{default}} = \max\!\left(0,\; \text{LGD}_{\text{downturn}} - \text{ELBE}\right)
$$

据此得到单笔风险暴露的风险权重（RW）与风险加权资产（RWA）：

$$
\text{RW} = 12.5 \times K, \qquad \text{RWA} = 12.5 \times K \times \text{EAD}
$$

:::{important}
**巴塞尔 II 与巴塞尔 III 终稿的关键参数变迁**：2006 年版巴塞尔 II 曾在 RWA 公式中额外乘以 `1.06` 的校准乘数（对应 `kivi.capital.capital_requirement(..., scaling=1.06)`）；**巴塞尔 III 终稿（CRE31）与中国 2023 年《商业银行资本管理办法》已正式取消 `1.06` 乘数**（即 `scaling=1.0`），同时将公司类 PD 下限从 `0.03%` 提升至 `0.05%`。复现历史监管口径或内部审计对标时须显式确认版本参数。
:::

以下 Mermaid 流程图完整呈现从信用评级三要素与企业特征出发，经由 IRB 监管资本计量引擎直至 RWA 与 RAROC 业务定价闭环的端到端计算链路：

```mermaid
flowchart LR
    subgraph IN["1. 内部评级参数与债项属性"]
        P1["长期跨周期 PD<br/>(经 CT 校准并施加 0.05% 下限)"]
        P2["衰退期 LGD<br/>(Downturn LGD)"]
        P3["违约风险敞口 EAD<br/>(表内余额 + CCF × 未用额度)"]
        P4["有效期限 M 与资产属性<br/>(资产类别 / 企业年营收 S)"]
    end

    subgraph ENGINE["2. 巴塞尔 IRB 资本计量核心引擎"]
        R["资产相关性 R<br/>(公司 0.12~0.24 / SME 规模调减<br/>/ 零售 0.03~0.16)"]
        B["期限调整因子 MA<br/>(b(PD) 与 M, 仅公司/HVCRE)"]
        K["非预期损失资本要求 K<br/>(99.9% 条件损失 − 预期损失)"]
    end

    subgraph OUT["3. 监管报送与风险定价闭环"]
        RWA["风险加权资产 RWA<br/>(RWA = 12.5 × K × EAD)"]
        EL["预期损失 EL / 拨备<br/>(EL = PD × LGD × EAD)"]
        RAROC["经济资本与 RAROC 决策<br/>(风险底线定价 / 限额配置)"]
    end

    P1 --> R
    P4 --> R
    P1 --> B
    P4 --> B
    P1 --> K
    P2 --> K
    R --> K
    B --> K
    K --> RWA
    P3 --> RWA
    P1 --> EL
    P2 --> EL
    P3 --> EL
    RWA --> RAROC
    EL --> RAROC
```

## 6. 衔接 RAROC 与风险底线定价闭环

在银行实际经营中，IRB 资本计量的价值绝不仅限于合规报送，更核心的是通过**经风险调整的资本收益率（RAROC）**将风险模型、拨备计提与业务定价打通（衔接 {doc}`../operations/profitability_analysis` 第 4 节）：

$$
\text{RAROC} = \frac{\text{利息及中间业务收入} - \text{资金成本 (FTP)} - \text{运营成本} - \text{预期损失 (EL)}}{\text{经济资本 (EC)}}
$$

其中分子扣减来自 {doc}`ecl` 的预期损失率 $\text{EL}\% = \text{PD} \times \text{LGD}$，分母 $\text{EC}$ 在商业银行实务中常以监管资本 $K \cdot \text{EAD}$（或更高置信度如 `99.95%` 下的自定义相关性资本要求）作为计量基准。要求单笔业务 $\text{RAROC} \ge \text{目标 ROE}$（资本最低回报率，如 `12%`～`15%`），即可直接反解出**单户风险底线利率**：

$$
r_{\text{底线}} = r_{\text{FTP}} + r_{\text{运营}} + \underbrace{\text{PD} \times \text{LGD}}_{\text{预期损失率 EL\%}} + \underbrace{K \times \text{目标 ROE}}_{\text{资本回报要求}}
$$

这一公式清晰量化了前文所述的「小微资本节约效应」：当一笔小微经营贷（$\text{PD}=1.5\%, \text{LGD}=45\%, M=2.5$ 年）因满足监管零售口径而将资本要求 $K$ 从一般公司的 `8.45%`（SME 规模调整后 `6.71%`）降至 `4.27%` 时，在 `12%` 的目标 ROE 下，资本回报成本从 `1.01%` 降至 `0.51%`，仅资本节约一项便可让利约 **`50 bps`（0.50 个百分点）**，既提升普惠客群价格竞争力，又显著改善银行单笔 RAROC。

## 7. 配套 `kivi.capital` Python 实战示例

`kivi.capital` 模块原生实现了巴塞尔 CRE31 与中国 2023《商业银行资本管理办法》（附件 6）的全部核心风险权重函数、Vasicek 单因子情景转换、矩估计拟合及 Pluto-Tasche 最审慎 PD 估计（完整 API 文档与边界约束说明参见 [kivi 监管资本与 Vasicek 模型指南](https://gchensy.github.io/kivi/zh/user_guide/capital.html)）。

以下自包含代码完整演示五个高频实务场景：① 对比一般公司、SME 规模调整（中国 3,000 万～3 亿元口径）与合格监管零售的 $R$、$K$、RWA 差异；② 计算对应风险底线定价；③ 将 TTC PD 映射为不同宏观情景与 99.9% 压力情景下的 PIT PD；④ 用历史违约率拟合实证相关性并反推各年宏观因子；⑤ 计算低违约组合（LDP）的最审慎 PD 上界：

```python
import numpy as np
import pandas as pd
from kivi.capital import (
    asset_correlation,
    capital_requirement,
    conditional_pd,
    most_prudent_pd,
    systematic_factor,
    vasicek_fit,
)

# 1. 同一笔 PD=1.5%, LGD=45%, EAD=500 万元, M=2.5 年的小微授信在不同 IRB 资产类别下的资本对比
# 中国 2023《商业银行资本管理办法》中小企业规模调整区间为年营收 3,000 万元～3 亿元，即千万元口径 (3.0, 30.0)
pd_val, lgd_val, ead, maturity = 0.015, 0.45, 5_000_000.0, 2.5

r_corp = asset_correlation(pd_val, asset_class="corporate")
k_corp = capital_requirement(pd_val, lgd_val, asset_class="corporate", maturity=maturity)

r_sme = asset_correlation(
    pd_val, asset_class="corporate", turnover=5.0, turnover_range=(3.0, 30.0)
)
k_sme = capital_requirement(
    pd_val,
    lgd_val,
    asset_class="corporate",
    maturity=maturity,
    turnover=5.0,
    turnover_range=(3.0, 30.0),
)

r_retail = asset_correlation(pd_val, asset_class="other_retail")
k_retail = capital_requirement(pd_val, lgd_val, asset_class="other_retail")

summary = pd.DataFrame(
    {
        "资产相关性 R": [r_corp, r_sme, r_retail],
        "资本要求 K": [k_corp, k_sme, k_retail],
        "风险权重 RW": [12.5 * k_corp, 12.5 * k_sme, 12.5 * k_retail],
        "RWA(万元)": [12.5 * k * ead / 1e4 for k in (k_corp, k_sme, k_retail)],
    },
    index=["一般公司(营收>=3亿)", "中小企业SME(营收5000万)", "合格监管零售(其他零售)"],
)
print(summary.round(4))

# 2. 衔接 RAROC 与风险底线定价（假设 FTP=3.0%, 运营费率=1.2%, 目标 ROE=12%）
ftp, opex, target_roe = 0.03, 0.012, 0.12
el_rate = pd_val * lgd_val
for label, k_val in [("一般公司", k_corp), ("中小企业SME", k_sme), ("监管零售", k_retail)]:
    floor_rate = ftp + opex + el_rate + k_val * target_roe
    print(
        f"{label:10s} | EL% = {el_rate:.2%} | 资本成本 = {k_val * target_roe:.2%} | 底线定价 = {floor_rate:.2%}"
    )

# 3. Vasicek 单因子情景压力测试：TTC PD -> 不同宏观情景下的 PIT PD（含 99.9% IRB 压力情景）
pit_scenarios = conditional_pd(pd_val, correlation=r_sme, factor=[1.5, 0.0, -1.5, -2.5])
pit_irb_stress = conditional_pd(pd_val, correlation=r_sme, level=0.999)
print("情景 PIT PD (景气/中性/轻度衰退/深度衰退):", np.round(pit_scenarios, 4))
print(f"99.9% 极端衰退条件 PD: {pit_irb_stress:.4%}")

# 4. 基于历史年度违约率序列拟合长期 PD 与实证资产相关性，并反推各年隐含系统性因子 z
hist_dr = [0.008, 0.011, 0.014, 0.029, 0.019, 0.012, 0.009, 0.016]
fitted_pd, fitted_rho = vasicek_fit(hist_dr)
implied_z = systematic_factor(hist_dr, fitted_pd, correlation=fitted_rho)
print(f"Vasicek 拟合结果: 长期 PD = {fitted_pd:.4%}, 实证相关性 rho = {fitted_rho:.4f}")
print("各年隐含宏观因子 z:", np.round(implied_z, 3))

# 5. 低违约组合（LDP）Pluto-Tasche 最审慎 PD 上界（如优质白名单客群 3 个等级均 0 违约）
ldp_bounds = most_prudent_pd([0, 0, 0], [120, 350, 280], level=0.90, correlation=0.12)
print("LDP 90% 置信度最审慎 PD 上界:", np.round(ldp_bounds, 4))
```

## 延伸阅读

- 预期信用损失（ECL = PD × EAD × LGD）与 IFRS 9 三阶段拨备测算：参见 {doc}`ecl`
- 长期中心趋势（CT）概率校准与全行主标尺设计：参见 {doc}`calibration_and_master_scale`
- 放款口径、日均余额口径、IRR 与 RAROC 产品盈利分析：参见 {doc}`../operations/profitability_analysis`

---

## 参考资料

- [1] Basel Committee on Banking Supervision (BCBS). *Basel Framework — CRE31: IRB approach: risk weight functions* & *CRE32: IRB approach: risk components*.
- [2] 国家金融监督管理总局：《商业银行资本管理办法》（2023 年第 4 号令），附件 6《信用风险内部评级法风险加权资产计量规则》。
- [3] Oldrich A. Vasicek. *The Distribution of Loan Portfolio Value*. Risk, 15(12), 2002, pp. 160–162.
- [4] Michael B. Gordy. *A Risk-Factor Model Foundation for Ratings-Based Bank Capital Rules*. Journal of Financial Intermediation, 12(3), 2003, pp. 199–232.
- [5] Katja Pluto & Dirk Tasche. *Thinking Positively*. Risk, 18(8), 2005, pp. 72–78.
