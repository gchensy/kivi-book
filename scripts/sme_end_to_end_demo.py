"""小微企业信贷风控端到端统一演示（kivi-book × kivi）。

用 **一份** 合成小微企业面板数据，串联全书各章节的核心方法：

    1. DWD  明细层：企业画像 + 月度对公流水（借贷标志 / 对方户名 / 摘要）+ 贷款余额台账
    2. DWS  汇总层：流水打标后按 3/6/12 个月窗口聚合（流量求和、存量取均值/峰值）
    3. ADS  宽表层：负数哨兵码比率（-999/-998/-997）+ 行业内百分位排名 + 违约标签
    4. 单调分箱与 WOE / IV
    5. VIF 共线性检验 + 逻辑回归评分卡（PDO 分数映射）
    6. 单调性约束 GBDT（浅树强正则）
    7. 拒绝推断（模糊展开 Fuzzy Augmentation）
    8. 长期中心趋势（CT）截距校准 + 主标尺映射 + 赫芬达尔指数
    9. IFRS 9 阶段划分（SICR）与存续期 ECL
   10. 跨时间 OOT 监控：总分 PSI + 主标尺逐级二项检验

运行方式（需安装 kivi）::

    /home/chensy/code/kivi/.venv/bin/python scripts/sme_end_to_end_demo.py

脚本完全自包含、固定随机种子，可重复运行；所有数据均为合成数据，不含任何真实客户信息。
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from kivi.binning import cut, monotonic_edges
from kivi.calibration import (
    assign_grades,
    binomial_test,
    central_tendency_shift,
    herfindahl_index,
    master_scale,
)
from kivi.features import window_features
from kivi.lifetime import assign_stages, expected_credit_loss, significant_increase
from kivi.metrics import ks, roc_auc
from kivi.reject_inference import fuzzy_augmentation
from kivi.scorecard import points_table, woe_to_points
from kivi.selection import logistic_regression, vif
from kivi.stability import psi_table
from kivi.woe import woe_table, woe_transform

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

SEED = 20240630
SPECIAL = [-999.0, -998.0, -997.0]  # 双缺失 / 有贷无回款 / 有回款无贷款
INDUSTRY_SCALE = {"C": 1.0, "F51": 2.2, "F52": 0.6}  # 制造业 / 批发业 / 零售业的流水量级差异


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# =============================================================================
# 1. DWD 明细层：合成小微企业面板
# =============================================================================
def make_dwd(n: int, obs_date: str, rng: np.random.Generator, drift: float = 0.0, prefix: str = "D"):
    """生成企业画像、12 个月对公流水长表、贷款余额台账与真实违约标签。

    drift > 0 时模拟 OOT 客群整体经营质量下滑（用于后续 PSI 监控）。
    """
    obs = pd.Timestamp(obs_date)
    months = pd.date_range(end=obs, periods=12, freq="ME")

    health = rng.normal(-drift, 1.0, n)  # 潜在盈利能力 / 经营健康度（越高越好）
    growth = rng.normal(-drift, 1.0, n)  # 潜在成长性（驱动回款趋势）
    stability = rng.normal(0.0, 1.0, n)  # 潜在经营连续性（驱动断流月份）
    hidden = rng.normal(0.0, 1.0, n)  # 人工信审可见、模型不可见的软信息（MNAR 来源）
    industry = rng.choice(list(INDUSTRY_SCALE), size=n, p=[0.40, 0.35, 0.25])
    scale = pd.Series(industry).map(INDUSTRY_SCALE).to_numpy()

    ent = pd.DataFrame(
        {
            "uuid": [f"{prefix}{i:05d}" for i in range(n)],
            "industry": industry,
            "scope": np.where(health + rng.normal(0, 1, n) > 0.8, 3, 4),  # 3 小型 / 4 微型
            "year": np.clip(np.round(rng.gamma(2.2, 2.4, n), 1), 0.5, 25),
        }
    )

    # 月度经营流水：健康度高 → 回款高、纳税稳定；健康度低 → 断流月份多
    base_income = 1.8e5 * scale * np.exp(0.45 * health + rng.normal(0, 0.35, n))
    p_break = sigmoid(-2.4 - 1.2 * stability)  # 单月断流概率
    no_account = rng.random(n) < 0.04  # 约 4% 企业他行结算、本行无流水
    has_loan = rng.random(n) < sigmoid(0.6 - 0.5 * health)  # 风险越高越依赖借贷
    leverage = np.exp(0.2 - 0.55 * health + rng.normal(0, 0.3, n))  # 月均余额 / 月均回款

    flows, loans = [], []
    for k, m in enumerate(months):
        trend = np.exp(0.035 * (k - 11) * np.tanh(growth))  # 高成长企业逐月放量、萎缩企业逐月下滑
        active = (~no_account) & (rng.random(n) > p_break)
        income = base_income * trend * rng.uniform(0.8, 1.2, n)
        outcome = income * rng.uniform(0.70, 0.95, n)
        tax = income * np.clip(0.03 + 0.008 * health + rng.normal(0, 0.004, n), 0.002, None)
        wages = income * rng.uniform(0.08, 0.15, n)
        for tag, amt, jd, dfhm, zy in (
            ("income", income, "贷", "某下游客户公司", "销售回款"),
            ("outcome", outcome, "借", "经营性支出对手方", "原料采购支出"),
            ("tax", tax, "借", "某省国库", "TIPS系统报税"),
            ("wages", wages, "借", "某银行代发工资户", "工资发放"),
        ):
            flows.append(
                pd.DataFrame(
                    {"uuid": ent["uuid"][active], "load_date": m, "jyjdbz": jd,
                     "dfhm": dfhm, "zy": zy, "je": np.round(amt[active], 2)}
                )
            )
        loan_bal = base_income * leverage * rng.uniform(0.9, 1.1, n)
        loans.append(pd.DataFrame({"uuid": ent["uuid"][has_loan], "load_date": m,
                                   "loan": np.round(loan_bal[has_loan], 2)}))

    dwd_account = pd.concat(flows, ignore_index=True)
    dwd_loan = pd.concat(loans, ignore_index=True)

    # 真实违约（12 个月表现期）：由健康度、行业、杠杆与软信息共同决定
    ind_eff = pd.Series(industry).map({"C": 0.0, "F51": 0.25, "F52": 0.15}).to_numpy()
    true_pd = sigmoid(
        -3.4 - 0.75 * health - 0.45 * growth - 0.45 * stability
        - 0.30 * np.log(ent["year"].to_numpy() / 5.0)
        + ind_eff + 0.45 * has_loan * np.log(leverage) + 0.55 * hidden
    )
    ent["target"] = (rng.random(n) < true_pd).astype(int)
    ent["obs_date"] = obs
    ent["_hidden"] = hidden
    ent["_health"] = health
    return ent, dwd_account, dwd_loan


# =============================================================================
# 2. DWS 汇总层：流水打标 + 多时间窗口聚合
# =============================================================================
def tag_account(dwd_account: pd.DataFrame) -> pd.DataFrame:
    """依据借贷标志 / 对方户名 / 摘要的业务规则词典给对公流水打标。"""
    a = dwd_account
    rules = [
        (a["jyjdbz"].eq("借") & a["dfhm"].str.contains("国库") & a["zy"].str.contains("报税"), "tax"),
        (a["jyjdbz"].eq("贷") & a["zy"].str.contains("回款"), "income"),
        (a["jyjdbz"].eq("借") & a["zy"].str.contains("支出"), "outcome"),
        (a["jyjdbz"].eq("借") & a["zy"].str.contains("工资"), "wages"),
    ]
    return a.assign(tag=np.select([c for c, _ in rules], [t for _, t in rules], default="other"))


def build_dws(ent: pd.DataFrame, dwd_account: pd.DataFrame, dwd_loan: pd.DataFrame) -> pd.DataFrame:
    """流量指标按窗口求和/计数，存量指标（贷款余额）按窗口取均值/峰值（严禁跨月求和）。"""
    obs = ent[["uuid", "obs_date"]]
    tagged = tag_account(dwd_account)
    parts = []
    for tag in ("income", "outcome", "tax", "wages"):
        ev = tagged.loc[tagged["tag"].eq(tag), ["uuid", "load_date", "je"]].rename(columns={"je": tag})
        parts.append(
            window_features(
                ev, obs, id="uuid", time="load_date", observation_time="obs_date",
                windows=["3M", "6M", "12M"], aggregations={tag: ["sum"]},
                closed="right",  # 月末快照在观察日当天已知
                prefix="",
            ).filter(regex=f"^{tag}_sum_|^events_")
            .rename(columns=lambda c, t=tag: f"{t}_months_{c.split('_')[-1]}" if c.startswith("events_") else c)
        )
    parts.append(
        window_features(
            dwd_loan, obs, id="uuid", time="load_date", observation_time="obs_date",
            windows=["3M", "12M"], aggregations={"loan": ["mean", "max"]}, closed="right",
        ).rename(columns=lambda c: f"loan_months_{c.split('_')[-1]}" if c.startswith("events_") else c)
    )
    return pd.concat([ent.reset_index(drop=True)] + [p.reset_index(drop=True) for p in parts], axis=1)


# =============================================================================
# 3. ADS 宽表层：哨兵码比率 + 行业百分位排名
# =============================================================================
def safe_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    """分子/分母缺失语义独立编码：双缺失 -999、有贷无回款 -998、有回款无贷款 -997。"""
    both_na = a.isna() & b.isna()
    a_na = a.isna() & b.notna()
    b_na = a.notna() & (b.isna() | b.eq(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.select([both_na, a_na, b_na], [-999.0, -997.0, -998.0], default=a / b)
    return pd.Series(val, index=a.index)


def build_ads(dws: pd.DataFrame) -> pd.DataFrame:
    df = dws.copy()
    loan_12m = df["loan_mean_12m"].where(df["loan_months_12m"] > 0)
    income_12m = df["income_sum_12m"].where(df["income_months_12m"] > 0)
    df["income_level_12m"] = safe_ratio(loan_12m, income_12m)  # 收入负债杠杆率
    df["tax_burden_12m"] = safe_ratio(df["tax_sum_12m"].where(df["income_months_12m"] > 0), income_12m)
    df["income_trend_3m_12m"] = np.where(  # 近 3 月回款占近 12 月比重（萎缩 / 扩张）
        df["income_sum_12m"] > 0, df["income_sum_3m"] / df["income_sum_12m"].replace(0, np.nan), -999.0
    )
    for col in ("income_sum_12m", "tax_sum_12m"):  # 行业内百分位，剥离行业量纲（越大越好 → 排名越靠前）
        df[f"{col}_industry_pct"] = df.groupby("industry")[col].rank(ascending=False, pct=True)
    return df


FEATURES = [
    "year",
    "income_months_12m",
    "income_level_12m",
    "tax_burden_12m",
    "income_trend_3m_12m",
    "income_sum_12m_industry_pct",
    "tax_sum_12m_industry_pct",
]
MONOTONE = {  # GBDT 业务单调性：+1 越大越危险，-1 越大越安全（哨兵码在树模型中改回 NaN）
    "year": -1,
    "income_months_12m": -1,
    "income_level_12m": 1,
    "tax_burden_12m": -1,
    "income_trend_3m_12m": -1,
    "income_sum_12m_industry_pct": 1,
    "tax_sum_12m_industry_pct": 1,
}


def main() -> int:
    rng = np.random.default_rng(SEED)

    # ------------------------------------------------------------------ 1 DWD
    section("1. DWD 明细层：合成小微企业面板")
    ent_dev, acc_dev, loan_dev = make_dwd(20_000, "2023-12-31", rng, drift=0.0, prefix="D")
    ent_oot, acc_oot, loan_oot = make_dwd(8_000, "2024-06-30", rng, drift=0.25, prefix="O")
    print(f"开发期企业 {len(ent_dev):,} 户，对公流水 {len(acc_dev):,} 行，贷款台账 {len(loan_dev):,} 行")
    print(f"OOT 期企业 {len(ent_oot):,} 户（经营质量整体下滑 drift=0.25）")
    print(acc_dev.head(4).to_string(index=False))

    # ------------------------------------------------------------------ 2 DWS
    section("2. DWS 汇总层：流水打标 + 3/6/12 个月窗口聚合（kivi.features.window_features）")
    dws_dev = build_dws(ent_dev, acc_dev, loan_dev)
    dws_oot = build_dws(ent_oot, acc_oot, loan_oot)
    win_cols = [c for c in dws_dev.columns if c.endswith(("_3m", "_6m", "_12m"))]
    print(f"生成窗口指标 {len(win_cols)} 个，例如：{win_cols[:6]}")

    # ------------------------------------------------------------------ 3 ADS
    section("3. ADS 宽表层：负数哨兵码比率 + 行业内百分位排名")
    ads_dev, ads_oot = build_ads(dws_dev), build_ads(dws_oot)
    codes = ads_dev["income_level_12m"].where(ads_dev["income_level_12m"] < 0).value_counts().sort_index()
    print("income_level_12m 哨兵码分布：", {float(k): int(v) for k, v in codes.items()})
    print(ads_dev[FEATURES].describe().T[["mean", "min", "max"]].round(3))

    # 历史审批：在职模型（只看部分可观测特征）+ 人工信审软信息 → 约 70% 通过（MNAR 选择偏差）
    incumbent = sigmoid(-3.0 - 0.8 * ads_dev["_health"] + rng.normal(0, 0.6, len(ads_dev)) + 0.5 * ads_dev["_hidden"])
    ads_dev["approved"] = incumbent < np.quantile(incumbent, 0.70)
    is_train = rng.random(len(ads_dev)) < 0.7
    kgb = ads_dev[ads_dev["approved"] & is_train].reset_index(drop=True)  # 已知好坏（放款）
    rej = ads_dev[~ads_dev["approved"] & is_train].reset_index(drop=True)  # 被拒（无表现）
    ttd = ads_dev[~is_train].reset_index(drop=True)  # 全量申请验证集（合成数据才知道真实标签）
    print(f"\n审批通过率 {ads_dev['approved'].mean():.1%}；通过客群坏账率 "
          f"{ads_dev.loc[ads_dev['approved'], 'target'].mean():.2%}，拒绝客群真实坏账率 "
          f"{ads_dev.loc[~ads_dev['approved'], 'target'].mean():.2%}")
    print(f"KGB 训练 {len(kgb):,} / 拒绝 {len(rej):,} / 全量验证 {len(ttd):,} / OOT {len(ads_oot):,}")

    # ------------------------------------------------------------------ 4 Binning
    section("4. 单调分箱与 WOE / IV（哨兵码独立成箱）")
    y_kgb = kgb["target"].astype(int)
    edges, tables, iv = {}, {}, {}
    for col in FEATURES:
        edges[col] = monotonic_edges(kgb[col], y_kgb, max_bins=5, special=SPECIAL, min_bin_share=0.05)
        tables[col] = woe_table(cut(kgb[col], edges[col], special=SPECIAL), y_kgb)
        iv[col] = float(tables[col]["iv"].sum())
    iv = pd.Series(iv).sort_values(ascending=False)
    print(iv.round(4).to_frame("IV"))
    print("\nincome_level_12m 分箱表：")
    print(tables["income_level_12m"][["total", "event_rate", "woe", "iv"]].round(4))

    def to_woe(frame: pd.DataFrame, cols) -> pd.DataFrame:
        return pd.DataFrame(
            {c: woe_transform(cut(frame[c], edges[c], special=SPECIAL), tables[c], unseen=0.0) for c in cols},
            index=frame.index,
        ).astype(float)

    # ------------------------------------------------------------------ 5 Scorecard
    section("5. VIF 共线性检验 + 逻辑回归评分卡")
    selected = [c for c in iv.index if iv[c] >= 0.02]
    woe_kgb = to_woe(kgb, selected)
    while True:  # 逐步剔除 VIF 最高且 > 5 的变量
        v = vif(woe_kgb[selected])
        if v.max() <= 5 or len(selected) <= 2:
            break
        selected.remove(v.idxmax())
    print("VIF：", v.round(3).to_dict())
    while True:  # 剔除系数非正（WOE 输入下应全为正）或不显著的变量
        lr = logistic_regression(woe_kgb[selected], y_kgb)
        bad = lr.drop("intercept").query("coef <= 0 or p_value > 0.05")
        if bad.empty or len(selected) <= 2:
            break
        selected.remove(bad["p_value"].idxmax())
    print(lr[["coef", "p_value"]].round(4))
    coefs, intercept = lr.loc[selected, "coef"], float(lr.loc["intercept", "coef"])
    # PDO = 40：好坏比（Good:Bad）为 20:1 时基准分 600，好坏比每翻一倍加 40 分
    card = points_table({c: tables[c] for c in selected}, coefs, intercept, pdo=40, base_score=600, base_odds=20)
    print("\n评分卡（前 8 行）：")
    print(card.head(8).round(2))

    def lr_pd(frame: pd.DataFrame, c=None, b=None) -> np.ndarray:
        c = coefs if c is None else c
        b = intercept if b is None else b
        return sigmoid(b + to_woe(frame, list(c.index)) @ c).to_numpy()

    def lr_score(frame: pd.DataFrame) -> np.ndarray:
        pts = woe_to_points(to_woe(frame, selected), coefs, intercept, pdo=40, base_score=600, base_odds=20)
        return pts.sum(axis=1).to_numpy()

    y_ttd = ttd["target"].astype(int)
    score_ttd = lr_score(ttd)
    auc_lr, ks_lr = roc_auc(lr_pd(ttd), y_ttd), ks(lr_pd(ttd), y_ttd)
    print(f"\n全量验证集：AUC = {auc_lr:.4f}，KS = {ks_lr:.4f}；信用分区间 [{score_ttd.min():.0f}, {score_ttd.max():.0f}]")
    assert roc_auc(-score_ttd, y_ttd) == auc_lr or abs(roc_auc(-score_ttd, y_ttd) - auc_lr) < 1e-9

    # ------------------------------------------------------------------ 6 GBDT
    section("6. 单调性约束 GBDT（浅树强正则）")

    def tree_X(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[FEATURES].mask(frame[FEATURES].isin(SPECIAL))  # 哨兵码还原为 NaN，交给树学习缺失方向

    gbdt = HistGradientBoostingClassifier(
        max_depth=3, max_leaf_nodes=8, min_samples_leaf=max(40, int(0.02 * len(kgb))),
        learning_rate=0.05, max_iter=250, l2_regularization=5.0,
        monotonic_cst=[MONOTONE[c] for c in FEATURES], random_state=SEED,
    ).fit(tree_X(kgb), y_kgb)
    pd_gbdt = gbdt.predict_proba(tree_X(ttd))[:, 1]
    auc_gb, ks_gb = roc_auc(pd_gbdt, y_ttd), ks(pd_gbdt, y_ttd)
    print(f"GBDT 全量验证集：AUC = {auc_gb:.4f}，KS = {ks_gb:.4f}（评分卡 KS = {ks_lr:.4f}）")

    # ------------------------------------------------------------------ 7 Reject inference
    section("7. 拒绝推断：模糊展开（Fuzzy Augmentation，factor = 1.5）")
    pd_rej = lr_pd(rej)
    fa = fuzzy_augmentation(pd_rej, factor=1.5)  # 每条拒绝样本展开为好/坏两条带权记录
    rej_aug = rej.iloc[fa.index.to_numpy()].reset_index(drop=True)
    agb_woe = pd.concat([woe_kgb[selected], to_woe(rej_aug, selected)], ignore_index=True)
    agb_y = np.r_[y_kgb.to_numpy(), fa["target"].to_numpy()]
    agb_w = np.r_[np.ones(len(kgb)), fa["weight"].to_numpy()]
    lr_agb = logistic_regression(agb_woe, agb_y, weights=agb_w)
    pd_agb = lr_pd(ttd, lr_agb.loc[selected, "coef"], float(lr_agb.loc["intercept", "coef"]))
    print(f"拒绝样本 {len(rej):,} 户 → 展开 {len(fa):,} 条；推断坏账率 "
          f"{(fa['target'] * fa['weight']).sum() / fa['weight'].sum():.2%}（真实 {rej['target'].mean():.2%}）")
    print(f"KGB 模型：全量验证 AUC = {auc_lr:.4f}，组合平均 PD = {lr_pd(ttd).mean():.2%}")
    print(f"AGB 模型：全量验证 AUC = {roc_auc(pd_agb, y_ttd):.4f}，组合平均 PD = {pd_agb.mean():.2%}"
          f"（全量真实坏账率 {y_ttd.mean():.2%}）")

    # ------------------------------------------------------------------ 8 Calibration
    section("8. 长期中心趋势（CT）校准 + 主标尺 + 赫芬达尔指数")
    ct = 0.045  # 假设多年平均违约率 CT = 4.5%
    shift = central_tendency_shift(pd_agb, central_tendency=ct)
    calibrate = lambda p: sigmoid(logit(p) + shift)  # noqa: E731
    pd_cal = calibrate(pd_agb)
    print(f"Log-Odds 截距平移 Δα = {shift:+.4f}；校准后均值 PD = {pd_cal.mean():.4%}（目标 {ct:.2%}）")
    assert abs(pd_cal.mean() - ct) < 1e-6
    assert abs(roc_auc(pd_cal, y_ttd) - roc_auc(pd_agb, y_ttd)) < 1e-12  # 截距平移不改变排序
    scale = master_scale([0.003, 0.008, 0.015, 0.03, 0.06, 0.12, 0.25],
                         labels=["AAA", "AA", "A", "BBB", "BB", "B", "CCC"])
    grades = pd.Series(assign_grades(pd_cal, scale), name="grade")
    dist = grades.value_counts().reindex(scale.index).fillna(0).astype(int)
    hhi = float(herfindahl_index(dist.to_numpy()))
    print(scale.round(4))
    print("评级分布：", dist.to_dict(), f"；HHI = {hhi:.4f}，最大单级占比 = {dist.max() / dist.sum():.1%}")

    # ------------------------------------------------------------------ 9 IFRS 9
    section("9. IFRS 9 阶段划分（SICR）与存续期 ECL")
    book = ttd.loc[ttd.index[: 2_000]].reset_index(drop=True)  # 取 2,000 户在贷组合
    pd_orig = calibrate(lr_pd(book, lr_agb.loc[selected, "coef"], float(lr_agb.loc["intercept", "coef"])))
    deterioration = np.exp(rng.normal(0.1, 0.6, len(book)))  # 报告日相对放款日的风险变化
    pd_now = np.clip(pd_orig * deterioration, 1e-4, 0.95)
    dpd = np.where(rng.random(len(book)) < 0.03, rng.choice([35, 60, 95, 120], len(book)), 0)
    sicr = significant_increase(pd_now, pd_orig, relative=2.0, absolute=0.02)
    stages = np.asarray(assign_stages(sicr, days_past_due=dpd))
    term = 3  # 剩余 3 年（按年计）
    hazard = np.minimum(pd_now[:, None] * np.ones((1, term)), 0.999)
    surv = np.cumprod(1 - hazard, axis=1)
    marginal = np.c_[hazard[:, :1], -np.diff(np.c_[np.ones(len(book)), surv], axis=1)[:, 1:]]
    marginal[stages == 3] = np.r_[1.0, np.zeros(term - 1)]  # Stage 3：PD = 100%
    ead0 = np.round(book["loan_mean_12m"].fillna(0).clip(lower=0).to_numpy() + 2e5, -2)
    ead = ead0[:, None] * np.array([1.0, 0.65, 0.30])[None, :]  # 等额摊还敞口
    horizon = np.where(stages == 1, 1, term)
    ecl = np.array([
        float(expected_credit_loss(marginal[i : i + 1, : horizon[i]], 0.45, ead[i : i + 1, : horizon[i]], rate=0.06)[0])
        for i in range(len(book))
    ])
    summary = pd.DataFrame({"stage": stages, "ead": ead0, "ecl": ecl}).groupby("stage").agg(
        accounts=("ead", "size"), ead=("ead", "sum"), ecl=("ecl", "sum"))
    summary["coverage"] = summary["ecl"] / summary["ead"]
    print(summary.assign(ead=lambda d: d["ead"].map("{:,.0f}".format),
                         ecl=lambda d: d["ecl"].map("{:,.0f}".format),
                         coverage=lambda d: d["coverage"].map("{:.2%}".format)))
    print(f"组合 ECL 合计 = {ecl.sum():,.0f} 元，拨备覆盖率 = {ecl.sum() / ead0.sum():.2%}")

    # ------------------------------------------------------------------ 10 Monitoring
    section("10. OOT 监控：总分 PSI + 主标尺逐级二项检验")
    score_oot = lr_score(ads_oot)
    score_ref = lr_score(kgb)
    q = np.unique(np.quantile(score_ref, np.linspace(0, 1, 11)))
    q[0], q[-1] = -np.inf, np.inf
    psi = psi_table(cut(score_ref, q), cut(score_oot, q))
    psi_total = float(psi["psi"].sum())
    light = "绿灯" if psi_total < 0.10 else ("黄灯" if psi_total <= 0.25 else "红灯")
    print(psi[["reference_share", "current_share", "psi"]].round(4))
    print(f"总分 PSI = {psi_total:.4f}（{light}）")

    pd_oot = calibrate(lr_pd(ads_oot, lr_agb.loc[selected, "coef"], float(lr_agb.loc["intercept", "coef"])))
    g_oot = pd.Series(assign_grades(pd_oot, scale), name="grade").astype(str)
    bt = (
        pd.DataFrame({"grade": g_oot, "target": ads_oot["target"].to_numpy()})
        .groupby("grade").agg(N=("target", "size"), D=("target", "sum"))
        .reindex(scale.index).dropna().astype(int)
    )
    bt["PD_k"] = scale.loc[bt.index, "probability"]
    bt["actual"] = bt["D"] / bt["N"]
    bt["p_value"] = np.asarray(binomial_test(event=bt["D"], total=bt["N"], probability=bt["PD_k"]))
    bt["result"] = np.where(bt["p_value"] < 0.05, np.where(bt["actual"] > bt["PD_k"], "低估·需校准", "高估"), "通过")
    print(bt.round(4))
    auc_oot = roc_auc(pd_oot, ads_oot["target"])
    print(f"OOT AUC = {auc_oot:.4f}，KS = {ks(pd_oot, ads_oot['target']):.4f}；"
          f"OOT 实际坏账率 {ads_oot['target'].mean():.2%} vs 校准后预测均值 {pd_oot.mean():.2%}")
    n_fail = int((bt["result"] != "通过").sum())
    print(f"解读：排序能力基本保持（AUC 衰减 {1 - auc_oot / roc_auc(pd_agb, y_ttd):.1%}），但 {n_fail}/{len(bt)} 个等级"
          f"二项检验拒绝原假设 → 优先执行 Log-Odds 截距重校准（Recalibration），而非重建模型（Refit）。")

    # ------------------------------------------------------------------ checks
    section("端到端自检")
    checks = {
        "评分卡全量验证 AUC > 0.70": auc_lr > 0.70,
        "GBDT 全量验证 AUC > 0.70": auc_gb > 0.70,
        "评分卡系数全部为正（WOE 输入）": bool((coefs > 0).all()),
        "CT 校准后组合均值 = 目标 CT": abs(pd_cal.mean() - ct) < 1e-6,
        "主标尺 HHI < 0.30": hhi < 0.30,
        "ECL 非负且 Stage 3 覆盖率最高": bool((ecl >= 0).all()) and summary["coverage"].idxmax() == 3,
        "OOT 漂移被 PSI 捕获（PSI > 0.02）": psi_total > 0.02,
    }
    for k, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {k}")
    if not all(checks.values()):
        print("\n存在未通过的自检项。")
        return 1
    print("\n全部 10 个环节运行完成，自检通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
