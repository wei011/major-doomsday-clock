"""Streamlit dashboard for Major Doomsday Clock."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from analyzer import aggregate_by_major

DATA_PATH = Path(__file__).parent.parent / "data" / "sample_jds.csv"

st.set_page_config(page_title="专业末日时钟", page_icon="⏰", layout="wide")

st.title("⏰ 专业末日时钟")
st.markdown("用 AI 分析招聘数据，看看哪些专业正在被 AI 悄悄吃掉。")

if not DATA_PATH.exists():
    st.error("未找到数据文件。请先运行 `python scripts/generate_sample_data.py`")
    st.stop()

df = pd.read_csv(DATA_PATH)
agg = aggregate_by_major(df)

# Sidebar filters
st.sidebar.header("筛选")
categories = sorted(df["category"].unique())
selected_categories = st.sidebar.multiselect("学科门类", categories, default=categories)
risk_range = st.sidebar.slider("风险分范围", 0.0, 100.0, (0.0, 100.0))

filtered_df = df[
    df["category"].isin(selected_categories) &
    df["risk_score"].between(risk_range[0], risk_range[1])
]
filtered_agg = aggregate_by_major(filtered_df)

# KPI cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("分析岗位数", f"{len(filtered_df):,}")
col2.metric("覆盖专业数", f"{filtered_agg['major'].nunique()}")
col3.metric("平均风险分", f"{filtered_df['risk_score'].mean():.1f}")
col4.metric("最高风险专业", filtered_agg.iloc[0]["major"] if len(filtered_agg) > 0 else "-")

st.divider()

# Risk ranking
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("🔥 风险最高专业 TOP 10")
    st.dataframe(
        filtered_agg.head(10)[["major", "risk_mean", "jd_count", "salary_median"]],
        column_config={
            "major": "专业",
            "risk_mean": st.column_config.NumberColumn("风险分", format="%.1f"),
            "jd_count": "岗位数",
            "salary_median": st.column_config.NumberColumn("薪资中位数", format="¥%d"),
        },
        use_container_width=True,
        hide_index=True,
    )

with col_right:
    st.subheader("🛡️ 风险最低专业 TOP 10")
    st.dataframe(
        filtered_agg.tail(10).sort_values("risk_mean", ascending=True)[["major", "risk_mean", "jd_count", "salary_median"]],
        column_config={
            "major": "专业",
            "risk_mean": st.column_config.NumberColumn("风险分", format="%.1f"),
            "jd_count": "岗位数",
            "salary_median": st.column_config.NumberColumn("薪资中位数", format="¥%d"),
        },
        use_container_width=True,
        hide_index=True,
    )

st.divider()

# Heatmap by category
cat_agg = filtered_df.groupby(["category", "major"])["risk_score"].mean().reset_index()
pivot = cat_agg.pivot(index="major", columns="category", values="risk_score")

st.subheader("📊 各专业风险热力图")
fig, ax = plt.subplots(figsize=(12, max(6, len(pivot) * 0.35)))
sns.heatmap(
    pivot,
    annot=True,
    fmt=".1f",
    cmap="RdYlGn_r",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("AI 替代风险分（越红越危险）")
st.pyplot(fig)

# Scatter: risk vs salary
st.subheader("💰 风险分 vs 薪资中位数")
scatter = filtered_agg.copy()
fig2, ax2 = plt.subplots(figsize=(10, 6))
sns.scatterplot(
    data=scatter,
    x="risk_mean",
    y="salary_median",
    size="jd_count",
    hue="category",
    alpha=0.8,
    ax=ax2,
)
for _, row in scatter.iterrows():
    if row["risk_mean"] > 80 or row["risk_mean"] < 25 or row["salary_median"] > 25000:
        ax2.text(row["risk_mean"] + 1, row["salary_median"], row["major"], fontsize=8)
ax2.set_xlabel("AI 替代风险分")
ax2.set_ylabel("薪资中位数（元/月）")
ax2.set_title("高风险不一定高薪，低风险也不一定低薪")
st.pyplot(fig2)

# Major drill-down
st.divider()
st.subheader("🔍 专业下钻")
selected_major = st.selectbox("选择专业", sorted(filtered_df["major"].unique()))
major_df = filtered_df[filtered_df["major"] == selected_major]

st.markdown(f"**{selected_major}** 平均风险分：**{major_df['risk_score'].mean():.1f}**，样本数：**{len(major_df)}**")

st.bar_chart(major_df["risk_score"].value_counts(bins=10).sort_index())

st.subheader("典型岗位")
st.dataframe(
    major_df[["title", "city", "salary_min", "salary_max", "risk_score"]].head(10),
    column_config={
        "title": "岗位",
        "city": "城市",
        "salary_min": st.column_config.NumberColumn("最低薪资", format="¥%d"),
        "salary_max": st.column_config.NumberColumn("最高薪资", format="¥%d"),
        "risk_score": st.column_config.NumberColumn("风险分", format="%.1f"),
    },
    hide_index=True,
    use_container_width=True,
)

st.divider()
st.caption("免责声明：本项目数据为模拟生成，仅供技术演示和思路参考，不构成任何专业选择建议。")
