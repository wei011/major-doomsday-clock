"""Aggregate JD-level risk scores into major-level insights."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def aggregate_by_major(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate risk scores by major."""
    grouped = df.groupby(["category", "major"]).agg(
        jd_count=("jd_id", "count"),
        risk_mean=("risk_score", "mean"),
        risk_std=("risk_score", "std"),
        risk_median=("risk_score", "median"),
        salary_min_mean=("salary_min", "mean"),
        salary_max_mean=("salary_max", "mean"),
        salary_median=("salary_max", "median"),
    ).reset_index()

    grouped["salary_median"] = (grouped["salary_min_mean"] + grouped["salary_max_mean"]) / 2
    grouped = grouped.drop(columns=["salary_min_mean", "salary_max_mean"])
    grouped["salary_median"] = grouped["salary_median"].round(0).astype(int)
    grouped["risk_mean"] = grouped["risk_mean"].round(1)
    grouped["risk_median"] = grouped["risk_median"].round(1)
    grouped["risk_std"] = grouped["risk_std"].round(1)
    grouped = grouped.sort_values("risk_mean", ascending=False).reset_index(drop=True)
    return grouped


def get_extremes(df: pd.DataFrame, top_n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return top-N riskiest and safest majors."""
    agg = aggregate_by_major(df)
    riskiest = agg.head(top_n).copy()
    safest = agg.tail(top_n).sort_values("risk_mean", ascending=True).copy()
    return riskiest, safest


def save_report(df: pd.DataFrame, output_path: str | Path = "outputs/major_risk_report.csv") -> Path:
    """Generate and save the major-level report."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    agg = aggregate_by_major(df)
    agg.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def format_ranking(df: pd.DataFrame, top_n: int = 10) -> str:
    """Format a ranking table for console output."""
    agg = aggregate_by_major(df)
    lines = ["=" * 60]
    lines.append("2026 专业 AI 替代风险榜（最危险 TOP 10）")
    lines.append("=" * 60)
    for i, row in agg.head(top_n).iterrows():
        lines.append(
            f"{i+1:2d}. {row['major']:<20} 风险分 {row['risk_mean']:5.1f}  "
            f"样本 {row['jd_count']:5d}  薪资中位数 ¥{row['salary_median']:,}"
        )
    lines.append("")
    lines.append("=" * 60)
    lines.append("2026 专业 AI 替代安全榜（最安全 TOP 10）")
    lines.append("=" * 60)
    safest = agg.tail(top_n).sort_values("risk_mean", ascending=True)
    for i, row in safest.iterrows():
        lines.append(
            f"{i+1:2d}. {row['major']:<20} 风险分 {row['risk_mean']:5.1f}  "
            f"样本 {row['jd_count']:5d}  薪资中位数 ¥{row['salary_median']:,}"
        )
    return "\n".join(lines)
