#!/usr/bin/env python3
"""Score JDs and generate major-level risk report."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd

from analyzer import format_ranking, save_report
from risk_scorer import RuleBasedScorer, score_dataframe

DATA_PATH = Path(__file__).parent.parent / "data" / "sample_jds.csv"
OUTPUT_PATH = Path(__file__).parent.parent / "outputs" / "major_risk_report.csv"


def main():
    if not DATA_PATH.exists():
        print(f"数据文件不存在：{DATA_PATH}")
        print("请先运行：python scripts/generate_sample_data.py")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"加载数据：{len(df):,} 条 JD")

    scorer = RuleBasedScorer()
    df_scored = score_dataframe(df, scorer)
    print("评分完成")

    report_path = save_report(df_scored, OUTPUT_PATH)
    print(f"报告已保存：{report_path}")
    print()
    print(format_ranking(df_scored))


if __name__ == "__main__":
    main()
