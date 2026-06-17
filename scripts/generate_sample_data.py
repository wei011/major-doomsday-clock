#!/usr/bin/env python3
"""Generate sample JD dataset for Major Doomsday Clock."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_generator import save_sample_data

if __name__ == "__main__":
    n = 120_000
    path = save_sample_data("data/sample_jds.csv", n=n)
    print(f"✅ 已生成 {n:,} 条示例招聘数据：{path}")
