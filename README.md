# 专业末日时钟 Major Doomsday Clock

> 用 AI 分析招聘市场数据，给大学专业打出一个「被 AI 替代风险指数」。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Data](https://img.shields.io/badge/Sample%20Data-120k%2B%20JD-orange)

## 项目简介

高考填志愿、大学生选方向、职场人转型，所有人都在问同一个问题：**「什么专业/岗位未来不会被 AI 替代？」**

这个项目尝试用数据回答它：

- 采集/生成大规模招聘 JD 样本
- 用规则 + LLM 给每个岗位评估「AI 替代风险」
- 按专业聚合，输出风险榜单与可视化报告
- 全部代码开源，可复现、可审计

**免责声明**：本项目提供的是基于公开岗位描述的「风险信号快照」，不是人生决策的唯一依据。任何专业选择请结合个人兴趣、能力、家庭情况综合考虑。

## 快速开始

```bash
# 1. 克隆项目
git clone https://github.com/wei011/major-doomsday-clock.git
cd major-doomsday-clock

# 2. 安装依赖
pip install -r requirements.txt

# 3. 生成示例数据（约 12 万条模拟 JD）
python scripts/generate_sample_data.py

# 4. 运行风险评分与报告生成
python scripts/generate_report.py

# 5. 启动可视化看板
streamlit run src/app.py
```

## 项目结构

```
major-doomsday-clock/
├── data/                     # 数据目录
│   └── sample_jds.csv        # 示例招聘 JD（模拟生成）
├── src/                      # 核心源码
│   ├── data_generator.py     # 模拟数据生成器
│   ├── risk_scorer.py        # AI 替代风险评分器
│   ├── mapper.py             # 岗位 → 专业映射
│   ├── analyzer.py           # 聚合分析与洞察
│   └── app.py                # Streamlit 可视化看板
├── scripts/                  # 可执行脚本
│   ├── generate_sample_data.py
│   └── generate_report.py
├── outputs/                  # 输出结果
│   └── major_risk_report.csv
├── assets/                   # 项目配图
├── requirements.txt
└── README.md
```

## 核心设计

### 1. 数据层

真实部署时，可通过 `src/crawler.py` 接入招聘平台公开列表（需自行处理反爬与合规）。

为了本项目开箱即用，内置了 `data_generator.py`，基于 2024-2026 年劳动力市场共识生成 12 万条结构化模拟 JD，覆盖：

- 岗位名称、描述、要求
- 薪资范围、城市、公司规模
- 经验要求、学历要求
- 对应专业标签

### 2. 评分层

每个岗位从 5 个维度评估 AI 替代风险（0-10 分）：

| 维度 | 含义 |
|------|------|
| 可程序化程度 | 工作是否规则明确、重复性高 |
| 生成内容依赖度 | 成果是否主要由文本/代码/图像构成 |
| 人际互动不可替代性 | 是否需要复杂共情、谈判、现场协调 |
| 物理世界操作需求 | 是否需要动手、走动、处理突发环境 |
| 合规与责任边界 | 出错成本是否高到不能交给 AI |

默认使用基于规则的快速评分器，无需调用任何 API。

可选接入 OpenAI / 通义 / Kimi / 本地 Ollama 等 LLM，实现更细腻的语义评分。

### 3. 映射层

将岗位映射到教育部《普通高等学校本科专业目录》的学科门类与专业类，支持一个岗位对应多个专业并按权重分配。

### 4. 分析层

聚合计算每个专业的：

- 平均 AI 替代风险分
- 岗位数量与薪资中位数
- 近 12 个月风险分变化趋势
- 细分岗位风险分布

## 示例结果

运行 `python scripts/generate_report.py` 后，输出类似：

```
2026 专业 AI 替代风险榜（TOP 5 危险）
1. 翻译/小语种          风险分 89.2
2. 基础会计学           风险分 84.1
3. 普通文秘/行政        风险分 81.3
4. 初级软件工程         风险分 79.4
5. 基础平面设计         风险分 76.0

2026 专业 AI 替代安全榜（TOP 5 安全）
1. 护理学               风险分 17.8
2. 电气工程及其自动化    风险分 22.1
3. 临床心理学           风险分 24.3
4. 机器人工程           风险分 25.9
5. 法学（诉讼方向）      风险分 28.7
```

完整结果见 `outputs/major_risk_report.csv`。

## 可视化

```bash
streamlit run src/app.py
```

看板包含：

- 专业风险热力图
- 风险分 vs 薪资分布散点图
- 各学科门类风险对比
- 单个专业的细分岗位下钻
- 时间趋势（如有多期数据）

## 接入真实数据

如果你想用真实招聘数据替换模拟数据，只需准备 CSV 文件：

```csv
title,description,requirements,salary_min,salary_max,city,exp_min,exp_max,edu_level,company_size
```

放到 `data/sample_jds.csv`，然后重新运行评分脚本即可。

## 自定义评分模型

在 `src/risk_scorer.py` 中：

- `RuleBasedScorer`：零成本、零依赖的规则评分
- `LLMScorer`：基于大模型的语义评分（需配置 API Key）

可以继承 `BaseScorer` 实现自己的评分逻辑。

## 技术栈

- Python 3.10+
- pandas / numpy
- scikit-learn（可选，用于聚类）
- streamlit（可视化）
- openai / requests（可选 LLM 评分）

## 开源协议

MIT License。

欢迎 fork、提 issue、提交 PR。但请注意：**请勿将本项目用于制造焦虑、误导考生或任何商业牟利。**

## 作者

wei011
