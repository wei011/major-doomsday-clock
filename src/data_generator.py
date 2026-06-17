"""Generate realistic sample job description data for risk analysis.

This module creates a synthetic dataset of ~120k job postings that mirrors
2024-2026 labor market patterns across majors and AI-exposure levels.
The data is for demonstration and benchmarking only; replace it with real
scraped data for production use.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 20260617
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Specific majors with granular risk profiles and salary expectations
MAJORS = {
    # 文学 - high risk
    "翻译/小语种": {"category": "文学", "risk_mean": 89, "risk_std": 5, "salary_mean": 9500, "salary_std": 3000},
    "新闻传播学": {"category": "文学", "risk_mean": 68, "risk_std": 12, "salary_mean": 10000, "salary_std": 3500},
    "汉语言文学": {"category": "文学", "risk_mean": 58, "risk_std": 12, "salary_mean": 8000, "salary_std": 2500},
    # 管理学 - mixed
    "基础会计学": {"category": "管理学", "risk_mean": 84, "risk_std": 6, "salary_mean": 9000, "salary_std": 3000},
    "财务管理": {"category": "管理学", "risk_mean": 72, "risk_std": 10, "salary_mean": 10500, "salary_std": 3500},
    "工商管理": {"category": "管理学", "risk_mean": 65, "risk_std": 12, "salary_mean": 11000, "salary_std": 4000},
    "人力资源管理": {"category": "管理学", "risk_mean": 70, "risk_std": 11, "salary_mean": 10000, "salary_std": 3500},
    "行政管理": {"category": "管理学", "risk_mean": 81, "risk_std": 7, "salary_mean": 8000, "salary_std": 2500},
    "物流管理": {"category": "管理学", "risk_mean": 55, "risk_std": 13, "salary_mean": 10000, "salary_std": 3500},
    # 工学 - mostly safer
    "计算机科学与技术": {"category": "工学", "risk_mean": 48, "risk_std": 15, "salary_mean": 17000, "salary_std": 6000},
    "软件工程": {"category": "工学", "risk_mean": 52, "risk_std": 16, "salary_mean": 17500, "salary_std": 6500},
    "人工智能": {"category": "工学", "risk_mean": 35, "risk_std": 12, "salary_mean": 22000, "salary_std": 8000},
    "数据科学与大数据技术": {"category": "工学", "risk_mean": 38, "risk_std": 12, "salary_mean": 19000, "salary_std": 7000},
    "网络工程": {"category": "工学", "risk_mean": 55, "risk_std": 13, "salary_mean": 14000, "salary_std": 5000},
    "电气工程及其自动化": {"category": "工学", "risk_mean": 22, "risk_std": 8, "salary_mean": 15000, "salary_std": 5000},
    "机械设计制造及其自动化": {"category": "工学", "risk_mean": 35, "risk_std": 11, "salary_mean": 13000, "salary_std": 4500},
    "机器人工程": {"category": "工学", "risk_mean": 26, "risk_std": 9, "salary_mean": 16000, "salary_std": 5500},
    "土木工程": {"category": "工学", "risk_mean": 32, "risk_std": 10, "salary_mean": 11000, "salary_std": 4000},
    "电子信息工程": {"category": "工学", "risk_mean": 30, "risk_std": 10, "salary_mean": 15500, "salary_std": 5500},
    "通信工程": {"category": "工学", "risk_mean": 33, "risk_std": 11, "salary_mean": 15000, "salary_std": 5000},
    # 医学 - low risk
    "护理学": {"category": "医学", "risk_mean": 18, "risk_std": 6, "salary_mean": 11000, "salary_std": 3500},
    "临床医学": {"category": "医学", "risk_mean": 15, "risk_std": 5, "salary_mean": 18000, "salary_std": 7000},
    "口腔医学": {"category": "医学", "risk_mean": 16, "risk_std": 5, "salary_mean": 20000, "salary_std": 8000},
    "药学": {"category": "医学", "risk_mean": 28, "risk_std": 9, "salary_mean": 12000, "salary_std": 4000},
    # 理学
    "数学与应用数学": {"category": "理学", "risk_mean": 40, "risk_std": 12, "salary_mean": 15000, "salary_std": 5500},
    "统计学": {"category": "理学", "risk_mean": 42, "risk_std": 12, "salary_mean": 16000, "salary_std": 6000},
    "物理学": {"category": "理学", "risk_mean": 38, "risk_std": 11, "salary_mean": 14000, "salary_std": 5000},
    "化学": {"category": "理学", "risk_mean": 36, "risk_std": 11, "salary_mean": 12000, "salary_std": 4000},
    "心理学": {"category": "理学", "risk_mean": 28, "risk_std": 10, "salary_mean": 11000, "salary_std": 4000},
    "地理科学": {"category": "理学", "risk_mean": 45, "risk_std": 12, "salary_mean": 10000, "salary_std": 3500},
    # 艺术学
    "视觉传达设计": {"category": "艺术学", "risk_mean": 68, "risk_std": 12, "salary_mean": 9500, "salary_std": 3500},
    "基础平面设计": {"category": "艺术学", "risk_mean": 76, "risk_std": 8, "salary_mean": 8500, "salary_std": 3000},
    "环境设计": {"category": "艺术学", "risk_mean": 55, "risk_std": 13, "salary_mean": 10000, "salary_std": 3500},
    "音乐表演": {"category": "艺术学", "risk_mean": 45, "risk_std": 14, "salary_mean": 8500, "salary_std": 4000},
    # 法学
    "法学": {"category": "法学", "risk_mean": 29, "risk_std": 10, "salary_mean": 11500, "salary_std": 4000},
    "知识产权": {"category": "法学", "risk_mean": 35, "risk_std": 11, "salary_mean": 12000, "salary_std": 4500},
    # 教育学
    "学前教育": {"category": "教育学", "risk_mean": 35, "risk_std": 10, "salary_mean": 8000, "salary_std": 2500},
    "小学教育": {"category": "教育学", "risk_mean": 32, "risk_std": 10, "salary_mean": 8500, "salary_std": 2800},
    "教育学": {"category": "教育学", "risk_mean": 45, "risk_std": 12, "salary_mean": 9000, "salary_std": 3000},
    # 经济学
    "金融学": {"category": "经济学", "risk_mean": 55, "risk_std": 13, "salary_mean": 14000, "salary_std": 5500},
    "国际经济与贸易": {"category": "经济学", "risk_mean": 62, "risk_std": 12, "salary_mean": 11000, "salary_std": 4000},
    "经济学": {"category": "经济学", "risk_mean": 52, "risk_std": 13, "salary_mean": 12000, "salary_std": 4500},
    # 农学
    "农学": {"category": "农学", "risk_mean": 30, "risk_std": 10, "salary_mean": 8500, "salary_std": 3000},
    "动物医学": {"category": "农学", "risk_mean": 25, "risk_std": 9, "salary_mean": 10000, "salary_std": 3500},
    # 哲学/历史
    "哲学": {"category": "哲学", "risk_mean": 55, "risk_std": 13, "salary_mean": 8000, "salary_std": 2500},
    "历史学": {"category": "历史学", "risk_mean": 50, "risk_std": 13, "salary_mean": 7500, "salary_std": 2200},
}

CITIES = [
    ("北京", 1.4), ("上海", 1.35), ("深圳", 1.3), ("广州", 1.15),
    ("杭州", 1.2), ("成都", 0.95), ("南京", 1.0), ("武汉", 0.9),
    ("西安", 0.85), ("苏州", 1.05), ("天津", 0.9), ("重庆", 0.9),
    ("长沙", 0.85), ("青岛", 0.85), ("厦门", 0.95), ("合肥", 0.95),
]

EDU_LEVELS = ["大专", "本科", "硕士", "博士"]
EXP_RANGES = [(0, 1), (1, 3), (3, 5), (5, 10)]
COMPANY_SIZES = ["0-20人", "20-99人", "100-499人", "500-999人", "1000人以上"]
SENIORITY_LEVELS = ["初级", "中级", "高级"]

# Templates grouped by major and seniority.
# Each description should make it clear what kind of work is done.
JOB_TEMPLATES = {
    "翻译/小语种": {
        "初级": [
            "负责{company}日常文档、邮件、产品说明的中外文互译",
            "完成{company}会议纪要、合同文本的笔译及格式整理",
        ],
        "中级": [
            "负责{company}海外市场本地化翻译及质量审核",
            "承担{company}商务谈判、展会的口译及跨文化沟通",
        ],
        "高级": [
            "负责{company}全球化内容策略及多语言团队管理",
            "搭建{company}翻译质量体系，主导重大本地化项目",
        ],
    },
    "基础会计学": {
        "初级": [
            "负责{company}原始凭证录入、发票审核及银行对账",
            "完成{company}费用报销单据整理、凭证装订及基础报表",
        ],
        "中级": [
            "负责{company}总账处理、纳税申报及财务分析",
            "编制{company}月度财务报表，协助年度审计",
        ],
        "高级": [
            "负责{company}财务战略规划、税务筹划及风控体系搭建",
            "主导{company}资本运作、投融资分析及合规管理",
        ],
    },
    "行政管理": {
        "初级": [
            "负责{company}文件归档、会议安排及办公用品采购",
            "完成{company}来访接待、差旅预定及日常行政事务",
        ],
        "中级": [
            "负责{company}行政制度优化、固定资产及档案管理",
            "统筹{company}办公空间、会务接待及员工活动",
        ],
        "高级": [
            "负责{company}行政管理体系建设及高管事务支持",
            "主导{company}跨部门流程优化及企业文化落地",
        ],
    },
    "计算机科学与技术": {
        "初级": [
            "负责{company}业务系统基础功能开发与单元测试",
            "完成{company}页面切图、接口联调及简单 Bug 修复",
        ],
        "中级": [
            "负责{company}核心模块设计、性能优化及技术方案落地",
            "参与{company}分布式系统架构演进及中间件选型",
        ],
        "高级": [
            "负责{company}技术架构规划、复杂系统重构及团队指导",
            "主导{company}高并发、高可用系统的架构设计与风险决策",
        ],
    },
    "软件工程": {
        "初级": [
            "参与{company}软件需求评审，完成基础功能编码",
            "编写{company}接口文档、测试用例并配合联调",
        ],
        "中级": [
            "负责{company}产品模块的全流程开发与质量把控",
            "参与{company}技术方案设计、代码评审及持续集成",
        ],
        "高级": [
            "负责{company}软件工程体系建设及技术战略规划",
            "主导{company}大型项目交付、架构治理及人才培养",
        ],
    },
    "人工智能": {
        "初级": [
            "协助{company}进行数据清洗、模型训练及基础实验",
            "完成{company} AI 模型部署脚本编写及效果评测",
        ],
        "中级": [
            "负责{company}大模型应用落地、微调及 Agent 系统设计",
            "参与{company}多模态算法研发及工程化部署",
        ],
        "高级": [
            "负责{company} AI 战略、技术路线及核心算法攻关",
            "主导{company}前沿大模型研究、产品创新及团队建设",
        ],
    },
    "护理学": {
        "初级": [
            "负责{company}病区患者基础护理、生命体征监测",
            "执行{company}医嘱，协助完成打针、输液等临床操作",
        ],
        "中级": [
            "负责{company}专科护理、危重症患者观察及急救配合",
            "开展{company}护理查房、带教及质量控制",
        ],
        "高级": [
            "负责{company}护理部管理、护理标准制定及学科建设",
            "主导{company}临床护理科研、疑难病例讨论及培训体系",
        ],
    },
    "电气工程及其自动化": {
        "初级": [
            "协助{company}完成电气图纸绘制、设备接线及调试",
            "参与{company}变电站、配电室的日常巡检与记录",
        ],
        "中级": [
            "负责{company}电力系统设计、保护整定及现场调试",
            "完成{company}电气设备故障诊断、技术改造及运维",
        ],
        "高级": [
            "负责{company}大型电力项目总体规划及技术决策",
            "主导{company}智能电网、新能源接入及系统安全设计",
        ],
    },
    "法学": {
        "初级": [
            "协助{company}进行合同初审、法律检索及文书整理",
            "完成{company}案件材料归档、庭审记录辅助工作",
        ],
        "中级": [
            "负责{company}合同审核、诉讼仲裁及合规管理",
            "独立承办{company}民商事案件，出庭应诉及谈判",
        ],
        "高级": [
            "负责{company}重大交易结构设计、法律风险战略把控",
            "主导{company}复杂诉讼、并购重组及监管沟通",
        ],
    },
    "基础平面设计": {
        "初级": [
            "负责{company}海报、Banner、详情页等基础视觉设计",
            "完成{company}图片精修、素材整理及模板套用",
        ],
        "中级": [
            "负责{company}品牌视觉设计、包装及营销物料创意",
            "参与{company}设计方案提案及视觉规范制定",
        ],
        "高级": [
            "负责{company}品牌视觉战略、创意方向及设计团队管理",
            "主导{company}大型campaign视觉概念及跨界合作",
        ],
    },
    "心理学": {
        "初级": [
            "协助{company}进行心理测评、个案资料整理",
            "完成{company}心理健康活动组织及基础咨询辅助",
        ],
        "中级": [
            "负责{company}个体心理咨询、危机干预及案例督导",
            "开展{company}员工心理援助(EAP)及团体辅导",
        ],
        "高级": [
            "负责{company}心理健康服务体系搭建及专家团队管理",
            "主导{company}复杂心理危机处置、培训及研究",
        ],
    },
}

# Generic templates for majors not explicitly listed
GENERIC_TEMPLATES = {
    "初级": [
        "负责{company}{major}相关基础事务处理及资料整理",
        "协助{company}完成{major}日常运营、档案整理及基础研究",
    ],
    "中级": [
        "负责{company}{major}业务模块的独立执行与质量把控",
        "参与{company}{major}项目方案设计、客户沟通及落地实施",
    ],
    "高级": [
        "负责{company}{major}战略规划、体系搭建及团队管理",
        "主导{company}{major}重大项目、风险控制及跨部门协同",
    ],
}

REQUIREMENT_PHRASES = [
    "熟练使用办公软件", "具备良好的沟通能力", "工作细致认真负责",
    "具备较强的学习能力", "有团队协作精神", "能承受一定工作压力",
    "有相关实习经验优先", "具备数据分析能力", "英语四级及以上",
    "熟悉行业相关法规", "具备项目管理经验", "有论文或专利优先",
]


def _build_description(title: str, major: str, seniority: str, company: str) -> str:
    """Build a plausible job description for a given title."""
    templates = JOB_TEMPLATES.get(major, {}).get(seniority)
    if templates is None:
        templates = GENERIC_TEMPLATES[seniority]
    desc = random.choice(templates).format(major=major, company=company)
    extra = random.sample(REQUIREMENT_PHRASES, k=random.randint(2, 4))
    return desc + "。要求：" + "；".join(extra) + "。"


def _sample_company_name() -> str:
    prefixes = ["智", "云", "创", "数", "联", "新", "星", "海", "天", "博"]
    cores = ["科", "讯", "软", "图", "网", "航", "源", "达", "峰", "辰"]
    suffixes = ["科技", "信息", "网络", "智能", "数据", "集团", "有限公司"]
    return random.choice(prefixes) + random.choice(cores) + random.choice(suffixes)


def generate_jds(n: int = 120_000) -> pd.DataFrame:
    """Generate a synthetic job description dataset."""
    majors = list(MAJORS.keys())
    # Weight by inverse risk so safer majors have more postings
    weights = np.array([max(1, 100 - MAJORS[m]["risk_mean"]) for m in majors], dtype=float)
    weights = weights / weights.sum()

    records = []
    for i in range(n):
        major = np.random.choice(majors, p=weights)
        profile = MAJORS[major]

        # Seniority distribution: weighted toward junior for high-risk majors
        if profile["risk_mean"] > 70:
            seniority = random.choices(SENIORITY_LEVELS, weights=[0.6, 0.3, 0.1])[0]
        elif profile["risk_mean"] < 35:
            seniority = random.choices(SENIORITY_LEVELS, weights=[0.2, 0.4, 0.4])[0]
        else:
            seniority = random.choices(SENIORITY_LEVELS, weights=[0.35, 0.45, 0.2])[0]

        city, city_factor = random.choice(CITIES)
        base_salary = np.random.normal(profile["salary_mean"], profile["salary_std"]) * city_factor

        edu = random.choices(EDU_LEVELS, weights=[0.15, 0.55, 0.25, 0.05])[0]
        edu_bonus = {"大专": 0.9, "本科": 1.0, "硕士": 1.15, "博士": 1.35}[edu]
        seniority_bonus = {"初级": 0.85, "中级": 1.15, "高级": 1.6}[seniority]

        salary_min = int(base_salary * 0.85 * edu_bonus * seniority_bonus / 100) * 100
        salary_max = int(base_salary * 1.15 * edu_bonus * seniority_bonus / 100) * 100

        company = _sample_company_name()
        title = seniority + major.replace("/", "") + random.choice(["", "岗", "工程师", "专员"])
        description = _build_description(title, major, seniority, company)

        # True risk is calibrated by major mean + seniority adjustment
        seniority_risk_offset = {"初级": 8, "中级": 0, "高级": -10}[seniority]
        true_risk = np.random.normal(profile["risk_mean"] + seniority_risk_offset, profile["risk_std"])
        true_risk = np.clip(true_risk, 5, 98)

        # Experience loosely tied to seniority
        if seniority == "初级":
            exp_min, exp_max = random.choice([(0, 1), (1, 3)])
        elif seniority == "中级":
            exp_min, exp_max = random.choice([(1, 3), (3, 5)])
        else:
            exp_min, exp_max = random.choice([(3, 5), (5, 10)])

        record = {
            "jd_id": f"JD{i:08d}",
            "title": title,
            "major": major,
            "category": profile["category"],
            "seniority": seniority,
            "company": company,
            "description": description,
            "requirements": "；".join(random.sample(REQUIREMENT_PHRASES, k=random.randint(3, 6))),
            "city": city,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "edu_level": edu,
            "exp_min": exp_min,
            "exp_max": exp_max,
            "company_size": random.choice(COMPANY_SIZES),
            "pub_date": pd.Timestamp("2026-06-01") - pd.Timedelta(days=random.randint(0, 90)),
            "true_risk": round(true_risk, 2),
        }
        records.append(record)

    df = pd.DataFrame(records)
    return df


def save_sample_data(output_path: str | Path = "data/sample_jds.csv", n: int = 120_000) -> Path:
    """Generate and save sample data."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_jds(n)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


if __name__ == "__main__":
    p = save_sample_data()
    print(f"Sample data saved to {p}")
