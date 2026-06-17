"""AI-replacement risk scoring for job descriptions.

Provides multiple scoring backends:
- RuleBasedScorer: fast, zero-cost, zero-dependency scoring
- LLMScorer: semantic scoring via OpenAI-compatible API or local Ollama
"""
from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import requests


class BaseScorer:
    """Base class for risk scorers."""

    dimensions = [
        "programmability",      # 可程序化程度
        "generative_dependency", # 生成内容依赖度
        "human_interaction",    # 人际互动不可替代性（反向）
        "physical_world",       # 物理世界操作需求（反向）
        "compliance_risk",      # 合规与责任边界（反向）
    ]

    def score(self, title: str, description: str, requirements: str) -> dict[str, float]:
        """Return a dict with per-dimension scores and overall risk_score (0-100)."""
        raise NotImplementedError


class RuleBasedScorer(BaseScorer):
    """Fast rule-based scorer using keyword heuristics.

    Calibrated to roughly match 2024-2026 labor market consensus.
    """

    # Domain-level anchors: these majors are strongly protective or risky
    DOMAIN_ANCHORS = {
        "翻译/小语种": {"risk": 88, "direction": 1},
        "基础会计学": {"risk": 82, "direction": 1},
        "行政管理": {"risk": 78, "direction": 1},
        "基础平面设计": {"risk": 74, "direction": 1},
        "护理学": {"risk": 20, "direction": -1},
        "临床医学": {"risk": 16, "direction": -1},
        "口腔医学": {"risk": 17, "direction": -1},
        "电气工程及其自动化": {"risk": 24, "direction": -1},
        "机器人工程": {"risk": 28, "direction": -1},
        "人工智能": {"risk": 32, "direction": -1},
        "数据科学与大数据技术": {"risk": 36, "direction": -1},
        "法学": {"risk": 30, "direction": -1},
        "心理学": {"risk": 28, "direction": -1},
    }

    # Keywords that push risk UP (easily automated / generative tasks)
    HIGH_RISK_KEYWORDS = {
        "programmability": [
            "录入", "数据录入", "整理", "归档", "核对", "对账", "报销", "发票", "凭证",
            "排版", "格式调整", "翻译", "口译", "笔译", "本地化",
            "客服", "回复", "答疑", "初级", "助理", "实习生", "基础", "重复",
            "日报", "周报", "纪要", "海报", "banner", "详情页", "精修", "抠图",
            "美工", "平面设计", "电商图", "模板",
        ],
        "generative_dependency": [
            "文案", "文章", "脚本", "策划", "创意", "设计", "作图", "生成",
            "PPT", "汇报材料", "总结", "会议纪要", "报告", "邮件", "合同模板",
            "代码", "编程", "开发", "测试用例", "接口文档", "注释", "切图",
        ],
    }

    # Keywords that push risk DOWN (protective factors)
    LOW_RISK_KEYWORDS = {
        "human_interaction": [
            "心理咨询", "患者", "护理", "照护", "沟通", "谈判", "调解", "教学",
            "面谈", "家访", "危机干预", "团队管理", "带队", "培训", "辅导",
            "信任", "共情", "情绪", "家属", "患儿",
        ],
        "physical_world": [
            "现场", "施工", "设备", "调试", "维修", "安装", "巡检", "实验",
            "手术", "操作", "驾驶", "电气", "机械", "土木", "建筑", "电网",
            "变电站", "配电", "接线", "动手", "故障诊断",
        ],
        "compliance_risk": [
            "签字", "负责", "法律责任", "执业资格", "医师", "护士", "律师",
            "注册会计师", "安全", "合规", "审计", "监管", "出庭", "处方",
            "医疗", "诊断", "治疗", "手术", "生命体征", "急救",
        ],
    }

    # AI/engineering seniority signals that REDUCE risk
    AI_PROTECTIVE_KEYWORDS = [
        "架构", "系统设计", "算法", "大模型", "模型训练", "微调", "Agent",
        "分布式", "高并发", "高可用", "性能优化", "技术战略", "核心模块",
        "风险决策", "故障诊断", "技术改造", "团队指导", "复杂系统",
        "计算机", "软件工程", "人工智能", "数据科学",
    ]

    def score(self, title: str, description: str, requirements: str) -> dict[str, float]:
        text = f"{title} {description} {requirements}"
        text_lower = text.lower()

        # 1. Detect domain anchor from title
        anchor_risk = None
        for major, anchor in self.DOMAIN_ANCHORS.items():
            if major in title or major.replace("/", "") in title:
                anchor_risk = anchor["risk"]
                break

        # 2. Keyword-based dimension scores
        high_hits = {k: sum(1 for kw in v if kw in text) for k, v in self.HIGH_RISK_KEYWORDS.items()}
        low_hits = {k: sum(1 for kw in v if kw in text) for k, v in self.LOW_RISK_KEYWORDS.items()}
        ai_protective_hits = sum(1 for kw in self.AI_PROTECTIVE_KEYWORDS if kw in text)

        programmability = min(10, 3 + high_hits["programmability"] * 1.0)
        generative_dependency = min(10, 3 + high_hits["generative_dependency"] * 0.9)
        human_interaction = min(10, 2 + low_hits["human_interaction"] * 1.4)
        physical_world = min(10, 2 + low_hits["physical_world"] * 1.2)
        compliance_risk = min(10, 2 + low_hits["compliance_risk"] * 1.6)

        # Inverse protective dimensions
        human_interaction_inv = 10 - human_interaction
        physical_world_inv = 10 - physical_world
        compliance_risk_inv = 10 - compliance_risk

        # Weighted overall risk (0-100)
        overall = (
            programmability * 0.28 +
            generative_dependency * 0.22 +
            human_interaction_inv * 0.22 +
            physical_world_inv * 0.15 +
            compliance_risk_inv * 0.13
        ) * 10

        # Seniority adjustment: senior roles are safer
        if "高级" in title or "架构" in title or "总监" in title:
            overall -= 12
        elif "中级" in title or "主管" in title:
            overall -= 5
        elif "初级" in title or "助理" in title or "实习生" in title:
            overall += 8

        # AI/engineering protective adjustment
        if ai_protective_hits >= 1 and ("工程" in title or "计算机" in title or "人工智能" in title or "数据" in title or "软件" in title):
            overall -= 18

        # Blend with domain anchor if available (anchor has 60% weight)
        if anchor_risk is not None:
            overall = overall * 0.4 + anchor_risk * 0.6

        overall = max(5, min(98, overall))

        return {
            "programmability": round(programmability, 1),
            "generative_dependency": round(generative_dependency, 1),
            "human_interaction": round(human_interaction_inv, 1),
            "physical_world": round(physical_world_inv, 1),
            "compliance_risk": round(compliance_risk_inv, 1),
            "risk_score": round(overall, 1),
        }


class LLMScorer(BaseScorer):
    """LLM-based semantic scorer via OpenAI-compatible API."""

    def __init__(
        self,
        model: str = "qwen3-plus",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
    ):
        self.model = model
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.temperature = temperature

    def score(self, title: str, description: str, requirements: str) -> dict[str, float]:
        if not self.api_key:
            raise RuntimeError("LLMScorer requires LLM_API_KEY env var or api_key argument")

        system_prompt = (
            "你是一位劳动力市场分析师。请根据岗位描述，从以下5个维度评估该岗位被AI替代的风险，"
            "每个维度给出0-10的分数（10=风险最高）。最后输出overall_risk（0-100）和JSON。\n"
            "维度：\n"
            "1. programmability: 任务可程序化程度\n"
            "2. generative_dependency: 生成内容依赖度\n"
            "3. human_interaction: 人际互动不可替代性的缺失程度（越高说明人际部分越少、越危险）\n"
            "4. physical_world: 物理世界操作需求的缺失程度（越高说明动手越少、越危险）\n"
            "5. compliance_risk: 合规责任边界的缺失程度（越高说明责任越低、越危险）\n"
            "只输出JSON，不要解释。"
        )
        user_prompt = f"岗位：{title}\n描述：{description}\n要求：{requirements}"

        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": self.temperature,
                    "response_format": {"type": "json_object"},
                },
                timeout=60,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            data = json.loads(content)
            return {
                "programmability": float(data.get("programmability", 5)),
                "generative_dependency": float(data.get("generative_dependency", 5)),
                "human_interaction": float(data.get("human_interaction", 5)),
                "physical_world": float(data.get("physical_world", 5)),
                "compliance_risk": float(data.get("compliance_risk", 5)),
                "risk_score": float(data.get("overall_risk", data.get("risk_score", 50))),
            }
        except Exception as e:
            # Fallback to rule-based if LLM fails
            print(f"LLM scoring failed for '{title}', falling back to rules: {e}")
            return RuleBasedScorer().score(title, description, requirements)


def score_dataframe(df: pd.DataFrame, scorer: BaseScorer | None = None) -> pd.DataFrame:
    """Apply scorer to every row of a JD dataframe."""
    scorer = scorer or RuleBasedScorer()
    scores = df.apply(
        lambda row: scorer.score(row["title"], row["description"], row["requirements"]),
        axis=1,
    )
    score_df = pd.DataFrame(scores.tolist(), index=df.index)
    return pd.concat([df, score_df], axis=1)
