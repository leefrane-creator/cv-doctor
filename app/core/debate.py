"""
CV Doctor — 辩论引擎

多Agent辩论的核心逻辑。强制反对机制 + 共识收敛。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..models.prompts import DEBATE_ROUND_PROMPT, DEBATE_SYSTEM_PROMPT, EXPERT_PROMPTS
from ..models.schemas import (
    DebatePosition,
    DebateRecord,
    DebateRound,
    ExpertDiagnosis,
    ExpertRole,
)
from ..services.llm import get_llm_service

logger = logging.getLogger(__name__)

# 所有角色列表（用于辩论）
ALL_EXPERT_ROLES = [
    ExpertRole.HR_SCREENER,
    ExpertRole.HIRING_MANAGER,
    ExpertRole.CAREER_COACH,
    ExpertRole.INDUSTRY_MENTOR,
    ExpertRole.ATS_SIMULATOR,
]


async def run_debate_session(diagnoses: list[ExpertDiagnosis], context: dict) -> DebateRecord:
    """
    执行完整的辩论会话

    流程：
    1. 从各专家的发现中筛选辩题（高影响力+潜在争议）
    2. 对每个辩题组织一轮辩论
    3. 收集共识/分歧
    """
    llm = get_llm_service()
    rounds_list: list[DebateRound] = []
    total_new_findings = 0
    resolved_disagreements = 0

    # ── 步骤1: 生成辩题 ──
    debate_topics = _select_debate_topics(diagnoses)
    logger.info(f"选中 {len(debate_topics)} 个辩题")

    # ── 步骤2: 逐轮辩论 ──
    for round_idx, topic in enumerate(debate_topics):
        logger.info(f"辩论第 {round_idx + 1} 轮: {topic['topic']}")

        positions: list[DebatePosition] = []
        role_display_map = {
            ExpertRole.HR_SCREENER: "HR筛选官",
            ExpertRole.HIRING_MANAGER: "招聘经理",
            ExpertRole.CAREER_COACH: "职业教练",
            ExpertRole.INDUSTRY_MENTOR: "行业导师",
            ExpertRole.ATS_SIMULATOR: "ATS模拟器",
        }

        for role in ALL_EXPERT_ROLES:
            display_role = role_display_map[role]
            prompt = DEBATE_ROUND_PROMPT.format(
                round_num=round_idx + 1,
                topic=topic["topic"],
                initiator=topic["initiator"],
                trigger_finding=topic["trigger_content"],
                role=display_role,
            )
            try:
                response = llm.chat(DEBATE_SYSTEM_PROMPT, prompt, max_tokens=800)
                stance, argument = _parse_debate_response(response)
                positions.append(DebatePosition(
                    role=role,
                    stance=stance,
                    argument=argument,
                    evidence_refs=[topic["finding_id"]],
                ))
            except Exception as e:
                logger.warning(f"辩论角色 {display_role} 回应异常: {e}")
                positions.append(DebatePosition(
                    role=role,
                    stance="中立修正",
                    argument=f"因技术原因未能参与本轮讨论。",
                    evidence_refs=[],
                ))

        # 判定共识级别
        stances = [p.stance for p in positions]
        support_count = stances.count("支持")
        oppose_count = stances.count("反对")
        total_voting = support_count + oppose_count

        if support_count >= 4:
            consensus_level = "strong_consensus"
            resolution = f"强烈共识：多数专家支持该观点 ({support_count}/{len(positions)})"
            resolved_disagreements += 1
        elif support_count >= 3:
            consensus_level = "weak_consensus"
            resolution = f"弱共识：多数倾向于支持 ({support_count}/{len(positions)})，但存在保留意见"
            resolved_disagreements += 1
        elif oppose_count >= 3:
            consensus_level = "strong_consensus"
            resolution = f"强烈共识：多数专家认为该问题不成立或不重要 ({oppose_count}/{len(positions)})"
            resolved_disagreements += 1
        else:
            consensus_level = "no_consensus"
            resolution = f"未达成共识：各方立场分歧明显。支持 {support_count} vs 反对 {oppose_count}"

        debate_round = DebateRound(
            round_id=round_idx + 1,
            topic=topic["topic"],
            trigger_finding_id=topic["finding_id"],
            positions=positions,
            resolution=resolution,
            consensus_level=consensus_level,
        )
        rounds_list.append(debate_round)

        # 检查辩论中是否产生了新洞察（简化版）
        new_insights = sum(1 for p in positions if "新发现" in p.argument or "补充" in p.argument)
        total_new_findings += new_insights

    return DebateRecord(
        rounds=rounds_list,
        total_rounds=len(rounds_list),
        key_disagreements_resolved=resolved_disagreements,
        new_findings_emerged=total_new_findings,
    )


def _select_debate_topics(diagnoses: list[ExpertDiagnosis]) -> list[dict]:
    """
    从所有专家的发现中筛选适合辩论的话题

    选择标准：
    1. severity 为 critical 或 major 的发现优先
    2. 多个专家涉及同一类别的 → 天然适合辩论
    3. 分数差异大的专家之间容易产生分歧
    """
    topics: list[dict] = []
    seen_categories: set[str] = set()

    # 收集所有 finding，按严重度排序
    all_findings: list[tuple[ExpertDiagnosis, Any]] = []
    for diag in diagnoses:
        for f in diag.findings:
            severity_order = {"critical": 0, "major": 1, "minor": 2, "suggestion": 3}
            priority = severity_order.get(f.severity, 99)
            all_findings.append((priority, diag, f))

    all_findings.sort(key=lambda x: x[0])

    # 选出 top N 作为辩题（最多5轮）
    max_rounds = 5
    for priority, diag, finding in all_findings[:max_rounds * 3]:
        cat_key = f"{finding.category}:{finding.title}"
        if cat_key not in seen_categories and len(topics) < max_rounds:
            seen_categories.add(cat_key)
            topics.append({
                "finding_id": finding.id,
                "topic": f"[{diag.display_name}] {finding.title}",
                "trigger_content": finding.description or finding.title,
                "initiator": diag.display_name,
                "severity": finding.severity,
                "category": finding.category,
            })

    # 如果话题不够，从高分差的专家组合中补选
    if len(topics) < 3:
        scores = [(d.role, d.score) for d in diagnoses]
        scores.sort(key=lambda x: x[1])
        if len(scores) >= 2:
            lowest = min(scores, key=lambda x: x[1])
            highest = max(scores, key=lambda x: x[1])
            if highest[1] - lowest[1] > 15:
                topics.append({
                    "finding_id": "score_gap",
                    "topic": f"评分差距显著：最高分({highest[1]})与最低分({lowest[1]})相差{highest[1]-lowest[1]}分",
                    "trigger_content": f"{highest[0].value}给出了较高评价，而{lowest[0].value}给出了较低评价，需要讨论差距来源。",
                    "initiator": "系统",
                    "severity": "major",
                    "category": "cross_expert",
                })

    return topics


def _parse_debate_response(response: str) -> tuple[str, str]:
    """
    解析专家的辩论回应，提取立场和论点
    支持格式：
    - **立场**：支持/反对/中立修正
    - 或者在开头明确声明立场
    """
    text = response.strip()

    # 尝试提取立场关键词
    stance = "中立修正"
    if "反对" in text[:100] or "不同意" in text[:100] or "质疑" in text[:100]:
        stance = "反对"
    elif "支持" in text[:100] or "同意" in text[:100] or "认同" in text[:100]:
        stance = "支持"
    elif "部分同意" in text[:100] or "有条件支持" in text[:100]:
        stance = "中立修正"

    # 清理论点文本（去掉可能的立场标记前缀）
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if line.startswith("**") and ("立场" in line or "态度" in line):
            continue
        if line and (line.startswith("立场") or line.startswith("我")) and len(line) < 20:
            continue
        cleaned_lines.append(line)

    argument = "\n".join(cleaned_lines).strip()
    if not argument:
        argument = text

    return stance, argument
