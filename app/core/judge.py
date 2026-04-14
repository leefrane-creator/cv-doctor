"""
CV Doctor — 裁判裁决模块

综合五位专家的诊断结果和辩论记录，给出最终裁决。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..models.prompts import JUDGE_PROMPT, JUDGE_SYSTEM_PROMPT
from ..models.schemas import (
    Dimension,
    ExpertDiagnosis,
    ExpertRole,
    FinalVerdict,
    Grade,
    OptimizationSuggestion,
    Priority,
    PreScoreResult,
)
from ..services.llm import get_llm_service

logger = logging.getLogger(__name__)


def _determine_grade(score: int) -> Grade:
    """根据分数确定等级"""
    if score >= 95: return Grade.A_PLUS
    if score >= 88: return Grade.A
    if score >= 80: return Grade.A_MINUS
    if score >= 75: return Grade.B_PLUS
    if score >= 68: return Grade.B
    if score >= 60: return Grade.B_MINUS
    if score >= 53: return Grade.C_PLUS
    if score >= 45: return Grade.C
    if score >= 30: return Grade.D
    return Grade.F


def _ats_pass_estimate(expert_scores: dict[str, int]) -> str:
    """基于 ATS 模拟器分数估算通过率"""
    ats_score = expert_scores.get("ats_simulator", 70)
    if ats_score >= 85: return "90%+"
    if ats_score >= 75: return "75-85%"
    if ats_score >= 60: return "55-70%"
    if ats_score >= 45: return "35-55%"
    return "<35%"


async def run_judge_verdict(
    diagnoses: list[ExpertDiagnosis],
    debate_record: Any | None,   # Optional[DebateRecord]
    context: dict,
    pre_score: PreScoreResult,
) -> tuple[FinalVerdict, list[OptimizationSuggestion]]:
    """
    执行裁判裁决

    Returns:
        (最终裁决, 优化建议列表)
    """
    llm = get_llm_service()

    # 构建专家诊断摘要
    diag_summary_parts = []
    for d in diagnoses:
        findings_summary = []
        for f in d.findings[:3]:
            findings_summary.append(f"- [{f.severity}] {f.title}: {f.description[:80]}")
        
        diag_summary_parts.append(f"""
### {d.display_name}（得分: {d.score}/100）
**总体判断**: {d.summary}

**关键发现**:
{chr(10).join(findings_summary)}

**核心洞察**: {d.key_insight}
""")

    diag_summary = "\n".join(diag_summary_parts)

    # 构建辩论摘要
    debate_summary = ""
    if debate_record and debate_record.rounds:
        round_summaries = []
        for r in debate_record.rounds:
            pos_str = "\n".join([f"- **{p.role.value}**: [{p.stance}] {p.argument[:120]}" for p in r.positions])
            round_summaries.append(f"""### 第{r.round_id}轮: {r.topic}
**结论**: {r.resolution}（{r.consensus_level}）

**各方观点**:
{pos_str}
""")
        debate_summary = "\n".join(round_summaries)
        debate_summary += f"\n\n**统计**: 总计{debate_record.total_rounds}轮辩论，解决{debate_record.key_disagreements_resolved}个分歧，产生{debate_record.new_findings_emerged}个新发现"
    else:
        debate_summary = "本次未启用深度辩论模式"

    # 构建裁判输入
    resume_raw = context.get("resume_raw", "")[:2000]
    target_job = context.get("target_job_title") or "未指定"

    judge_user_prompt = JUDGE_PROMPT.format(
        expert_diagnoses_summary=diag_summary,
        debate_summary=debate_summary,
        resume_summary=resume_raw,
        target_job=target_job,
    )

    try:
        result = llm.chat_json(JUDGE_SYSTEM_PROMPT, judge_user_prompt, max_tokens=3000)
    except Exception as e:
        logger.warning(f"裁判LLM调用失败，使用规则降级: {e}")
        result = {}

    # 提取最终评分
    final_score = int(result.get("final_score", pre_score.overall_score))
    
    # 如果LLM没返回完整结构，用规则生成
    verdict = result.get("verdict_summary") or _generate_rule_based_verdict(diagnoses, pre_score)
    strengths = result.get("strengths", [])
    weaknesses = result.get("weaknesses", [])
    must_fix = result.get("must_fix_before_apply", [])

    # 如果LLM返回的内容不够丰富，用规则补充
    if not strengths:
        strengths = _extract_strengths(diagnoses)
    if not weaknesses:
        weaknesses = _extract_weaknesses(diagnoses)
    if not must_fix:
        must_fix = [w for w in weaknesses[:3]]

    # 计算加权平均分作为最终分数参考
    expert_scores = {d.role.value: d.score for d in diagnoses}
    avg_score = round(sum(expert_scores.values()) / len(expert_scores)) if expert_scores else 60
    
    # 取LLM分数和平均分的折中
    if final_score > 0:
        final_score = round((final_score * 0.6) + (avg_score * 0.4))
    else:
        final_score = avg_score

    final_verdict = FinalVerdict(
        grade=_determine_grade(final_score),
        overall_score=final_score,
        ats_pass_rate=_ats_pass_estimate(expert_scores),
        verdict_summary=verdict,
        strengths=strengths,
        weaknesses=weaknesses,
        must_fix_before_apply=must_fix,
    )

    # ── 生成优化建议 ──
    suggestions = _build_suggestions(diagnoses, debate_record, result)

    return final_verdict, suggestions


def _generate_rule_based_verdict(diagnoses: list[ExpertDiagnosis],
                                  pre_score: PreScoreResult) -> str:
    """基于规则的降级裁决文本"""
    scores = [d.score for d in diagnoses]
    lowest = min(scores) if scores else 50
    highest = max(scores) if scores else 60
    avg = round(sum(scores) / len(scores)) if scores else 55

    parts = []
    if avg >= 75:
        parts.append("这是一份整体质量不错的简历。")
    elif avg >= 60:
        parts.append("这份简历处于中等水平，有明显提升空间。")
    else:
        parts.append("这份简历需要较大幅度的修改才能达到理想效果。")

    lowest_roles = [d.display_name for d in diagnoses if d.score == lowest]
    if lowest_roles:
        parts.append(f"特别是{'、'.join(lowest_roles)}指出的方面值得重点关注。")

    gap = highest - lowest
    if gap > 20:
        parts.append(f"不同专家的评价存在较大分歧（最高{highest}分vs最低{lowest}分），说明简历在某些维度表现不均衡。")

    return " ".join(parts)


def _extract_strengths(diagnoses: list[ExpertDiagnosis]) -> list[str]:
    """从专家诊断中提取优势"""
    strengths = []
    for d in sorted(diagnoses, key=lambda x: -x.score):  # 高分排前面
        # 从 summary 和 key_insight 中提取正面信息
        for source in [d.summary, d.key_insight]:
            if any(word in source for word in ["好", "优秀", "出色", "清晰", "完整", "亮点", "优势"]):
                sentence = source.strip()[:100]
                if sentence and sentence not in strengths:
                    strengths.append(sentence)
                    break
        if len(strengths) >= 5:
            break

    if not strengths:
        strengths = ["简历格式基本规范", "内容覆盖主要工作经历"]
    return strengths[:5]


def _extract_weaknesses(diagnoses: list[ExpertDiagnosis]) -> list[str]:
    """从专家诊断中提取弱点"""
    weaknesses = []
    for d in sorted(diagnoses, key=lambda x: x.score):  # 低分排前面
        for f in d.findings:
            if f.severity in ("critical", "major"):
                item = f"{f.title}: {f.description[:60]}"
                if item not in weaknesses:
                    weaknesses.append(item)
            if len(weaknesses) >= 5:
                break
        if len(weaknesses) >= 5:
            break

    return weaknesses[:5]


def _build_suggestions(
    diagnoses: list[ExpertDiagnosis],
    debate_record: Any,
    llm_result: dict,
) -> list[OptimizationSuggestion]:
    """
    从专家诊断 + 辩论记录中构建优化建议列表

    排序策略：
    - P0: critical 级别的问题 + 辩论达成强共识的建议
    - P1: major 级别 + 弱共识
    - P2: minor / suggestion
    """
    suggestions: list[OptimizationSuggestion] = []

    # 收集所有 finding 并去重合并
    finding_map: dict[str, dict] = {}  # category:title -> merged data

    for d in diagnoses:
        for f in d.findings:
            key = f"{f.category}:{f.title}"
            if key not in finding_map:
                finding_map[key] = {
                    "finding": f,
                    "affected_experts": [],
                    "debate_boost": False,
                }
            finding_map[key]["affected_experts"].append(d.role)

    # 标记被辩论过的话题（置信度加成）
    if debate_record and debate_record.rounds:
        debated_ids = {r.trigger_finding_id for r in debate_record.rounds}
        for key, data in finding_map.items():
            if data["finding"].id in debated_ids or data["finding"].id == "score_gap":
                data["debate_boost"] = True

    # 转换并排序
    for key, data in finding_map.items():
        f = data["finding"]
        severity_priority = {"critical": Priority.P0, "major": Priority.P1, "minor": Priority.P2, "suggestion": Priority.P2}
        
        # 辩论共识提升一级
        priority = severity_priority.get(f.severity, Priority.P2)
        if data["debate_boost"] and priority == Priority.P2:
            priority = Priority.P1

        effort = "easy"
        if f.severity == "critical":
            effort = "hard"
        elif f.severity == "major":
            effort = "medium"

        experts_str = ", ".join([e.value for e in data["affected_experts"]])
        rationale = f"由{experts_str}共同指出"
        if data["debate_boost"]:
            rationale += "，经辩论验证"

        suggestions.append(OptimizationSuggestion(
            id=f"s{len(suggestions)+1:03d}",
            priority=priority,
            category=f.category,
            title=f.title,
            original_text=f.original_text,
            improved_text=f.suggested_fix,
            rationale=rationale,
            affected_experts=data["affected_experts"],
            effort_estimate=effort,
        ))

    # 排序：P0 > P1 > P2
    priority_order = {Priority.P0: 0, Priority.P1: 1, Priority.P2: 2}
    suggestions.sort(key=lambda s: priority_order[s.priority])

    return suggestions
