"""
CV Doctor — 核心流水线编排器

六层处理流程的统一调度中心。
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from ..models.prompts import (
    BASELINE_COMPARE_PROMPT,
    JUDGE_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    RESUME_PARSE_PROMPT,
    get_expert_display_names,
)
from ..models.schemas import (
    DebateRecord,
    DiagnosisReport,
    Dimension,
    DimensionScore,
    ExpertDiagnosis,
    ExpertRole,
    FinalVerdict,
    OptimizationSuggestion,
    PreScoreResult,
)
from .agents import run_single_expert_diagnosis
from .debate import run_debate_session
from .judge import run_judge_verdict
from ..services.llm import get_llm_service

logger = logging.getLogger(__name__)

# 角色顺序（用于展示）
EXPERT_ROLE_ORDER = [
    ExpertRole.HR_SCREENER,
    ExpertRole.HIRING_MANAGER,
    ExpertRole.CAREER_COACH,
    ExpertRole.INDUSTRY_MENTOR,
    ExpertRole.ATS_SIMULATOR,
]


class CVPipeline:
    """简历诊断六层流水线"""

    def __init__(self):
        self.llm = get_llm_service()
        self.display_names = get_expert_display_names()

    # ================================================================
    # 公开入口
    # ================================================================

    async def diagnose(
        self,
        resume_text: str,
        jd_text: str | None = None,
        target_job_title: str | None = None,
        deep_mode: bool = True,
    ) -> DiagnosisReport:
        """
        执行完整诊断流程
        """
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        logger.info(f"[{request_id}] 开始简历诊断 (deep_mode={deep_mode})")

        # ── Layer 1: 解析 ──
        logger.info(f"[{request_id}] Layer 1/6: 解析简历...")
        parsed_resume = self._layer1_parse(resume_text)

        # ── Layer 2: 基线对比 ──
        logger.info(f"[{request_id}] Layer 2/6: 基线对比...")
        baseline_result = self._layer2_baseline(parsed_resume, jd_text, target_job_title)

        # ── Layer 3: 预评分 ──
        logger.info(f"[{request_id}] Layer 3/6: 预评分...")
        pre_score = self._layer3_prescore(parsed_resume, baseline_result, jd_text)

        # ── Layer 4: 并行专家诊断 ⭐ ──
        logger.info(f"[{request_id}] Layer 4/6: 5位专家并行诊断...")
        context = self._build_context(resume_text, parsed_resume, jd_text, target_job_title, pre_score)
        expert_diagnoses = await self._layer4_expert_diagnosis(context)

        # ── Layer 5: 辩论（可选）⭐ ──
        debate_record = None
        if deep_mode:
            logger.info(f"[{request_id}] Layer 5/6: 专家辩论...")
            debate_record = await self._layer5_debate(expert_diagnoses, context)

        # ── Layer 6: 裁判裁决 ⭐ ──
        logger.info(f"[{request_id}] Layer 6/6: 裁判裁决...")
        final_verdict, suggestions = await self._layer6_judge(
            expert_diagnoses, debate_record, context, pre_score
        )

        # 组装最终报告
        processing_time = time.time() - start_time
        report = DiagnosisReport(
            request_id=request_id,
            resume_summary=self._generate_resume_summary(parsed_resume),
            pre_score=pre_score,
            expert_diagnoses=expert_diagnoses,
            debate_record=debate_record,
            final_verdict=final_verdict,
            suggestions=suggestions,
            optimized_resume_preview=None,
            processing_time_seconds=round(processing_time, 1),
        )
        logger.info(f"[{request_id}] 诊断完成，总耗时 {processing_time:.1f}s")
        return report

    # ================================================================
    # Layer 1: 解析
    # ================================================================

    def _layer1_parse(self, resume_text: str) -> dict:
        user_prompt = f"""请解析以下简历文本：

---
{resume_text}
---

请输出 JSON 格式的结构化数据。"""
        try:
            result = self.llm.chat_json(RESUME_PARSE_PROMPT, user_prompt)
            return result
        except Exception as e:
            logger.warning(f"解析失败，使用原始文本: {e}")
            return {"raw_text": resume_text, "raw_sections": {"full_content": resume_text}}

    # ================================================================
    # Layer 2: 基线对比
    # ================================================================

    def _layer2_baseline(self, parsed: dict, jd_text: str | None,
                         target_job: str | None) -> dict:
        extra_context = ""
        if jd_text:
            extra_context += f"\n\n目标职位描述(JD)：\n{jd_text}"
        if target_job:
            extra_context += f"\n\n目标职位：{target_job}"

        user_prompt = f"""以下是用户简历的解析结果：
```json
{json.dumps(parsed, ensure_ascii=False, indent=2)}
```
{extra_context}

请与优秀简历标准进行对比分析。"""
        try:
            return self.llm.chat_json(BASELINE_COMPARE_PROMPT, user_prompt)
        except Exception as e:
            logger.warning(f"基线对比失败: {e}")
            return {}

    # ================================================================
    # Layer 3: 预评分
    # ================================================================

    def _layer3_prescore(self, parsed: dict, baseline: dict,
                         jd_text: str | None) -> PreScoreResult:
        """6维度快速预评分"""
        dimensions_data = [
            (Dimension.COMPLETENESS, "完整性", "基本信息、联系方式、各模块是否齐全"),
            (Dimension.RELEVANCE, "相关性", "内容与目标职位的匹配程度"),
            (Dimension.IMPACT, "成果量化", "工作成果是否有数据支撑、是否用STAR法则"),
            (Dimension.CLARITY, "表达清晰度", "语言是否简洁有力、逻辑是否清晰"),
            (Dimension.FORMATTING, "格式规范", "排版是否专业、层次是否分明"),
            (Dimension.GROWTH_NARRATIVE, "成长叙事", "职业发展轨迹是否连贯有说服力"),
        ]

        scores: list[DimensionScore] = []
        for dim, name, desc in dimensions_data:
            score = self._estimate_dimension_score(parsed, baseline, dim, desc)
            scores.append(score)

        overall = round(sum(s.score for s in scores) / len(scores))
        top_issues_scores = sorted(scores, key=lambda x: x.score)[:3]

        return PreScoreResult(
            dimension_scores=scores,
            overall_score=overall,
            quick_verdict=self._quick_verdict_template(overall),
            top_issues=[f"{s.dimension.value}: {s.reasoning}" for s in top_issues_scores],
        )

    def _estimate_dimension_score(self, parsed: dict, _baseline: dict,
                                   dim: Dimension, desc: str) -> DimensionScore:
        """估算单维度分数"""
        text_len = len(json.dumps(parsed, ensure_ascii=False))
        has_experiences = bool(parsed.get("experiences"))
        has_education = bool(parsed.get("education"))
        has_skills = bool(parsed.get("skills"))

        base_score = 60
        if dim == Dimension.COMPLETENESS:
            base_score += (20 if has_experiences else -10)
            base_score += (10 if has_education else -5)
            base_score += (10 if has_skills else -5)
        elif dim == Dimension.IMPACT:
            raw = json.dumps(parsed, ensure_ascii=False)
            digit_count = sum(c.isdigit() for c in raw)
            base_score += min(digit_count // 3, 25)
        elif dim == Dimension.FORMATTING:
            base_score += min(text_len // 200, 30)

        score = max(0, min(100, base_score))
        reasoning_map = {
            Dimension.COMPLETENESS: "基础信息完整度评估",
            Dimension.RELEVANCE: "内容与目标岗位匹配度",
            Dimension.IMPACT: "量化成果和数据支撑程度",
            Dimension.CLARITY: "语言表达清晰度和专业性",
            Dimension.FORMATTING: "格式规范性和可读性",
            Dimension.GROWTH_NARRATIVE: "职业发展叙事连贯性",
        }
        return DimensionScore(
            dimension=dim,
            score=score,
            reasoning=reasoning_map.get(dim, desc),
        )

    @staticmethod
    def _quick_verdict_template(score: int) -> str:
        if score >= 85:
            return "优秀简历，细节优化即可"
        elif score >= 70:
            return "有竞争力，但存在可改进空间"
        elif score >= 55:
            return "中等水平，需要重点优化"
        else:
            return "建议大幅修改后重新投递"

    # ================================================================
    # Layer 4: 专家诊断
    # ================================================================

    async def _layer4_expert_diagnosis(self, context: dict) -> list[ExpertDiagnosis]:
        """并行运行5个专家的诊断任务"""
        import asyncio
        tasks = [run_single_expert_diagnosis(role, context) for role in EXPERT_ROLE_ORDER]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        diagnoses: list[ExpertDiagnosis] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"专家 {EXPERT_ROLE_ORDER[i].value} 诊断异常: {result}")
                continue
            diagnoses.append(result)

        return diagnoses

    # ================================================================
    # Layer 5: 辩论
    # ================================================================

    async def _layer5_debate(self, diagnoses: list[ExpertDiagnosis],
                              context: dict) -> DebateRecord:
        """执行辩论环节"""
        return await run_debate_session(diagnoses, context)

    # ================================================================
    # Layer 6: 裁判
    # ================================================================

    async def _layer6_judge(
        self,
        diagnoses: list[ExpertDiagnosis],
        debate: DebateRecord | None,
        context: dict,
        pre_score: PreScoreResult,
    ) -> tuple[FinalVerdict, list[OptimizationSuggestion]]:
        """执行裁判裁决"""
        return await run_judge_verdict(diagnoses, debate, context, pre_score)

    # ================================================================
    # 辅助方法
    # ================================================================

    def _build_context(self, resume_text: str, parsed: dict, jd_text: str | None,
                       target_job: str | None, pre_score: PreScoreResult) -> dict:
        """构建传递给各模块的上下文"""
        return {
            "resume_raw": resume_text,
            "resume_parsed": parsed,
            "jd_raw": jd_text,
            "jd_parsed": None,  # 可选：后续实现JD解析
            "target_job_title": target_job,
            "pre_score": pre_score.model_dump() if hasattr(pre_score, 'model_dump') else pre_score.__dict__,
        }

    def _generate_resume_summary(self, parsed: dict) -> str:
        """生成简历概要（用于报告头部展示）"""
        name = parsed.get("name") or "未知"
        current_role = ""
        if parsed.get("experiences"):
            current_role = parsed["experiences"][0].get("role", "") if isinstance(parsed["experiences"], list) else ""
        exp_count = len(parsed.get("experiences", []) or [])
        skill_count = len(parsed.get("skills", []) or [])
        return f"{name} | {current_role or '未指定'} | {exp_count}段工作经历 | {skill_count}项技能"


# 全局单例
_pipeline_instance: CVPipeline | None = None


def get_pipeline() -> CVPipeline:
    """获取流水线单例"""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = CVPipeline()
    return _pipeline_instance
