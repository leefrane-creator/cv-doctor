"""
CV Doctor — 专家 Agent 定义

5个独立诊断角色的执行逻辑。
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from ..models.prompts import EXPERT_PROMPTS, get_expert_display_names, get_expert_prompt
from ..models.schemas import (
    ExpertDiagnosis,
    ExpertRole,
    Finding,
)
from ..services.llm import get_llm_service

logger = logging.getLogger(__name__)

# 每个专家的默认发现数量
DEFAULT_FINDING_COUNT = 4


async def run_single_expert_diagnosis(role: ExpertRole, context: dict) -> ExpertDiagnosis:
    """
    运行单个专家的完整诊断流程

    Args:
        role: 专家角色
        context: 包含简历解析结果、JD、预评分等的上下文字典
    """
    llm = get_llm_service()
    display_name = get_expert_display_names().get(role.value, role.value)
    system_prompt = EXPERT_PROMPTS[role.value]

    # 构建用户输入
    resume_text = context.get("resume_raw", "")
    parsed = context.get("resume_parsed", {})
    jd_text = context.get("jd_raw", "")
    target_job = context.get("target_job_title", "")

    user_input_parts = [
        "## 待诊断的简历",
        f"\n{resume_text}",
    ]
    if jd_text:
        user_input_parts.append(f"\n## 目标职位描述(JD)\n{jd_text}")
    if target_job:
        user_input_parts.append(f"\n## 目标职位: {target_job}")

    # 加入预评分信息（让专家了解初步评估）
    pre_score = context.get("pre_score")
    if pre_score:
        user_input_parts.append(f"\n## 系统预评分\n```json\n{json.dumps(pre_score, ensure_ascii=False, indent=2)}\n```")

    # 加入基线对比信息（如果有的话）
    baseline = context.get("baseline_info")
    if baseline:
        user_input_parts.append(f"\n## 基线对比分析\n```json\n{json.dumps(baseline, ensure_ascii=False, indent=2)[:1000]}\n```")

    user_prompt = "\n".join(user_input_parts)

    # 要求输出结构化JSON
    full_system = system_prompt + "\n\n" + """## 输出格式要求

请以 JSON 格式输出你的完整诊断报告，包含以下字段：
```json
{
  "score": <0-100的整数>,
  "summary": "<3句话的总体判断>",
  "findings": [
    {
      "id": "<唯一ID，如f001>",
      "category": "<问题分类，如 format/content/structure/impact等>",
      "severity": "<critical/major/minor/suggestion>",
      "title": "<问题标题，简洁有力>",
      "description": "<详细描述和原因分析>",
      "location": "<在简历中的位置，如 工作经历-第1段>",
      "original_text": "<原文引用，如果有具体问题的话>",
      "suggested_fix": "<具体的修改建议或改写示例>",
      "confidence": <0.0到1.0之间的置信度>
    }
  ],
  "key_insight": "<最有价值的一句话洞察>"
}
```

确保 findings 数组有 {finding_count} 条高质量发现。""".format(
        finding_count=DEFAULT_FINDING_COUNT
    )

    logger.info(f"[{role.value}] 开始诊断...")
    try:
        result_json = llm.chat_json(full_system, user_prompt)

        # 转换为 Finding 对象列表
        findings: list[Finding] = []
        for raw_f in result_json.get("findings", []):
            try:
                findings.append(Finding(
                    id=raw_f.get("id", str(uuid.uuid4())[:6]),
                    category=raw_f.get("category", "general"),
                    severity=raw_f.get("severity", "minor"),
                    title=raw_f.get("title", ""),
                    description=raw_f.get("description", ""),
                    location=raw_f.get("location"),
                    original_text=raw_f.get("original_text"),
                    suggested_fix=raw_f.get("suggested_fix"),
                    confidence=float(raw_f.get("confidence", 0.8)),
                ))
            except Exception as e:
                logger.warning(f"Finding 解析跳过: {e}")

        diagnosis = ExpertDiagnosis(
            role=role,
            display_name=display_name,
            score=int(result_json.get("score", 60)),
            summary=result_json.get("summary", ""),
            findings=findings,
            key_insight=result_json.get("key_insight", ""),
        )
        logger.info(f"[{role.value}] 诊断完成，得分={diagnosis.score}, 发现数={len(findings)}")
        return diagnosis

    except Exception as e:
        logger.error(f"[{role.value}] 诊断失败: {e}")
        # 返回一个降级诊断
        return ExpertDiagnosis(
            role=role,
            display_name=display_name,
            score=50,
            summary=f"{display_name}诊断过程中遇到异常，无法完成完整分析。",
            findings=[],
            key_insight="",
        )
