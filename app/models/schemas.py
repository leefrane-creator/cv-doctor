"""
CV Doctor — 数据模型定义

所有输入/输出/中间状态的数据结构
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ============================================================
# 枚举类型
# ============================================================

class ExpertRole(str, Enum):
    """五位专家角色"""
    HR_SCREENER = "hr_screener"
    HIRING_MANAGER = "hiring_manager"
    CAREER_COACH = "career_coach"
    INDUSTRY_MENTOR = "industry_mentor"
    ATS_SIMULATOR = "ats_simulator"


class Priority(str, Enum):
    """优化建议优先级"""
    P0 = "P0"  # 必须修复 — 影响面试机会
    P1 = "P1"  # 建议修复 — 明显加分
    P2 = "P2"  # 可选优化 — 锦上添花


class Dimension(str, Enum):
    """评分维度"""
    COMPLETENESS = "completeness"      # 完整性
    RELEVANCE = "relevance"            # 相关性
    IMPACT = "impact"                  # 成果量化
    CLARITY = "clarity"                # 表达清晰度
    FORMATTING = "formatting"          # 格式规范
    GROWTH_NARRATIVE = "growth_narrative"  # 成长叙事


class Grade(str, Enum):
    """综合评级"""
    A_PLUS = "A+"
    A = "A"
    A_MINUS = "A-"
    B_PLUS = "B+"
    B = "B"
    B_MINUS = "B-"
    C_PLUS = "C+"
    C = "C"
    D = "D"
    F = "F"


# ============================================================
# 输入模型
# ============================================================

class ResumeInput(BaseModel):
    """简历输入（支持纯文本或结构化字段）"""
    raw_text: str = Field(..., description="简历原始文本")
    file_format: str = Field(default="text", description="格式: text / pdf / docx")
    target_job_title: Optional[str] = Field(None, description="目标职位名称")


class JDInput(BaseModel):
    """职位描述输入（可选）"""
    raw_text: Optional[str] = Field(None, description="JD原始文本")
    job_title: Optional[str] = Field(None, description="职位名称")
    company: Optional[str] = Field(None, description="公司名称")
    required_skills: list[str] = Field(default_factory=list, description="硬技能要求")
    preferred_experience: Optional[str] = Field(None, description="经验要求")


class DiagnosisRequest(BaseModel):
    """诊断请求"""
    resume: ResumeInput
    jd: Optional[JDInput] = None
    deep_mode: bool = Field(default=True, description="深度模式：启用完整辩论流程")
    language: str = Field(default="zh", description="输出语言: zh / en")


# ============================================================
# Layer 1: 解析结果
# ============================================================

class ParsedExperience(BaseModel):
    """解析出的工作经历"""
    company: str
    role: str
    period: str
    descriptions: list[str]
    highlights: list[str] = Field(default_factory=list)


class ParsedEducation(BaseModel):
    """解析出的教育背景"""
    school: str
    degree: str
    major: str
    period: str


class ParsedResume(BaseModel):
    """解析后的结构化简历"""
    name: Optional[str] = None
    contact: dict = Field(default_factory=dict)
    summary: Optional[str] = None
    experiences: list[ParsedExperience] = Field(default_factory=list)
    education: list[ParsedEducation] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    raw_sections: dict = Field(default_factory=dict)  # 未被结构化的原始段落


# ============================================================
# Layer 3: 预评分
# ============================================================

class DimensionScore(BaseModel):
    """单维度评分"""
    dimension: Dimension
    score: int = Field(ge=0, le=100, description="0-100分")
    reasoning: str


class PreScoreResult(BaseModel):
    """预评分结果"""
    dimension_scores: list[DimensionScore]
    overall_score: int
    quick_verdict: str
    top_issues: list[str] = Field(max_length=5)


# ============================================================
# Layer 4: 专家诊断
# ============================================================

class Finding(BaseModel):
    """单条发现/问题"""
    id: str
    category: str           # 问题分类
    severity: str           # critical / major / minor / suggestion
    title: str              # 问题标题
    description: str        # 详细描述
    location: Optional[str] = None  # 简历中的位置引用
    original_text: Optional[str] = None  # 原文引用
    suggested_fix: Optional[str] = None   # 建议修改
    confidence: float = Field(ge=0.0, le=1.0)


class ExpertDiagnosis(BaseModel):
    """单个专家的诊断报告"""
    role: ExpertRole
    display_name: str       # 中文显示名
    score: int = Field(ge=0, le=100)
    summary: str            # 该专家的总体判断（1-3句话）
    findings: list[Finding]
    key_insight: str        # 最有价值的洞察（一句话）


# ============================================================
# Layer 5: 辩论记录
# ============================================================

class DebatePosition(BaseModel):
    """辩论立场"""
    role: ExpertRole
    stance: str             # 支持 / 反对 / 中立修正
    argument: str           # 论点内容
    evidence_refs: list[str] = Field(default_factory=list)


class DebateRound(BaseModel):
    """一轮辩论"""
    round_id: int
    topic: str              # 辩题
    trigger_finding_id: str  # 触发该辩题的finding ID
    positions: list[DebatePosition]
    resolution: str         # 辩论结论/共识
    consensus_level: str    # strong_consensus / weak_consensus / no_consensus


class DebateRecord(BaseModel):
    """完整辩论记录"""
    rounds: list[DebateRound]
    total_rounds: int
    key_disagreements_resolved: int  # 解决了多少分歧
    new_findings_emerged: int         # 辩论中产生的新发现数


# ============================================================
# Layer 6: 裁判裁决 & 最终输出
# ============================================================

class OptimizationSuggestion(BaseModel):
    """优化建议（最终输出的可操作建议）"""
    id: str
    priority: Priority
    category: str
    title: str
    original_text: Optional[str] = None
    improved_text: Optional[str] = None
    rationale: str            # 为什么这样改（包含辩论来源）
    affected_experts: list[ExpertRole] = Field(default_factory=list)
    effort_estimate: str      # easy / medium / hard


class FinalVerdict(BaseModel):
    """最终裁决"""
    grade: Grade
    overall_score: int
    ats_pass_rate: str
    verdict_summary: str      # 3-5句话的总体评价
    strengths: list[str]      # 核心优势（3-5条）
    weaknesses: list[str]     # 关键短板（3-5条）
    must_fix_before_apply: list[str]  # 投递前必须修复的问题


class DiagnosisReport(BaseModel):
    """完整诊断报告（最终API输出）"""
    request_id: str
    resume_summary: str       # 简历概要
    pre_score: PreScoreResult
    expert_diagnoses: list[ExpertDiagnosis]
    debate_record: Optional[DebateRecord] = None
    final_verdict: FinalVerdict
    suggestions: list[OptimizationSuggestion]
    optimized_resume_preview: Optional[str] = None  # 优化后的简历预览
    processing_time_seconds: float = 0.0
