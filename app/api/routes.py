"""
CV Doctor — API 路由

支持4种输入方式：粘贴文本 / 上传Word / 上传PDF / 上传图片
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel as PydanticModel

from ..core.pipeline import get_pipeline
from ..models.schemas import DiagnosisReport
from ..services.parser import auto_parse, parse_text, get_supported_formats, ParseResult
from ..services.llm import get_llm_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["cv-doctor"])

# ============================================================
# 请求/响应模型
# ============================================================

class TextDiagnoseRequest(PydanticModel):
    """文本输入诊断请求"""
    resume_text: str
    jd_text: str | None = None
    target_job_title: str | None = None
    deep_mode: bool = True


class DiagnoseResponse(PydanticModel):
    """诊断响应包装"""
    success: bool
    data: DiagnosisReport | None = None
    error: str | None = None
    processing_time: float = 0.0


class ParseResponse(PydanticModel):
    """解析结果响应"""
    success: bool
    raw_text: str = ""
    source_format: str = ""
    confidence: float = 0.0
    is_valid: bool = False
    metadata: dict = {}
    error: str | None = None


class HealthResponse(PydanticModel):
    """健康检查"""
    status: str
    version: str
    supported_formats: dict[str, dict]


# ============================================================
# 路由端点
# ============================================================

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查 + 支持格式列表"""
    return HealthResponse(
        status="ok",
        version="1.1.0",
        supported_formats=get_supported_formats(),
    )


# ──────────────────────────────────────────────
# 方式1: 纯文本输入（粘贴）
# ──────────────────────────────────────────────
@router.post("/diagnose/text", response_model=DiagnoseResponse)
async def diagnose_from_text(req: TextDiagnoseRequest):
    """
    基于纯文本的简历诊断
    
    - resume_text: 粘贴的简历内容（至少50字）
    - jd_text: 可选的目标职位描述
    - target_job_title: 可选的目标职位名称
    - deep_mode: 是否启用完整辩论流程（默认True）
    """
    start = time.time()
    
    if not req.resume_text or len(req.resume_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="简历内容太短，请提供至少50字")

    try:
        pipeline = get_pipeline()
        report = await pipeline.diagnose(
            resume_text=req.resume_text.strip(),
            jd_text=req.jd_text,
            target_job_title=req.target_job_title,
            deep_mode=req.deep_mode,
        )
        return DiagnoseResponse(
            success=True,
            data=report,
            processing_time=round(time.time() - start, 2),
        )
    except Exception as e:
        logger.error(f"文本诊断失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# 方式2-4: 统一文件上传入口（PDF / Word / 图片）
# ──────────────────────────────────────────────
@router.post("/diagnose/file", response_model=DiagnoseResponse)
async def diagnose_from_file(
    file: UploadFile = File(..., description="简历文件（支持 PDF/DOCX/PNG/JPG/JPEG/GIF/WEBP）"),
    jd_text: str | None = Form(None),
    target_job_title: str | None = Form(None),
    deep_mode: bool = Form(True, description="是否启用辩论模式"),
):
    """
    文件上传诊断（支持多种格式）
    
    自动检测文件格式并选择最佳解析方式：
    - **PDF**: pdfplumber 提取文字 → 低质量时自动回退到 LLM OCR
    - **Word (.docx)**: python-docx 解析，保留段落和表格结构
    - **图片 (PNG/JPG/GIF/WEBP)**: LLM 多模态视觉 OCR（最强模式）
    
    最大文件限制: PDF/Word 5MB, 图片 10MB
    """
    start = time.time()

    # ── 1. 校验文件 ──
    if not file.filename:
        raise HTTPException(400, "必须提供文件名")
    
    # 读取文件内容
    try:
        file_bytes = await file.read()
    except Exception as e:
        raise HTTPException(400, f"文件读取失败: {e}")

    # 检查大小
    size_mb = len(file_bytes) / (1024 * 1024)
    ext = file.filename.split(".")[-1].lower() if "." in file.filename else ""
    
    is_image = ext in ("png", "jpg", "jpeg", "gif", "webp", "bmp")
    max_size = 10 if is_image else 5
    
    if size_mb > max_size:
        raise HTTPException(
            400,
            f"文件过大 ({size_mb:.1f}MB)，{'图片' if is_image else '文档'}上限 {max_size}MB",
        )

    if len(file_bytes) < 100:
        raise HTTPException(400, "文件内容过小或为空")

    # ── 2. 解析文件 ──
    logger.info(f"收到文件: {file.filename}, {len(file_bytes)}B, type={file.content_type}")
    
    llm_svc = get_llm_service()
    
    try:
        parse_result: ParseResult = auto_parse(
            file_bytes=file_bytes,
            filename=file.filename or "",
            fallback_to_ocr=True,
            llm_service=llm_svc,
        )
    except ImportError as e:
        raise HTTPException(
            501,
            f"缺少依赖库: {str(e)}\n"
            f"请安装对应依赖: pip install pdfplumber python-docx\n"
            f"或者使用「图片上传」+「文本粘贴」作为替代方案",
        )

    if not parse_result.is_valid:
        raise HTTPException(
            422,
            f"无法从文件中提取有效文字内容。建议:\n"
            f"- 如果是扫描件/照片，请使用图片上传格式\n"
            f"- 如果是加密PDF，请先解除密码\n"
            f"- 或者直接复制粘贴简历文字",
        )

    logger.info(f"解析成功: format={parse_result.source_format}, "
                f"chars={len(parse_result.raw_text)}, conf={parse_result.confidence:.2f}")

    # ── 3. 执行诊断 ──
    try:
        pipeline = get_pipeline()
        report = await pipeline.diagnose(
            resume_text=parse_result.raw_text,
            jd_text=jd_text,
            target_job_title=target_job_title,
            deep_mode=deep_mode,
        )
        
        return DiagnoseResponse(
            success=True,
            data=report,
            processing_time=round(time.time() - start, 2),
        )
    except Exception as e:
        logger.error(f"文件诊断失败: {e}", exc_info=True)
        raise HTTPException(500, detail=f"诊断过程出错: {str(e)}")


# ──────────────────────────────────────────────
# 辅助: 仅解析不诊断（预览用）
# ──────────────────────────────────────────────
@router.post("/parse/file", response_model=ParseResponse)
async def parse_file_only(
    file: UploadFile = File(..., description="要解析的文件"),
):
    """仅解析文件返回提取的文本，不执行诊断（前端预览用）"""
    try:
        file_bytes = await file.read()
        llm_svc = get_llm_service()
        result = auto_parse(file_bytes, file.filename or "", llm_service=llm_svc)
        
        return ParseResponse(
            success=result.is_valid,
            raw_text=result.raw_text[:5000],  # 截断防止过长
            source_format=result.source_format,
            confidence=result.confidence,
            is_valid=result.is_valid,
            metadata=result.metadata,
        )
    except ImportError as e:
        return ParseResponse(error=str(e))
    except Exception as e:
        return ParseResponse(error=str(e))


@router.get("/formats")
async def list_formats():
    """获取支持的文件格式列表"""
    return {"supported": get_supported_formats(), "total": len(get_supported_formats())}


@router.get("/experts")
async def list_experts():
    """获取专家角色列表"""
    from ..models.prompts import get_expert_display_names
    experts_info = {
        "hr_screener": {
            "display_name": "HR筛选官",
            "description": "10年+招聘经验，关注ATS友好度、格式规范、基本信息完整性",
            "focus": ["关键词命中", "格式规范", "红旗信号检测"],
        },
        "hiring_manager": {
            "display_name": "招聘经理",
            "description": "目标岗位直属上级视角，关注经验匹配度、成果量化、技术深度",
            "focus": ["经验匹配", "STAR法则", "成果量化"],
        },
        "career_coach": {
            "display_name": "职业教练",
            "description": "职业规划咨询师，关注职业叙事连贯性、个人品牌、亮点提炼",
            "focus": ["职业故事", "个人品牌", "差异化"],
        },
        "industry_mentor": {
            "display_name": "行业导师",
            "description": "领域资深从业者，关注技能时效性、行业术语、竞争力对比",
            "focus": ["技能栈评估", "行业趋势", "竞争力定位"],
        },
        "ats_simulator": {
            "display_name": "ATS模拟器",
            "description": "招聘系统解析引擎，模拟ATS行为预测通过率",
            "focus": ["解析准确率", "关键词匹配", "通过率预估"],
        },
    }
    return {"experts": experts_info, "count": len(experts_info)}
