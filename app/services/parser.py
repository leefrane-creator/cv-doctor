"""
CV Doctor — 多格式简历解析器

支持 4 种输入方式的统一解析：
1. 纯文本（粘贴）
2. PDF 文件 → 文本提取
3. Word 文件 (.docx) → 文本提取
4. 图片文件 → LLM OCR（多模态视觉识别）

所有格式最终都输出统一的纯文本 + 结构化数据。
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ============================================================
# 解析结果
# ============================================================

class ParseResult:
    """统一解析结果"""
    def __init__(self, raw_text: str, source_format: str = "text",
                 confidence: float = 1.0, metadata: dict | None = None):
        self.raw_text = raw_text.strip()
        self.source_format = source_format  # text / pdf / docx / image
        self.confidence = confidence        # 0.0-1.0 解析置信度
        self.metadata = metadata or {}       # 额外信息（页数、文件大小等）

    @property
    def is_valid(self) -> bool:
        return len(self.raw_text) >= 30  # 至少30个字符才有效

    def to_dict(self) -> dict:
        return {
            "raw_text": self.raw_text,
            "source_format": self.source_format,
            "confidence": self.confidence,
            "is_valid": self.is_valid,
            "metadata": self.metadata,
        }


# ============================================================
# 文本输入（直接返回）
# ============================================================

def parse_text(text: str) -> ParseResult:
    """解析纯文本输入"""
    return ParseResult(
        raw_text=text,
        source_format="text",
        confidence=1.0,
        metadata={"char_count": len(text)},
    )


# ============================================================
# PDF 解析
# ============================================================

def parse_pdf(file_bytes: bytes, filename: str = "") -> ParseResult:
    """
    使用 pdfplumber 提取 PDF 文本
    
    支持多页、多栏布局的简历 PDF。
    """
    try:
        import pdfplumber
    except ImportError:
        raise ImportError(
            "PDF解析需要安装 pdfplumber: pip install pdfplumber\n"
            "或使用图片上传方式（系统会自动调用LLM OCR）"
        )

    text_parts: list[str] = []
    total_pages = 0

    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            total_pages = len(pdf.pages)
            
            for i, page in enumerate(pdf.pages):
                # 提取文本（保留基本布局顺序）
                page_text = page.extract_text(
                    layout=True,          # 启用布局分析（更好处理多栏）
                    x_tolerance=3,        # 水平容差
                    y_tolerance=3,        # 垂直容差
                )
                
                if page_text and page_text.strip():
                    text_parts.append(page_text.strip())
                    
                # 如果文字提取失败，尝试提取表格（很多简历用表格排版）
                tables = page.extract_tables()
                if tables and not page_text:
                    for table in tables:
                        table_text = "\n".join([
                            " | ".join([str(cell or "") for cell in row])
                            for row in table
                            if any(cell for cell in row)
                        ])
                        if table_text.strip():
                            text_parts.append(table_text)

            full_text = "\n\n".join(text_parts)

            # 计算置信度：基于提取到的文字量
            expected_chars = len(file_bytes) // 10  # 粗略估算
            actual_chars = len(full_text)
            confidence = min(1.0, actual_chars / max(expected_chars, 100))

            logger.info(f"PDF解析完成: {filename}, {total_pages}页, {actual_chars}字, 置信度{confidence:.2f}")

            return ParseResult(
                raw_text=full_text,
                source_format="pdf",
                confidence=confidence,
                metadata={
                    "pages": total_pages,
                    "file_size_kb": round(len(file_bytes) / 1024, 1),
                    "filename": filename,
                },
            )

    except Exception as e:
        logger.error(f"PDF解析失败: {e}")
        return ParseResult(raw_text="", source_format="pdf", confidence=0.0)


# ============================================================
# Word 解析
# ============================================================

def parse_docx(file_bytes: bytes, filename: str = "") -> ParseResult:
    """
    使用 python-docx 提取 Word 文档文本
    
    保持段落结构、列表层级等格式信息。
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError(
            "Word文档解析需要安装 python-docx: pip install python-docx"
        )

    try:
        doc = Document(io.BytesIO(file_bytes))
        
        paragraphs: list[str] = []
        
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            
            # 根据样式推断结构信息
            style_name = para.style.name if para.style else ""
            
            # 标题样式 → 加标记便于后续解析
            if "Heading" in style_name or "Title" in style_name:
                paragraphs.append(f"## {text}")
            elif "List" in style_name:
                paragraphs.append(f"- {text}")
            else:
                paragraphs.append(text)

        # 也提取表格中的内容（有些简历用表格做排版）
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    paragraphs.append(" | ".join(cells))

        full_text = "\n".join(paragraphs)
        confidence = min(1.0, len(full_text) / 200)  # 简单估算

        logger.info(f"Word解析完成: {filename}, {len(paragraphs)}段, {len(full_text)}字")

        return ParseResult(
            raw_text=full_text,
            source_format="docx",
            confidence=confidence,
            metadata={
                "paragraphs": len(paragraphs),
                "file_size_kb": round(len(file_bytes) / 1024, 1),
                "filename": filename,
            },
        )

    except Exception as e:
        logger.error(f"Word解析失败: {e}")
        return ParseResult(raw_text="", source_format="docx", confidence=0.0)


# ============================================================
# 图片解析（LLM OCR / 多模态视觉）
# ============================================================

def parse_image(file_bytes: bytes, filename: str = "",
                 llm_service=None) -> ParseResult:
    """
    使用 LLM 多模态能力（Vision）进行图片OCR
    
    这是最强大的方式——能理解：
    - 扫描件/PDF截图中的文字
    - 复杂排版（双栏、表格混排）
    - 手写体或低质量图像
    - 中英文混合内容
    """
    
    if llm_service is None:
        # 延迟导入避免循环依赖
        from .llm import get_llm_service
        llm_service = get_llm_service()

    try:
        # 编码为 base64
        base64_image = base64.b64encode(file_bytes).decode("utf-8")
        
        # 检测图片类型
        file_header = file_bytes[:4]
        if file_header.startswith(b'\x89PNG'):
            mime_type = "image/png"
        elif file_header.startswith(b'\xff\xd8'):
            mime_type = "image/jpeg"
        elif file_header.startswith(b'GIF8'):
            mime_type = "image/gif"
        elif file_header.startswith(b'WEBP') or b'WEBP' in file_bytes[:12]:
            mime_type = "image/webp"
        else:
            mime_type = "image/png"  # 默认

        data_url = f"data:{mime_type};base64,{base64_image}"

        # 构建视觉 Prompt
        vision_prompt = """请仔细阅读这张简历图片，将其中**所有文字内容**完整准确地提取出来。

## 要求：
1. **逐字提取**——不要遗漏任何文字，包括联系方式、日期、项目细节
2. **保持原始结构和层次**——标题、正文、列表项要区分开
3. 如果是中英混合，保持原文语言不变
4. 对于模糊不清的内容，用 [?] 标记
5. 输出纯文本即可，不需要 markdown 格式包裹

直接输出提取的文字内容："""

        # 调用多模态 LLM
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": vision_prompt},
                ],
            }
        ]

        import time
        start = time.time()
        resp = llm_service.client.chat.completions.create(
            model=llm_service.model,
            messages=messages,
            max_tokens=4096,
            temperature=0.1,  # OCR 用低温度确保准确性
        )
        elapsed = time.time() - start
        
        extracted_text = resp.choices[0].message.content or ""
        
        # 清理可能的 markdown 包裹
        extracted_text = extracted_text.strip()
        if extracted_text.startswith("```"):
            lines = extracted_text.split("\n")
            extracted_text = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:])
            extracted_text = extracted_text.strip()

        confidence = 0.85 if len(extracted_text) > 100 else 0.6
        
        logger.info(f"图片OCR完成: {filename}, {len(extracted_text)}字, 耗时{elapsed:.1f}s")

        return ParseResult(
            raw_text=extracted_text,
            source_format="image",
            confidence=confidence,
            metadata={
                "file_size_kb": round(len(file_bytes) / 1024, 1),
                "mime_type": mime_type,
                "filename": filename,
                "ocr_time_seconds": round(elapsed, 2),
            },
        )

    except Exception as e:
        logger.error(f"图片OCR失败: {e}", exc_info=True)
        return ParseResult(raw_text="", source_format="image", confidence=0.0)


# ============================================================
# 统一入口 —— 自动检测格式并路由到对应解析器
# ============================================================

def auto_parse(file_bytes: bytes, filename: str = "", 
               fallback_to_ocr: bool = True, llm_service=None) -> ParseResult:
    """
    自动检测文件格式并选择对应的解析器
    
    Args:
        file_bytes: 文件的二进制数据
        filename: 文件名（用于扩展名判断）
        fallback_to_ocr: 当常规解析效果不好时，是否回退到LLM OCR
        llm_service: LLM服务实例（用于图片OCR和fallback模式）
    """
    ext = Path(filename).suffix.lower() if filename else ""

    # 根据扩展名或 magic number 判断格式
    if ext == ".pdf" or (len(file_bytes) > 4 and file_bytes[:4] == b'%PDF'):
        result = parse_pdf(file_bytes, filename)
        # 如果PDF文字提取效果差（<50%置信度），回退到图片OCR
        if result.confidence < 0.5 and fallback_to_ocr and llm_service is not None:
            try:
                from pdf2image import convert_from_bytes
                images = convert_from_bytes(file_bytes, first_page=1, last_page=1)
                if images:
                    img_bytes = io.BytesIO()
                    images[0].save(img_bytes, format='PNG')
                    result = parse_image(img_bytes.getvalue(), filename, llm_service)
                    result.metadata["original_format"] = "pdf"
                    result.metadata["fallback_reason"] = "low_text_extraction_confidence"
            except ImportError:
                pass
            except Exception as e2:
                logger.warning(f"PDF→图片回退失败: {e2}")
        return result

    elif ext in (".docx", ".doc") or (
        len(file_bytes) > 4 and 
        file_bytes[:4] == b'PK\x03\x04'  # ZIP/OOXML format (docx)
    ):
        return parse_docx(file_bytes, filename)

    else:
        # 默认当作图片处理
        return parse_image(file_bytes, filename, llm_service)


def get_supported_formats() -> dict[str, dict]:
    """获取支持的格式列表及说明"""
    return {
        "text": {
            "extensions": [],
            "mime_types": ["text/plain"],
            "max_size_mb": 1,
            "description": "粘贴纯文本",
            "icon": "fa-file-lines",
        },
        "pdf": {
            "extensions": [".pdf"],
            "mime_types": ["application/pdf"],
            "max_size_mb": 5,
            "description": "PDF文档（支持扫描件）",
            "icon": "fa-file-pdf",
        },
        "docx": {
            "extensions": [".docx"],
            "mime_types": ["application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
            "max_size_mb": 5,
            "description": "Word文档(.docx)",
            "icon": "fa-file-word",
        },
        "image": {
            "extensions": [".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"],
            "mime_types": ["image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"],
            "max_size_mb": 10,
            "description": "图片（截图/扫描件/照片）— AI视觉OCR",
            "icon": "fa-image",
        },
    }
