"""
CV Doctor — 简历优化顾问

FastAPI 应用入口
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from .api.routes import router as api_router
from .config import settings

# 日志配置
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info(f"🚀 {settings.app_name} 启动中...")
    logger.info(f"   LLM Model: {settings.llm_model}")
    logger.info(f"   API Base:  {settings.openai_base_url}")
    
    # 预热：初始化 LLM 连接
    try:
        from .services.llm import get_llm_service
        llm = get_llm_service()
        logger.info("   ✅ LLM 服务就绪")
    except Exception as e:
        logger.warning(f"   ⚠️ LLM 服务预热失败（首次调用时将自动重试）: {e}")
    
    yield
    logger.info("👋 CV Doctor 关闭")


app = FastAPI(
    title=settings.app_name,
    description="基于 AI 多角色辩论架构的智能简历诊断与优化平台",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 配置（前端开发用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(api_router)


@app.get("/")
async def root():
    return {
        "name": settings.app_name,
        "version": "1.0.0",
        "docs": "/docs",
        "api": "/api/v1/diagnose/text",
        "frontend": "/static/index.html",  # 如果挂载了静态文件
    }
