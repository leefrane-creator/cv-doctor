"""
CV Doctor — 配置管理
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用配置"""

    # === LLM 配置 ===
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.3
    llm_max_tokens: int = 4096

    # === 应用配置 ===
    app_name: str = "CV Doctor - 简历优化顾问"
    debug: bool = True

    # === 辩论配置 ===
    debate_max_rounds: int = 5        # 最多辩论轮数
    debate_min_disagreement: float = 0.3  # 触发辩论的最小分歧阈值（分数差异）
    expert_timeout_seconds: int = 120   # 单个专家分析超时时间

    # === 文件上传 ===
    max_resume_size_mb: int = 5
    upload_dir: str = "uploads"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """获取配置单例（支持从环境变量覆盖）"""
    return Settings()


settings = get_settings()
