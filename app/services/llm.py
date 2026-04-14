"""
CV Doctor — LLM 调用封装

统一封装 OpenAI 兼容接口的调用，支持流式和非流式模式。
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from openai import OpenAI

from .config import settings

logger = logging.getLogger(__name__)


class LLMService:
    """LLM 调用服务"""

    def __init__(self):
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout=120,
        )
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: type | None = None,  # dict / 指定类型
    ) -> str:
        """非流式对话，返回完整文本"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature or self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }

        if response_format is not None:
            kwargs["response_format"] = {"type": "json_object"}

        start = time.time()
        try:
            resp = self.client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            elapsed = time.time() - start
            logger.info(f"LLM调用完成: {elapsed:.1f}s, {len(content)}字")
            return content
        except Exception as e:
            elapsed = time.time() - start
            logger.error(f"LLM调用失败 ({elapsed:.1f}s): {e}")
            raise

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        **kwargs: Any,
    ) -> dict:
        """非流式对话，返回解析后的 JSON"""
        raw = self.chat(system_prompt, user_prompt, **kwargs)
        try:
            # 清理可能包裹在 markdown 代码块中的 JSON
            text = raw.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:-1] if lines[-1].strip() in ("```", "") else lines[1:])
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON解析失败，尝试修复: {e}")
            # 尝试提取 {...} 部分
            start_idx = raw.find("{")
            end_idx = raw.rfind("}") + 1
            if start_idx >= 0 and end_idx > start_idx:
                return json.loads(raw[start_idx:end_idx])
            raise ValueError(f"LLM返回的不是有效JSON:\n{raw[:500]}")

    def chat_streaming(self, system_prompt: str, user_prompt: str):
        """流式对话，生成器逐块产出文本"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content


# 全局单例
_llm_service: LLMService | None = None


def get_llm_service() -> LLMService:
    """获取 LLM 服务单例"""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service
