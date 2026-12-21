"""DeepSeek 客户端封装（OpenAI 兼容接口）。

用法：
    from rag.llm import chat, chat_stream
    print(chat("用一句话介绍你自己"))
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Iterator

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI

# 从本文件所在位置向上找 .env，避免工作目录不对时读不到
_dotenv_path = find_dotenv(usecwd=False)
if _dotenv_path:
    load_dotenv(_dotenv_path)
else:
    load_dotenv()

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

PLACEHOLDER = "sk-替换"


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    """全局单例，复用连接池。"""
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key or api_key.startswith(PLACEHOLDER):
        raise RuntimeError(
            "未配置 DEEPSEEK_API_KEY：请打开项目根目录的 .env，把 "
            "DEEPSEEK_API_KEY=sk-替换成你的真实Key 换成真实 Key（以 sk- 开头）"
        )
    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
        timeout=60.0,
        max_retries=2,
    )


def _build_messages(prompt: str, system: str | None) -> list[dict]:
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


def chat(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int | None = None,
) -> str:
    """一次性返回完整回答。"""
    resp = get_client().chat.completions.create(
        model=model or os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
        messages=_build_messages(prompt, system),
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def chat_stream(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
) -> Iterator[str]:
    """流式逐段产出文本，适合命令行或 Web 端打字机效果。"""
    stream = get_client().chat.completions.create(
        model=model or os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
        messages=_build_messages(prompt, system),
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


if __name__ == "__main__":
    print(chat("用一句话介绍你自己"))
