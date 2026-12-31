"""
CodexLLM 真实环境冒烟测试（需要本机已登录 Codex 且能访问模型后端）。

默认跳过，仅在设置环境变量后运行：
    SGLLM_CODEX_LIVE=1 python -m pytest tests/llm/test_codex_live.py -q
"""

import os

import pytest
from pydantic import BaseModel

from sgllm.llm.provider.codex import CodexLLM
from sgllm.message import UserMessage

pytestmark = pytest.mark.skipif(
    os.getenv("SGLLM_CODEX_LIVE") != "1",
    reason="set SGLLM_CODEX_LIVE=1 to run live Codex tests",
)


class Answer(BaseModel):
    summary: str
    score: int


def test_live_send():
    llm = CodexLLM()

    reply = llm.send({"messages": [UserMessage("Introduce yourself.")]})

    assert isinstance(reply, str)
    assert reply.strip() != ""


def test_live_send_structured():
    llm = CodexLLM()

    answer = llm.send_structured({
        "messages": [UserMessage("Rate this repo out of 10 and summarize it.")],
        "schema": Answer,
    })

    assert isinstance(answer, Answer)
