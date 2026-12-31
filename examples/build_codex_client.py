# build_codex_client.py 验证 CodexLLM 的最简示例
#
# 运行：python examples/build_codex_client.py
# 需要本机已正确配置 Codex（openai-codex SDK 可直接启动 codex runtime）。

import time

from pydantic import BaseModel

from sgllm.llm.provider.codex import CodexLLM
from sgllm.message import UserMessage


class Answer(BaseModel):
    summary: str
    score: int


def main() -> None:
    llm = CodexLLM()

    start = time.perf_counter()
    reply = llm.send({
        "messages": [
            UserMessage("Hi codex! Nice to meet you via openai official codex sdk. How do you do? ^^"),
        ]
    })
    print(f"[send] {time.perf_counter() - start:.2f}s")
    print(reply)

    start = time.perf_counter()
    answer = llm.send_structured({
        "messages": [
            UserMessage(
                "Summarize this sentence in one line and rate its clarity out of 10: "
                "Good code is easy to read and hard to misuse."
            ),
        ],
        "schema": Answer,
    })
    print(f"\n[send_structured] {time.perf_counter() - start:.2f}s")
    print(answer)


if __name__ == "__main__":
    main()
