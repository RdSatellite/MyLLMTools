# MyLLMTools

自用 agent sdk

## 主要模块

| 包 | 作用 |
| --- | --- |
| `sgllm.llm` | LLM 模型和通信 |
| `sgllm.message` | 消息模型 |
| `sgllm.agent` | Agent 相关支持 |
| `sgllm.embed` | 嵌入 |
| `sgllm.store` | 存储 / 持久化 |

- `llm` 模块内置 deepseek 实现，`embed` 模块内置 dashscope 和 openai 实现，`store` 模块内置 milvus-lite 和 lancedb 实现。

## 本地安装

要求 Python 3.12+

```bash
git clone https://github.com/RdSatellite/MyLLMTools.git
cd MyLLMTools

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -e .
```

安装开发依赖（含 pytest）：

```bash
pip install -e ".[dev]"
```

运行测试：

```bash
python -m pytest
```
