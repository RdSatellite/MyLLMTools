# MyLLMTools

个人 LLM 工具库，以本地 Python 包 `sgllm` 提供。

## 模块

| 包 | 作用 |
| --- | --- |
| `sgllm.llm` | LLM 模型和通信，提供 DeepSeek 实现 |
| `sgllm.message` | 消息模型 |
| `sgllm.agent` | Agent 相关支持 |
| `sgllm.embed` | 嵌入，内置 DashScope / OpenAI 实现 |
| `sgllm.store` | 存储，内置 LanceDB 和 MilvusLite 实现 |

## 本地安装

要求 Python 3.12+。

```bash
git clone <repo-url> MyLLMTools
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
