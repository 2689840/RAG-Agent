"""ReAct 循环：工具调用 + 推理"""

import json
from agent.client import chat
from agent.tools import TOOL_DEFINITIONS, execute_tool
from config import MAX_REACT_STEPS, MAX_HISTORY

SYSTEM_PROMPT = """你是一个 RAG 问答助手。你可以使用工具来回答用户的问题。

工具使用策略：
1. 优先使用 knowledge_search 检索本地知识库
2. 如果知识库信息不足，使用 web_search 从互联网补充
3. 如果涉及数学计算，使用 calculator
4. 回答时标注信息来源（如 [知识库] 或 [网络搜索]）
5. 如果所有工具都无法找到相关信息，如实告知用户"""


def run(question: str, history: list[dict] | None = None) -> dict:
    """
    执行 ReAct 循环，返回最终结果。

    Returns:
        {
            "answer": str,           # 最终回答
            "steps": [               # 工具调用记录
                {"tool": str, "input": dict, "output": str},
                ...
            ]
        }
    """
    if history is None:
        history = []

    messages = []
    for msg in history[-MAX_HISTORY:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    steps = []

    for _ in range(MAX_REACT_STEPS):
        response = chat(
            messages=messages,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
        )

        if response.stop_reason == "end_turn":
            answer = ""
            for block in response.content:
                if block.type == "text":
                    answer += block.text
            return {"answer": answer, "steps": steps}

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    output = execute_tool(block.name, block.input)
                    steps.append({
                        "tool": block.name,
                        "input": block.input,
                        "output": output,
                    })
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    })

            messages.append({"role": "user", "content": tool_results})

    answer = ""
    for block in response.content:
        if block.type == "text":
            answer += block.text
    return {"answer": answer or "达到最大推理步数，未能得出结论。", "steps": steps}
