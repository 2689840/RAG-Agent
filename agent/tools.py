"""工具定义与执行"""

import ast
import json
from ddgs import DDGS
from rag.chain import hybrid_search, format_context


TOOL_DEFINITIONS = [
    {
        "name": "knowledge_search",
        "description": "从本地知识库中检索相关文档。知识库包含 RAG 技术、Python 常用库、Transformer 架构等内容。应该优先使用此工具。",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索查询词",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_search",
        "description": "从互联网搜索信息。当知识库中没有相关内容，或需要最新信息时使用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "calculator",
        "description": "计算数学表达式。支持加减乘除、幂运算等。",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学表达式，如 '2 + 3 * 4' 或 '2 ** 10'",
                }
            },
            "required": ["expression"],
        },
    },
]


def execute_tool(name: str, tool_input: dict) -> str:
    if name == "knowledge_search":
        return _knowledge_search(tool_input["query"])
    elif name == "web_search":
        return _web_search(tool_input["query"])
    elif name == "calculator":
        return _calculator(tool_input["expression"])
    return f"未知工具: {name}"


def _knowledge_search(query: str) -> str:
    docs = hybrid_search(query)
    if not docs:
        return "知识库中未找到相关内容。"
    return format_context(docs)


def _web_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "未找到相关搜索结果。"
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"[{i}] {r['title']}\n{r['body']}\n来源: {r['href']}")
        return "\n\n".join(lines)
    except Exception as e:
        return f"搜索失败: {e}"


def _calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(
                node,
                (
                    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
                    ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd,
                ),
            ):
                return f"不支持的表达式: {expression}"
        result = eval(compile(tree, "<calc>", "eval"))
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"
