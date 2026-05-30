"""FastAPI 包装 RAG + ReAct Agent 问答系统"""

import os
import json
import warnings

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
jieba_logger = logging.getLogger("jieba")
jieba_logger.setLevel(logging.CRITICAL)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.react import run as agent_run
from agent.client import chat as llm_chat, stream_chat
from agent.tools import TOOL_DEFINITIONS, execute_tool
from config import MAX_REACT_STEPS

# ---------- 数据模型 ----------

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    question: str
    history: list[Message] = []

class ChatResponse(BaseModel):
    answer: str
    steps: list[dict] = []

# ---------- FastAPI 应用 ----------

app = FastAPI(title="RAG Agent API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Agent 问答接口（ReAct + 工具调用）"""
    history_dicts = [msg.model_dump() for msg in req.history]
    result = agent_run(req.question, history_dicts)
    return ChatResponse(**result)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE 流式接口：实时推送 Agent 思考过程和工具调用"""
    history_dicts = [msg.model_dump() for msg in req.history]
    return StreamingResponse(
        _stream_agent(req.question, history_dicts),
        media_type="text/event-stream",
    )


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _stream_agent(question: str, history: list[dict]):
    from config import MAX_HISTORY
    from agent.react import SYSTEM_PROMPT

    messages = []
    for msg in history[-MAX_HISTORY:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    for step in range(MAX_REACT_STEPS):
        yield _sse_event("thinking", {"content": f"第 {step + 1} 步推理中..."})

        response = llm_chat(
            messages=messages,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
        )

        if response.stop_reason == "end_turn":
            answer = ""
            for block in response.content:
                if block.type == "text":
                    answer += block.text
            yield _sse_event("answer", {"content": answer})
            yield _sse_event("done", {})
            return

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []

            for block in response.content:
                if block.type == "tool_use":
                    yield _sse_event("tool_call", {
                        "tool": block.name,
                        "input": block.input,
                    })

                    output = execute_tool(block.name, block.input)

                    yield _sse_event("tool_result", {
                        "tool": block.name,
                        "result": output[:500],
                    })

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    })

            messages.append({"role": "user", "content": tool_results})

    yield _sse_event("answer", {"content": "达到最大推理步数。"})
    yield _sse_event("done", {})


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- 启动入口 ----------
if __name__ == "__main__":
    import uvicorn
    print("Starting server on http://localhost:8000 ...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
