# RAG Agent 智能问答系统

基于 Anthropic Claude API 的 RAG 问答系统，支持 ReAct Agent 自主工具调用与混合检索。

## 系统架构

```
用户提问 → ReAct Agent → 选择工具 → 执行 → 循环直到得出答案
                ↓
        ┌───────────────┐
        │ knowledge_search │  本地知识库混合检索（向量 + BM25 + RRF）
        │ web_search       │  DuckDuckGo 网络搜索
        │ calculator       │  数学表达式计算
        └───────────────┘
```

## 核心特性

- **Claude API 直接集成** — 基于 Anthropic SDK，非 LangChain 封装
- **ReAct Agent** — 工具调用 + 推理循环，Agent 自主决定调用哪个工具
- **混合检索** — 向量检索（ChromaDB）+ BM25 关键词检索 + RRF 融合排序
- **SSE 流式响应** — 实时推送 Agent 思考过程和工具调用
- **检索评估体系** — 离线评估 Hit Rate / MRR / Precision / Recall，对比三种检索策略
- **Docker 一键部署**

## 项目结构

```
local-rag/
├── api.py                # FastAPI 接口（REST + SSE 流式）
├── main.py               # 终端交互入口
├── config.py             # 全局配置
├── ingest.py             # 文档入库脚本
├── agent/                # ReAct Agent 模块
│   ├── client.py         # Anthropic SDK 封装
│   ├── tools.py          # 工具定义与执行
│   └── react.py          # ReAct 循环核心逻辑
├── rag/                  # 检索模块
│   ├── chain.py          # 混合检索 + RRF 融合
│   ├── store.py          # ChromaDB 向量库
│   ├── loader.py         # 文档加载 + 递归分块
│   └── bm25.py           # BM25 关键词检索
├── eval/                 # 检索评估
│   ├── dataset.json      # 测试集（20 个问题）
│   └── evaluate.py       # 评估脚本
├── Dockerfile
└── docker-compose.yml
```

## 快速开始

### 1. 安装依赖

```bash
cd local-rag
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 Anthropic API Key
```

### 3. 文档入库

将文档放入 `docs/` 目录，然后运行：

```bash
python ingest.py
```

### 4. 启动

**终端模式：**
```bash
python main.py
```

**API 模式：**
```bash
python api.py
```

### 5. Docker 部署

```bash
docker compose up --build
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/chat` | Agent 问答（返回完整结果） |
| POST | `/chat/stream` | SSE 流式问答（实时推送工具调用过程） |
| GET | `/health` | 健康检查 |

**请求示例：**

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "什么是RAG？"}'
```

## 检索评估

```bash
python eval/evaluate.py
```

对比三种检索策略的评估结果：

| 检索器 | Hit Rate | MRR | Precision | Recall |
|--------|----------|-----|-----------|--------|
| 向量检索 | 1.0 | 0.975 | 0.53 | 0.53 |
| BM25 | 1.0 | 0.975 | 0.62 | 0.62 |
| 混合检索(RRF) | 1.0 | **1.0** | 0.58 | 0.58 |

混合检索的 MRR 达到 1.0，表示每次检索第一个结果就命中了相关文档。

## 技术栈

- Python / FastAPI / Uvicorn
- Anthropic Claude API（SDK 直接调用）
- ChromaDB（向量数据库）
- Sentence-Transformers（BAAI/bge-small-zh-v1.5）
- BM25（rank-bm25 + jieba 中文分词）
- Docker
