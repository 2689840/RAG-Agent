"""全局配置"""

import os

# Claude API（Anthropic SDK）
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024

# Embedding 模型（首次运行会自动下载 ~100MB）
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

# ChromaDB 向量库存储目录
CHROMA_DIR = "./chroma_data"

# 文档分块参数
CHUNK_SIZE = 500          # 每块最大字符数
CHUNK_OVERLAP = 50        # 块之间重叠字符数

# 检索参数
TOP_K = 5                 # 向量检索返回数量
BM25_TOP_K = 5            # BM25 检索返回数量
FINAL_TOP_K = 5           # 混合检索最终取 top-n

# BM25 索引持久化路径
BM25_INDEX_PATH = "./bm25_index.pkl"

# 多轮对话
MAX_HISTORY = 5           # 最多保留最近 5 轮对话

# ReAct Agent
MAX_REACT_STEPS = 5       # ReAct 循环最大步数
