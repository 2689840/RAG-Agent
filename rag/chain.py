"""混合检索 + RRF 融合"""

from rag.store import vector_search
from rag.bm25 import bm25_search
from config import FINAL_TOP_K


def hybrid_search(query: str, top_k: int = FINAL_TOP_K) -> list[dict]:
    """混合检索：向量 + BM25，用 RRF 融合排序"""
    vec_results = vector_search(query, top_k=top_k * 2)
    bm25_results = bm25_search(query, top_k=top_k * 2)

    k = 60
    rrf_scores = {}
    rrf_docs = {}

    for rank, doc in enumerate(vec_results):
        key = doc["content"][:100]
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
        if key not in rrf_docs:
            rrf_docs[key] = doc

    for rank, doc in enumerate(bm25_results):
        key = doc["content"][:100]
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
        if key not in rrf_docs:
            rrf_docs[key] = doc

    results = []
    for key, doc in rrf_docs.items():
        doc["score"] = rrf_scores[key]
        results.append(doc)

    results.sort(key=lambda d: d["score"], reverse=True)
    return results[:top_k]


def format_context(docs: list[dict]) -> str:
    """格式化检索结果为上下文文本"""
    context = ""
    for i, doc in enumerate(docs, 1):
        context += f"[{i}] (来源: {doc['source']})\n{doc['content']}\n\n"
    return context
