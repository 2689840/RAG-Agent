from rag.store import vector_search
from rag.bm25 import bm25_search

query = "什么是transformer"

print("=== 向量检索结果 ===")
for i, doc in enumerate(vector_search(query, top_k=5)):
    print(f"\n第{i+1}条 (来源: {doc['source']}, 分数: {doc['score']:.4f})")
    print(doc["content"][:100])

print("\n\n=== BM25检索结果 ===")
for i, doc in enumerate(bm25_search(query, top_k=5)):
    print(f"\n第{i+1}条 (来源: {doc['source']}, 分数: {doc['score']:.4f})")
    print(doc["content"][:100])
