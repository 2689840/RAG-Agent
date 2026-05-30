"""BM25 关键词检索"""
import os
import pickle
import jieba
from rank_bm25 import BM25Okapi
from config import BM25_INDEX_PATH, BM25_TOP_K


_bm25_index = None
_bm25_chunks = None


def _tokenize(text: str) -> list[str]:
    """中文分词（jieba）"""
    return list(jieba.cut(text))


def build_index(chunks: list[dict]):
    """构建 BM25 索引并持久化"""
    print("构建 BM25 索引...")
    tokenized = [_tokenize(c["content"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)

    data = {"bm25": bm25, "chunks": chunks}
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(data, f)
    print(f"BM25 索引构建完成，共 {len(chunks)} 块")


def _load_index():
    """加载持久化的 BM25 索引"""
    global _bm25_index, _bm25_chunks
    if _bm25_index is not None:
        return

    if not os.path.exists(BM25_INDEX_PATH):
        raise FileNotFoundError(
            f"BM25 索引不存在: {BM25_INDEX_PATH}\n请先运行 python ingest.py 入库"
        )

    with open(BM25_INDEX_PATH, "rb") as f:
        data = pickle.load(f)
    _bm25_index = data["bm25"]
    _bm25_chunks = data["chunks"]


def bm25_search(query: str, top_k: int = BM25_TOP_K) -> list[dict]:
    """BM25 关键词检索"""
    _load_index()

    tokenized_query = _tokenize(query)
    scores = _bm25_index.get_scores(tokenized_query)

    # 取 top-k
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    docs = []
    for idx in top_indices:
        if scores[idx] > 0:
            docs.append({
                "content": _bm25_chunks[idx]["content"],
                "source": _bm25_chunks[idx]["source"],
                "score": float(scores[idx]),
            })
    return docs
