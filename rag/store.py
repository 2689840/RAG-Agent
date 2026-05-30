"""ChromaDB 向量库封装"""
import chromadb
from sentence_transformers import SentenceTransformer
from config import CHROMA_DIR, EMBEDDING_MODEL, TOP_K

_model = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print("加载 Embedding 模型...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name="docs",
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(chunks: list[dict]):
    """文档入库：embedding + 写入 ChromaDB"""
    model = get_embedding_model()
    collection = get_collection()

    texts = [c["content"] for c in chunks]
    metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]
    ids = [f"chunk_{i}" for i in range(len(texts))]

    # 分批 embedding，避免一次性占满内存
    batch_size = 64
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        embs = model.encode(batch, show_progress_bar=False).tolist()
        all_embeddings.extend(embs)
        print(f"  Embedding: {min(i + batch_size, len(texts))}/{len(texts)}")

    collection.add(
        ids=ids,
        embeddings=all_embeddings,
        documents=texts,
        metadatas=metadatas,
    )
    print(f"向量库入库完成，共 {len(texts)} 块")


def vector_search(query: str, top_k: int = TOP_K) -> list[dict]:
    """向量相似度检索"""
    model = get_embedding_model()
    collection = get_collection()

    query_emb = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_emb, n_results=top_k)

    docs = []
    for i in range(len(results["documents"][0])):
        docs.append({
            "content": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "score": 1 - results["distances"][0][i],  # cosine similarity
        })
    return docs


def clear_store():
    """清空向量库（重新入库前调用）"""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection("docs")
        print("已清空向量库")
    except Exception:
        pass
