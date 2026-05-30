"""文档入库脚本 —— 使用前运行一次"""
import os
import sys
from config import CHUNK_SIZE, CHUNK_OVERLAP
from rag.loader import load_directory
from rag.store import add_documents, clear_store
from rag.bm25 import build_index

DOC_DIR = "./docs"


def main():
    print("=" * 40)
    print("  本地 RAG - 文档入库")
    print("=" * 40)

    if not os.path.exists(DOC_DIR):
        os.makedirs(DOC_DIR)
        print(f"\n已创建 {DOC_DIR} 目录，请将文档放入后重新运行。")
        sys.exit(0)

    files = [f for f in os.listdir(DOC_DIR) if not f.startswith(".")]
    if not files:
        print(f"\n{DOC_DIR} 目录为空，请放入文档后重新运行。")
        print("支持格式: PDF, Word(.docx), Markdown(.md), TXT, CSV")
        sys.exit(0)

    print(f"\n找到 {len(files)} 个文件:")
    for f in files:
        print(f"  - {f}")

    # 加载并分块
    print(f"\n加载文档 (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    chunks = load_directory(DOC_DIR)
    print(f"\n共 {len(chunks)} 个文档块")

    if not chunks:
        print("未能提取有效内容，请检查文档格式。")
        sys.exit(1)

    # 清空旧数据 + 写入向量库
    print("\n写入向量库...")
    clear_store()
    add_documents(chunks)

    # 构建 BM25 索引
    print()
    build_index(chunks)

    print("\n" + "=" * 40)
    print("  入库完成！运行 python main.py 开始问答")
    print("=" * 40)


if __name__ == "__main__":
    main()
