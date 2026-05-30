"""文档加载 + 递归字符分块"""
import os
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from config import CHUNK_SIZE, CHUNK_OVERLAP


# 递归分块的分隔符优先级：优先按大结构切，切不动再按小结构切
SEPARATORS = [
    "\n\n\n",     # 多空行（章节分隔）
    "\n\n",       # 双换行（段落分隔）
    "\n",         # 单换行
    "。",         # 中文句号
    "！",
    "？",
    ".",          # 英文句号
    "!",
    "?",
    "；",         # 分号
    ";",
    "，",         # 逗号
    ",",
    " ",          # 空格
    "",           # 最后逐字符切
]


def load_file(filepath: str) -> str:
    """读取单个文件，返回纯文本"""
    ext = os.path.splitext(filepath)[1].lower()
    try:
        if ext == ".pdf":
            doc = fitz.open(filepath)
            return "\n".join(page.get_text() for page in doc)
        elif ext in (".docx", ".doc"):
            doc = DocxDocument(filepath)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        elif ext in (".md", ".txt", ".rst", ".csv"):
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()
    except Exception as e:
        print(f"  [警告] 无法读取 {filepath}: {e}")
    return ""


def _recursive_split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """递归字符分块核心逻辑"""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        # 没有分隔符了，硬切
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    rest_seps = separators[1:]

    if sep == "":
        # 逐字符切
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)

    chunks = []
    current = ""

    for part in parts:
        # 如果当前块加上新部分不超限，合并
        candidate = current + sep + part if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            # 当前块已满，保存
            if current:
                chunks.append(current)
            # 新部分本身超限？递归用更细的分隔符继续切
            if len(part) > chunk_size:
                sub_chunks = _recursive_split(part, rest_seps, chunk_size)
                chunks.extend(sub_chunks)
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current)

    return chunks


def chunk_text(text: str, source: str,
               chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """对文本做递归分块，返回带元数据的块列表"""
    raw_chunks = _recursive_split(text, SEPARATORS, chunk_size)

    # 加重叠：把前一块的尾部拼到下一块的头部
    chunks = []
    for i, chunk in enumerate(raw_chunks):
        if not chunk.strip():
            continue
        if i > 0 and overlap > 0:
            prev_tail = raw_chunks[i - 1][-overlap:]
            chunk = prev_tail + chunk
        chunks.append({
            "content": chunk.strip(),
            "source": source,
            "chunk_index": i,
        })

    return chunks


def load_directory(doc_dir: str) -> list[dict]:
    """加载整个目录的文档并分块"""
    all_chunks = []
    for root, _, files in os.walk(doc_dir):
        for fname in sorted(files):
            filepath = os.path.join(root, fname)
            text = load_file(filepath)
            if text:
                file_chunks = chunk_text(text, fname)
                all_chunks.extend(file_chunks)
                print(f"  {fname}: {len(file_chunks)} 块")
    return all_chunks
