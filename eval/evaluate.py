"""检索评估脚本：对比 向量检索 vs BM25 vs 混合检索"""

import os
import sys
import json
import warnings

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
logging.disable(logging.CRITICAL)
import jieba
jieba.setLogLevel(logging.CRITICAL)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.store import vector_search
from rag.bm25 import bm25_search
from rag.chain import hybrid_search
from config import FINAL_TOP_K

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(EVAL_DIR, "dataset.json")
REPORT_PATH = os.path.join(EVAL_DIR, "report.json")


def load_dataset() -> list[dict]:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_retriever(name: str, search_fn, dataset: list[dict], top_k: int) -> dict:
    """评估单个检索器"""
    hit_count = 0
    mrr_sum = 0.0
    precision_sum = 0.0
    recall_sum = 0.0

    details = []

    for item in dataset:
        query = item["question"]
        relevant = set(item["relevant_sources"])

        results = search_fn(query, top_k=top_k)
        retrieved_sources = [r["source"] for r in results]

        hit = False
        first_rank = None
        found_sources = set()

        for rank, source in enumerate(retrieved_sources, 1):
            if source in relevant:
                if not hit:
                    hit = True
                    first_rank = rank
                found_sources.add(source)

        if hit:
            hit_count += 1
            mrr_sum += 1.0 / first_rank

        p = len(found_sources) / top_k if top_k > 0 else 0
        r = len(found_sources) / len(relevant) if relevant else 0
        precision_sum += p
        recall_sum += r

        details.append({
            "question": query,
            "hit": hit,
            "first_rank": first_rank,
            "precision": round(p, 3),
            "recall": round(r, 3),
            "retrieved": retrieved_sources,
        })

    n = len(dataset)
    return {
        "retriever": name,
        "total_queries": n,
        "top_k": top_k,
        "hit_rate": round(hit_count / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "avg_precision": round(precision_sum / n, 4),
        "avg_recall": round(recall_sum / n, 4),
        "details": details,
    }


def print_report(reports: list[dict]):
    print("\n" + "=" * 70)
    print("  检索评估报告")
    print("=" * 70)

    header = f"{'检索器':<15} {'Hit Rate':>10} {'MRR':>10} {'Precision':>12} {'Recall':>10}"
    print(header)
    print("-" * 70)

    for r in reports:
        row = f"{r['retriever']:<15} {r['hit_rate']:>10.4f} {r['mrr']:>10.4f} {r['avg_precision']:>12.4f} {r['avg_recall']:>10.4f}"
        print(row)

    print("-" * 70)
    print(f"评估问题数: {reports[0]['total_queries']}  |  Top-K: {reports[0]['top_k']}")
    print("=" * 70)


def main():
    logging.disable(logging.NOTSET)
    print("加载评估数据集...")
    dataset = load_dataset()
    print(f"共 {len(dataset)} 个测试问题")

    top_k = FINAL_TOP_K

    print("\n评估中...")

    reports = [
        evaluate_retriever("向量检索", vector_search, dataset, top_k),
        evaluate_retriever("BM25", bm25_search, dataset, top_k),
        evaluate_retriever("混合检索(RRF)", hybrid_search, dataset, top_k),
    ]

    print_report(reports)

    report_output = []
    for r in reports:
        r_copy = {k: v for k, v in r.items() if k != "details"}
        report_output.append(r_copy)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_output, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存至: {REPORT_PATH}")


if __name__ == "__main__":
    main()
