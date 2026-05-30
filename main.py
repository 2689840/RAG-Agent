"""终端问答入口（ReAct Agent 模式）"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
logging.disable(logging.CRITICAL)

import jieba
jieba.setLogLevel(logging.CRITICAL)


def main():
    print("loading...", end="", flush=True)

    with open(os.devnull, "w") as devnull:
        old_stderr = sys.stderr
        sys.stderr = devnull
        from rag.store import get_embedding_model
        get_embedding_model()
        sys.stderr = old_stderr

    logging.disable(logging.NOTSET)

    from agent.react import run

    print("\r" + "=" * 40)
    print("  RAG Agent 问答系统（输入 q 退出）")
    print("=" * 40)

    history = []

    while True:
        question = input("\n你: ").strip()
        if not question:
            continue
        if question.lower() in ("q", "quit", "exit"):
            print("再见！")
            break

        result = run(question, history)

        if result["steps"]:
            print(f"\n[Agent 调用了 {len(result['steps'])} 个工具]")
            for s in result["steps"]:
                print(f"  - {s['tool']}({s['input']})")

        print(f"\n助手: {result['answer']}")

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result["answer"]})


if __name__ == "__main__":
    main()
