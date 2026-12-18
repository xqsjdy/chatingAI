# 拒答评测候选只读核对脚本

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import shutil
import sys
import tempfile
import time
import gc

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import vector_store  # noqa: E402
import run_eval     # noqa: E402


def _trunc(text: str, n: int = 80) -> str:
    t = text.replace("\n", " ")
    return t if len(t) <= n else t[:n] + "…"


def main() -> None:
    corpus_dir = os.path.join(ROOT, "eval", "corpus_food_law")
    cfg_path = os.path.join(ROOT, "eval", "refusal_candidates.yaml")

    kb_dir = tempfile.mkdtemp(prefix="check_refusal_kb_")
    try:
        # 与 eval_once.py 同口径：把 corpus 的 txt 逐个入库到临时目录。
        n_chunks, _n_docs = run_eval.build_corpus_kb(kb_dir, corpus_dir)

        # 开跑前先打印库内块数；为 0 直接退出——空库的"未召回"没有意义。
        print(f"库内总块数：{n_chunks}")
        if n_chunks == 0:
            sys.exit(f"错误：语料库为空或建库失败（{corpus_dir}），拒绝在空库上核对。")

        with open(cfg_path, "r", encoding="utf-8") as f:
            items = yaml.safe_load(f)

        threshold = vector_store.SIMILARITY_THRESHOLD
        for it in items:
            q = it["question"]
            results = vector_store.search_relevant_chunks(q, k=3, threshold=threshold)
            recalled = len(results) > 0
            if recalled:
                top1 = results[0]
                # 只打印，不判断：chunk_no 用下标取，缺键让它抛出来以便人工发现脏数据。
                row = (f"{it['id']} | {q} | 召回 | "
                       f"chunk_no={top1['chunk_no']} | {_trunc(top1['content'])}")
            else:
                row = f"{it['id']} | {q} | 未召回 | - | -"
            print(row)
    finally:
        # Windows 下 Chroma 后台持久化线程释放 sqlite 文件锁有延迟：
        # 先清全局引用 + 强制 gc + 等一小段，让锁释放后再删目录（照 eval_once.py 收尾）。
        vector_store.reset_store()
        gc.collect()
        time.sleep(1.0)
        shutil.rmtree(kb_dir, ignore_errors=True)
        if os.path.isdir(kb_dir):
            print(f"警告：临时目录未完全删除（文件锁占用？）：{kb_dir}")


if __name__ == "__main__":
    main()
