"""拒答特征只读测量脚本：不判定、不写阈值、不改任何判定逻辑、不修改文件。

样本 = 开发集 20 条可答（eval/golden_food_law.yaml）+ 30 条负样本（eval/refusal_neg.yaml）。
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import gc
import shutil
import sys
import tempfile
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import vector_store  # noqa: E402
import rerank         # noqa: E402
import run_eval       # noqa: E402


def _candidate_dict(doc, distance) -> dict:
    """把 raw 返回的 (Document, distance) 转成主路径同款 4 字段 dict。
    chunk_no 用下标取，缺键让它抛出来（与主路径一致，不吞）。"""
    score = 1 - distance
    return {
        "content": doc.page_content,
        "source": doc.metadata.get("source", "unknown"),
        "chunk_no": doc.metadata["chunk_index"] + 1,
        "score": score,
    }


def _measure_one(query: str):
    """对单条问题算四个数 + 辅助的 top1 chunk_no。只算不改判定。"""
    threshold = vector_store.SIMILARITY_THRESHOLD
    raw = vector_store._store.similarity_search_with_score(
        query, k=rerank.RERANK_CANDIDATES)

    if not raw:
        return {
            "vec_top1": None, "rerank_top1": None, "gap": None,
            "survived": 0, "top1_chunk": None,
        }

    vector_top1 = 1 - raw[0][1]

    # threshold 过滤后剩下的候选块数
    survivors = [_candidate_dict(doc, dist) for doc, dist in raw
                 if (1 - dist) >= threshold]
    survived = len(survivors)

    if not survivors:
        return {
            "vec_top1": vector_top1, "rerank_top1": None, "gap": None,
            "survived": 0, "top1_chunk": None,
        }

    # rerank 分数：对幸存候选跑 cross-encoder；disabled=恒等（保留原序/原分）
    scores = rerank.compute_scores(query, survivors)
    ordered = sorted(zip(survivors, scores), key=lambda z: z[1], reverse=True)
    rerank_top1 = ordered[0][1]
    gap = ordered[0][1] - ordered[1][1] if len(ordered) >= 2 else None

    return {
        "vec_top1": vector_top1, "rerank_top1": rerank_top1, "gap": gap,
        "survived": survived, "top1_chunk": ordered[0][0]["chunk_no"],
    }


def main() -> None:
    # 负样本 YAML 路径可指定：--neg 传绝对/相对路径或按 ROOT 解析的路径。
    # 默认保持 eval/refusal_neg.yaml，行为不变；只换负样本来源，正样本仍取 golden_food_law。
    ap = argparse.ArgumentParser(
        description="拒答特征只读测量：正样本(golden_food_law 20 可答) + 负样本(--neg 指定)")
    ap.add_argument("--neg",
                    default=os.path.join("eval", "refusal_neg.yaml"),
                    help="负样本 YAML 路径（默认 eval/refusal_neg.yaml）")
    args = ap.parse_args()

    corpus_dir = os.path.join(ROOT, "eval", "corpus_food_law")
    golden_path = os.path.join(ROOT, "eval", "golden_food_law.yaml")
    neg_path = args.neg
    if not os.path.isabs(neg_path):
        neg_path = os.path.join(ROOT, neg_path)

    kb_dir = tempfile.mkdtemp(prefix="measure_refusal_kb_")
    try:
        n_chunks, _ndocs = run_eval.build_corpus_kb(kb_dir, corpus_dir)
        print(f"库内总块数：{n_chunks}")
        if n_chunks == 0:
            sys.exit(f"错误：语料库为空或建库失败（{corpus_dir}），拒绝在空库上测量。")

        questions, _meta = run_eval.load_golden(golden_path)
        pos = [q for q in questions if not q["out_of_scope"]]
        neg = yaml.safe_load(open(neg_path, "r", encoding="utf-8"))

        threshold = vector_store.SIMILARITY_THRESHOLD
        print("# id | label | question | 向量top1 | rerank_top1 | gap | 过滤后块数 | top1块号")

        def _emit(qid, q, label):
            m = _measure_one(q["question"])
            fmt = lambda v: ("-" if v is None else round(v, 4))  # noqa: E731
            print(f"{qid} | {label} | {q['question']} | "
                  f"{fmt(m['vec_top1'])} | {fmt(m['rerank_top1'])} | "
                  f"{fmt(m['gap'])} | {m['survived']} | {m['top1_chunk']}")

        for q in pos:
            _emit(q["id"], q, "pos")
        for it in neg:
            _emit(it["id"], {"question": it["question"]}, "neg")
    finally:
        # 照 eval_once：清引用 + gc + sleep 释放 sqlite 锁后再删目录
        vector_store.reset_store()
        gc.collect()
        time.sleep(1.0)
        shutil.rmtree(kb_dir, ignore_errors=True)
        if os.path.isdir(kb_dir):
            print(f"警告：临时目录未完全删除（文件锁占用？）：{kb_dir}")


if __name__ == "__main__":
    main()
