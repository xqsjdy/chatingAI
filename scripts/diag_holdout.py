"""诊断单条失败样本：gold_span 是否存在于库内某一块，以及检索 top3 是什么。

用法：
  python scripts/diag_holdout.py --id 6
  python scripts/diag_holdout.py --id 6 --golden eval/golden_holdout.yaml

判定口径：
  gold 命中 0 块  -> 度量失效（gold_span 跨了切块边界，任何检索都不可能命中）
  gold 命中 >=1 块但不在 top3 -> 真召回失败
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
import os.path  # noqa: F401
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import vector_store  # noqa: E402
import run_eval      # noqa: E402


def _lcp(a, b):
    n, i = min(len(a), len(b)), 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _lcs(a, b):
    n, i = min(len(a), len(b)), 0
    while i < n and a[-1 - i] == b[-1 - i]:
        i += 1
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join("eval", "corpus_food_law"))
    ap.add_argument("--golden", default=os.path.join("eval", "golden_holdout.yaml"))
    ap.add_argument("--id", type=int, required=True)
    args = ap.parse_args()

    corpus_dir = args.corpus if os.path.isabs(args.corpus) else os.path.join(ROOT, args.corpus)
    golden_path = args.golden if os.path.isabs(args.golden) else os.path.join(ROOT, args.golden)

    kb_dir = tempfile.mkdtemp(prefix="eval_once_kb_")
    try:
        questions, _meta = run_eval.load_golden(golden_path)
        q = [x for x in questions if x["id"] == args.id][0]
        gold = q["gold_span"]

        run_eval.build_corpus_kb(kb_dir, corpus_dir)
        coll = vector_store.get_store().get()
        docs = coll.get("documents") or []
        metas = coll.get("metadatas") or []
        seqs = [m.get("chunk_index") for m in metas]

        print(f"id={args.id} | {q['question']}")
        print(f"gold_len={len(gold)} | 库内块数={len(docs)}")

        hit_idx = [i for i, d in enumerate(docs) if gold in d]
        print(f"\n[诊断一] gold 命中块数：{len(hit_idx)}")
        for i in hit_idx:
            print(f"  seq={seqs[i]} len={len(docs[i])}")

        if not hit_idx:
            best_p = max(range(len(docs)), key=lambda i: _lcp(gold, docs[i]))
            best_s = max(range(len(docs)), key=lambda i: _lcs(gold, docs[i]))
            p, s = _lcp(gold, docs[best_p]), _lcs(gold, docs[best_s])
            print(f"\n  最长前缀 {p} 字（在 seq={seqs[best_p]} 的尾部）")
            print(f"    该块尾部 40 字：…{docs[best_p][-40:]}")
            print(f"  最长后缀 {s} 字（在 seq={seqs[best_s]} 的头部）")
            print(f"    该块头部 40 字：{docs[best_s][:40]}…")
            if p + s >= len(gold) and best_p == best_s:
                print("  结论：整句在同一块内 —— 上面命中 0 块属异常，请复查")
            elif p + s >= len(gold) - 1:
                print(f"  结论：度量失效 —— gold_span 被切块边界切成两半，"
                      f"裂缝约 {len(gold) - p - s} 字，任何检索都不可能命中")
            else:
                print("  结论：两块只拼回一部分 —— gold_span 可能横跨 3 块以上，仍是度量失效")
        else:
            print("  结论：gold 完整落在某块内 → 若不在 top3，属真召回失败")

        print("\n[诊断二] 线上口径 top3：")
        k = 3
        ret = vector_store.search_relevant_chunks(
            q["question"], k=k, threshold=vector_store.SIMILARITY_THRESHOLD)
        if not ret:
            print("  （空结果，全部被阈值过滤）")
        for r in ret:
            print(f"  chunk_no={r['chunk_no']} score={r['score']:.4f} | "
                  f"{r['content'][:45]}")
        if hit_idx:
            hit_seqs = {seqs[i] for i in hit_idx}
            hit_chunk_no = {s + 1 for s in hit_seqs if isinstance(s, int)}
            got = {r["chunk_no"] for r in ret}
            print(f"\n  gold 所在 chunk_no={sorted(hit_chunk_no)}，top3 命中={bool(hit_chunk_no & got)}")

            # ---------- 诊断三：gold 在向量层的 rank（不含 rerank） ----------
            print("\n[诊断三] gold 在纯向量 top-50 里的排名（rerank 候选池上限 = "
                  f"{getattr(__import__('rerank'), 'RERANK_CANDIDATES', '?')}）：")
            gold_seq = hit_seqs
            for gold_i in sorted(gold_seq):
                pairs = vector_store.get_store().similarity_search_with_score(
                    q["question"], k=50)
                rank = None
                seen = []
                for r_i, (doc, dist) in enumerate(pairs, 1):
                    ci = (doc.metadata or {}).get("chunk_index")
                    seen.append((r_i, ci, 1 - dist))
                    if ci == gold_i and rank is None:
                        rank = r_i
                if rank is None:
                    print(f"  seq={gold_i}（chunk_no={gold_i + 1}）：不在向量 top-50 内 —— 向量层就没召回")
                else:
                    cap = getattr(__import__('rerank'), 'RERANK_CANDIDATES', None)
                    vec_score = [x[2] for x in seen if x[1] == gold_i][0]
                    print(f"  seq={gold_i}（chunk_no={gold_i + 1}）：rank={rank}/50，"
                          f"向量分={vec_score:.4f}")
                    if cap and rank > cap:
                        print(f"  → rank {rank} > 候选池 {cap}：reranker 根本没看到它，"
                              f"属候选池截断，不是重排选错")
                    else:
                        print(f"  → rank {rank} <= 候选池 {cap}：reranker 见过它但没抬进 top3，"
                              f"属重排被兄弟条款干扰")
                print("  向量 top5：")
                for r_i, ci, sc in seen[:5]:
                    mark = " <- gold" if ci == gold_i else ""
                    print(f"    rank{r_i} seq={ci} score={sc:.4f}{mark}")
    finally:
        vector_store.reset_store()
        gc.collect()
        time.sleep(1.0)
        shutil.rmtree(kb_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
#（注：内容由AI生成）
