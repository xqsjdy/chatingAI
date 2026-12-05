"""一次性诊断：纯测量，不改 production code 与检索实现。

只新建诊断脚本。vector_store / backend / run_eval 一律不动。不改 chunk_size /
不改阈值 /不装 reranker / 不写混合检索实现代码。复用现有 embedding 模型与
langchain Chroma 检索，另用 jieba + rank_bm25（纯本地离线）做 BM25。

四个测量（单进程一次跑完，模型只加载一次）：
  测量一：gold 真实向量 rank —— 拉 top-50、阈值 0 不截断，逐条报 rank
  测量二：纯离线 BM25 的 gold rank（jieba 分词 + BM25Okapi, 120 块原文）
  测量三：RRF(k=60) 融合 向量top-50 与 BM25 top-50 预演 hit@3 / hit@1
  测量四：gold ∈ 向量 top-50 的比例 X%（rerank 理论上限）

运行: python scripts/diag_rank.py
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

import sys, tempfile, shutil, gc, time, statistics
import jieba
from rank_bm25 import BM25Okapi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import vector_store  # noqa: E402
import run_eval     # noqa: E402

CORPUS_DIR = os.path.join(ROOT, "eval", "corpus_food_law")
GOLDEN = os.path.join(ROOT, "eval", "golden_food_law.yaml")
THRESHOLD = vector_store.SIMILARITY_THRESHOLD  # 0.5
RRF_K = 60
VEC_TOPK = 50


def main():
    kb = tempfile.mkdtemp(prefix="diag_rank_kb_")
    try:
        questions, _meta = run_eval.load_golden(GOLDEN)
        n_chunks, n_docs = run_eval.build_corpus_kb(kb, CORPUS_DIR)
        store = vector_store.get_store()

        # 读回全部块，建 content->seq 映射（不触发写入）
        res = store.get()
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        seq2content = {}
        content2seq = {}
        for content, md in zip(docs, metas):
            idx = (md or {}).get("chunk_index")
            if idx is None:
                continue
            seq2content[int(idx)] = content
            content2seq.setdefault(content, int(idx))
        n = len(seq2content)

        # 收集 answerable 的 gold 块 content（用 gold_span 子串定位）
        in_scope = [q for q in questions if not q["out_of_scope"]]
        gold_content = {}
        for q in in_scope:
            span = q["gold_span"]
            for content, seq in content2seq.items():
                if span in content:
                    gold_content[q["id"]] = (content, seq)
                    break
            else:
                gold_content[q["id"]] = (None, None)  # gold 不在任何块(不应发生)

        # 准备 BM25 语料：120 块原文分词
        tok_corpus = [list(jieba.cut(seq2content[seq])) for seq in sorted(seq2content)]
        bm25 = BM25Okapi(tok_corpus)
        print(f"[建库] {n_docs} 文档 -> {n} 块；BM25 语料就绪({len(tok_corpus)} 块, 纯离线)\n")

        # ------- 测量一：向量 gold rank（top-50, threshold=0 不截断） -------
        print("===== 测量一：向量 gold rank（top-50, threshold=0 不截断） =====")
        vec_gold_rank = {}
        for q in sorted(in_scope, key=lambda x: x["id"]):
            gold_content_i, _seq = gold_content[q["id"]]
            ret = vector_store.search_relevant_chunks(
                q["question"], k=VEC_TOPK, threshold=0.0)
            rank = None
            for i, r in enumerate(ret):
                if r["content"] == gold_content_i:
                    rank = i + 1
                    break
            vec_gold_rank[q["id"]] = rank
            print(f"  id={q['id']:>2} | vec_gold_rank={rank} | {q['question'][:20]}")
        buckets = vec_buckets(vec_gold_rank)
        print(f"  向量 top-50 内(rank<=50) gold 块：{sum(1 for r in vec_gold_rank.values() if r)}/20")
        print(f"  分桶(rank): {buckets}\n")

        # ------- 测量二：纯离线 BM25 gold rank -------
        print("===== 测量二：纯离线 BM25 gold rank（jieba + BM25Okapi） =====")
        bm25_gold_rank = {}
        for q in sorted(in_scope, key=lambda x: x["id"]):
            gold_content_i, _seq = gold_content[q["id"]]
            toks = list(jieba.cut(q["question"]))
            scores = bm25.get_scores(toks)
            # 得分最高的前 50 块的序号
            top = sorted(range(n), key=lambda j: scores[j], reverse=True)[:VEC_TOPK]
            rank = next((i + 1 for i, j in enumerate(top)
                         if seq2content[j] == gold_content_i), None)
            bm25_gold_rank[q["id"]] = rank
            print(f"  id={q['id']:>2} | bm25_gold_rank={rank} | {q['question'][:20]}")
        print(f"  BM25 top-50 内 gold：{sum(1 for r in bm25_gold_rank.values() if r)}/20")
        print(f"  分桶: {vec_buckets(bm25_gold_rank)}\n")

        # BM25 top3 明细（仅 4 失败样本）
        print("===== 测量二补充：id=2/6/9/16 的 BM25 top3 =====")
        for q in (q for q in in_scope if q["id"] in (2, 6, 9, 16)):
            toks = list(jieba.cut(q["question"]))
            scores = bm25.get_scores(toks)
            top3 = sorted(range(n), key=lambda j: scores[j], reverse=True)[:3]
            print(f"  id={q['id']:>2} | {q['question'][:22]}")
            for j in top3:
                print(f"     seq{j} score={scores[j]:.2f} | {seq2content[j][:40]}")
        print()

        # ------- 测量三：RRF 融合预演 -------
        print("===== 测量三：RRF(k=60) 融合 向量top-50 × BM25 top-50 =====")
        fused_hit3 = fused_hit1 = 0
        for q in sorted(in_scope, key=lambda x: x["id"]):
            gold_content_i, _seq = gold_content[q["id"]]
            ret = vector_store.search_relevant_chunks(q["question"], k=VEC_TOPK, threshold=0.0)
            vec_rank = {r["content"]: i + 1 for i, r in enumerate(ret)}  # dict no dup
            toks = list(jieba.cut(q["question"]))
            scores = bm25.get_scores(toks)
            bm_rank = {seq2content[j]: i + 1 for i, j in
                       enumerate(sorted(range(n), key=lambda j: scores[j], reverse=True)[:VEC_TOPK])}
            # 融合打分
            fusion = {}
            for c in set(vec_rank) | set(bm_rank):
                s = 0.0
                if c in vec_rank:
                    s += 1.0 / (RRF_K + vec_rank[c])
                if c in bm_rank:
                    s += 1.0 / (RRF_K + bm_rank[c])
                fusion[c] = s
            top3 = [c for c, _ in sorted(fusion.items(), key=lambda z: -z[1])][:3]
            top1 = top3[0]
            if any(gold_content_i == c for c in top3):
                fused_hit3 += 1
            if gold_content_i == top1:
                fused_hit1 += 1
        n_in = len(in_scope)
        print(f"  融合后 hit@3: {fused_hit3}/{n_in} = {fused_hit3 / n_in:.2%}")
        print(f"  融合后 hit@1: {fused_hit1}/{n_in} = {fused_hit1 / n_in:.2%}\n")

        # ------- 测量四：rerank 理论上限 -------
        print("===== 测量四：rerank (完美重排 top-50) 理论上限 =====")
        vec_top50_hit = sum(1 for r in vec_gold_rank.values() if r is not None and r <= 50)
        pct = vec_top50_hit / n_in * 100
        print(f"  gold ∈ 向量 top-50: {vec_top50_hit}/{n_in} = {pct:.1f}%")
        print(f"  -> 完美 rerank top-50 的 hit@3 上限 = {pct:.1f}%")
        if pct < 95:
            print("  -> X% 远低于 100%: rerank 单独无解，必须配 BM25 扩候选")
    finally:
        vector_store.reset_store()
        gc.collect()
        time.sleep(1.0)
        shutil.rmtree(kb, ignore_errors=True)
        if os.path.isdir(kb):
            print(f"警告: 临时库未删除(文件锁?): {kb}")


def vec_buckets(rank_map):
    b1 = b4_10 = b11_30 = b31_50 = b_gt50 = 0
    for r in rank_map.values():
        if r is None:
            b_gt50 += 1
        elif r <= 3:
            b1 += 1
        elif r <= 10:
            b4_10 += 1
        elif r <= 30:
            b11_30 += 1
        elif r <= 50:
            b31_50 += 1
        else:
            b_gt50 += 1
    return f"1-3={b1} / 4-10={b4_10} / 11-30={b11_30} / 31-50={b31_50} / >50或未进={b_gt50}"


if __name__ == "__main__":
    main()
