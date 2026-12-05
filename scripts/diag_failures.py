"""一次性诊断：证明 hit@3 那 4 条失败是"真召回失败"还是"度量失效"。

只在临时库上跑，不改任何检索逻辑 / chunk_size / threshold / vector_store。
复用 run_eval.build_corpus_kb 建同样的 120 块库，用 langchain Chroma.get()
只读回全部块做子串查找（不触发写入）。

四项诊断：
  诊断一：4 条失败（id 2,6,9,16）的 gold_span 在库内 120 块里子串命中几块
  诊断二：这 4 条的 top3 每块（序号/前40字/score）
  诊断三：5 条 OOS 的 top1 score + 内容前30字
  诊断四：库内字符数 < 20 的短尾块全部列出来

运行：python scripts/diag_failures.py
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

import gc
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import vector_store  # noqa: E402
import run_eval     # noqa: E402

CORPUS_DIR = os.path.join(ROOT, "eval", "corpus_food_law")
GOLDEN = os.path.join(ROOT, "eval", "golden_food_law.yaml")
FAIL_IDS = [2, 6, 9, 16]
THRESHOLD = vector_store.SIMILARITY_THRESHOLD  # 0.5


def main():
    kb = tempfile.mkdtemp(prefix="diag_kb_")
    try:
        questions, meta = run_eval.load_golden(GOLDEN)
        n_chunks, n_docs = run_eval.build_corpus_kb(kb, CORPUS_DIR)
        store = vector_store.get_store()

        # 读回全部已入库块：按 metadata["chunk_index"] 映射成 {seq: content}
        res = store.get()
        docs = res["documents"] or []
        metas = res["metadatas"] or []
        seq2content = {}
        for content, md in zip(docs, metas):
            idx = (md or {}).get("chunk_index")
            if idx is None:
                continue
            seq2content[int(idx)] = content
        all_contents = list(seq2content.values())
        n = len(all_contents)
        print(f"[建库] {n_docs} 文档 -> {n} 块；全块子串库就绪，seq 映射 {len(seq2content)} 条")

        raw_text = ""
        for fn in sorted(os.listdir(CORPUS_DIR)):
            if fn.endswith(".txt"):
                with open(os.path.join(CORPUS_DIR, fn), encoding="utf-8") as f:
                    raw_text += f.read() + "\n"

        qmap = {q["id"]: q for q in questions}
        print("\n================ 诊断一：gold_span 在库内命中几块 ================")
        for fid in FAIL_IDS:
            q = qmap[fid]
            span = q["gold_span"]
            hits_seq = [seq for seq, c in seq2content.items() if span in c]
            if hits_seq:
                info = " ".join(
                    f"seq{seq}(len{len(seq2content[seq])})" for seq in sorted(hits_seq))
                print(f"id={fid} | gold_span 命中 {len(hits_seq)} 块：{info}")
            else:
                pos = raw_text.find(span)
                print(f"id={fid} | gold_span 命中 0 块 -> 度量失效候选")
                print(f"   gold_span（{len(span)}字）：{span}")
                if pos >= 0:
                    ctx = raw_text[max(0, pos - 100): pos + len(span) + 100]
                    print(f"   原文附近 {len(ctx)} 字：{ctx!r}")
                else:
                    print("   注意：gold_span 在原始 txt 里也找不到（换行/空格差异？）")

        print("\n================ 诊断二：失败样本 top3 每块 ================")
        for fid in FAIL_IDS:
            q = qmap[fid]
            ret = vector_store.search_relevant_chunks(
                q["question"], k=3, threshold=THRESHOLD)
            print(f"id={fid} | {q['question'][:22]} | gold_span 在前k? "
                  f"{run_eval.is_hit(ret, q['gold_span'])}")
            for r in ret:
                print(f"   src={r['source']} chunk#{r['chunk_no']} score={r['score']:.4f} "
                      f"| {r['content'][:40]}")
            if not ret:
                print("   (空)")

        print("\n================ 诊断三：OOS top1 score + 前30字 ================")
        oos = [q for q in questions if q["out_of_scope"]]
        oos_scores = []
        for q in sorted(oos, key=lambda x: x["id"]):
            ret = vector_store.search_relevant_chunks(
                q["question"], k=1, threshold=THRESHOLD)
            if ret:
                oos_scores.append(ret[0]["score"])
                print(f"id={q['id']} | {q['question'][:24]} | top1_score={ret[0]['score']:.4f} "
                      f"| {ret[0]['content'][:30]!r}")
            else:
                print(f"id={q['id']} | {q['question'][:24]} | top1=空")
        print(f"OOS top1 分数区间：min={min(oos_scores):.4f} "
              f"max={max(oos_scores):.4f}" if oos_scores else "OOS 全空")

        print("\n================ 诊断四：长度 < 20 字的短尾块 ================")
        shorts = [(seq, c) for seq, c in sorted(seq2content.items()) if len(c) < 20]
        print(f"短尾块共 {len(shorts)} 个：")
        for seq, c in shorts:
            print(f"   seq={seq} | len={len(c)} | 内容={c!r}")
    finally:
        vector_store.reset_store()
        gc.collect()
        time.sleep(1.0)
        shutil.rmtree(kb, ignore_errors=True)


if __name__ == "__main__":
    main()
