"""单次评测运行器：在临时目录现场建库，跑 hit@k / 拒答率 / top-1 分布。

必须在 import 任何 torch / sentence_transformers 之前设置两个 OFFLINE 变量，
否则 sentence-transformers 初始化时会去 huggingface 做网络检查，这台机器到
hf 不可达（WinError 10060），每次等满超时才继续甚至卡死。服务进程不卡的唯一
原因是模型已在内存；独立进程必须走离线缓存。

用法：
  python scripts/eval_once.py
  python scripts/eval_once.py --corpus eval/corpus_food_law --golden eval/golden_food_law.yaml

--corpus 指向语料**目录**（目录下每个 txt 一文档，现场建临时库）。
--golden 指向金标 yaml。注意新集 golden 的 meta.corpus 是"文件名"不是目录，
此时路径以 --corpus 为准，不复用 meta.corpus 拼目录。
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 控制台输出强制 UTF-8，避免 Windows GBK 控制台把中文打成乱码，
# 保证验收输出可原样贴出
import sys as _sys
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import gc
import glob
import shutil
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import vector_store  # noqa: E402
import run_eval     # noqa: E402


def cleanup_stale_kb():
    """清掉上次残留的临时库目录（Windows 下 chromadb 的 sqlite 锁要到
    进程退出才释放，删不掉就跳过，不为此纠结）。"""
    pattern = os.path.join(tempfile.gettempdir(), "eval_once_kb_*")
    for d in glob.glob(pattern):
        if os.path.isdir(d):
            try:
                shutil.rmtree(d)
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(description="单次评测：现场建临时库跑一组数")
    ap.add_argument("--corpus", default=os.path.join("eval", "corpus_food_law"),
                    help="语料目录（默认 eval/corpus_food_law）")
    ap.add_argument("--golden", default=os.path.join("eval", "golden_food_law.yaml"),
                    help="金标 yaml（默认 eval/golden_food_law.yaml）")
    args = ap.parse_args()

    cleanup_stale_kb()

    corpus_dir = args.corpus
    if not os.path.isabs(corpus_dir):
        corpus_dir = os.path.join(ROOT, corpus_dir)
    golden_path = args.golden
    if not os.path.isabs(golden_path):
        golden_path = os.path.join(ROOT, golden_path)

    kb_dir = tempfile.mkdtemp(prefix="eval_once_kb_")
    try:
        questions, _meta = run_eval.load_golden(golden_path)
        # 建库：目录下每个 txt 一文档入库到临时目录
        n_chunks, n_docs = run_eval.build_corpus_kb(kb_dir, corpus_dir)

        # 数一：库内真实块算字符长度。langchain Chroma 公开 .get() 可读回
        # 已入库的文档/元数据，不改任何状态。
        store = vector_store.get_store()
        coll = store.get()  # 只读，不触发写入
        contents = coll.get("documents") or []
        lens = sorted(len(c) for c in contents)
        print(f"数一 库内总块数：{n_docs} 个文档 -> {n_chunks} 块")
        if n_chunks != n_docs:
            print(f"数一 提示：块数 != 文档数（{n_chunks} != {n_docs}），"
                  f"说明存在多块文档，属正常切块。")
        if lens:
            print(f"数一 块字符长度：min={lens[0]} median={statistics.median(lens):.0f} "
                  f"max={lens[-1]}（共 {len(lens)} 块）")

        # 数二 / 数四：阈值与 k 固定取线上常量口径，不可调
        k, threshold = 3, vector_store.SIMILARITY_THRESHOLD
        hits3, n_in, correctly_no_hit, n_oos = run_eval.evaluate(
            k, threshold, kb_dir, questions)
        print(f"\n本次口径：k={k} threshold={threshold:g}（= vector_store.SIMILARITY_THRESHOLD）")
        print(f"数二 hit@{k}（answerable 侧）：{hits3}/{n_in} = {hits3 / n_in:.2%}")
        if n_oos:
            print(f"数二 拒答率（OOS 未召回任何块）：{correctly_no_hit}/{n_oos}"
                  f" = {correctly_no_hit / n_oos:.2%}")
        else:
            print("数二 拒答率：N/A（本集无 OOS，分母为 0）")

        # 数三 / 数四明细：逐条检索，复用 is_hit
        in_scope = [q for q in questions if not q["out_of_scope"]]
        out_of_scope = [q for q in questions if q["out_of_scope"]]
        hits1 = empty_all = sub_threshold = 0
        top1_scores = []
        failed = []
        for q in in_scope:
            ret = vector_store.search_relevant_chunks(q["question"], k=k,
                                                      threshold=threshold)
            if not ret:
                empty_all += 1
                failed.append((q["id"], q["question"], True, None, None))
                continue
            top1_scores.append(ret[0]["score"])
            if run_eval.is_hit(ret[:1], q["gold_span"]):
                hits1 += 1
            if not run_eval.is_hit(ret, q["gold_span"]):
                failed.append((q["id"], q["question"], False,
                               ret[0]["source"], ret[0]["score"]))

        print(f"\n数二 hit@1（同口径）：{hits1}/{n_in} = {hits1 / n_in:.2%}"
              f"（相对 hit@{k} 掉 {(hits3 - hits1) / n_in:.2%}）")
        print(f"数三 逐条失败明细（{len(failed)} 条）：")
        if not failed:
            print("  （无失败条目，hit@3=100%）")
        for fid, fq, is_empty, src, score in failed:
            if is_empty:
                print(f"  id={fid} | {fq} | 检索结果为空 True | source=N/A | score=N/A")
            else:
                print(f"  id={fid} | {fq} | 空结果 False | source={src} "
                      f"| top1_score={score:.4f}")
        print(f"数四 top1 score 分布（n={len(top1_scores)}）："
              f"min={min(top1_scores):.4f} " if top1_scores else
              "数四 top1 score 分布：无（全部被过滤成空）")
        if top1_scores:
            print(f"  median={statistics.median(top1_scores):.4f} "
                  f"max={max(top1_scores):.4f}")
            sub_threshold = sum(1 for s in top1_scores if s < threshold)
        print(f"数四 score < threshold {threshold:g} 的条数：{sub_threshold}/{n_in}；"
              f"检索结果为空条数：{empty_all}/{n_in}")

        # 补丁2：重排分数观测列（只读，判定仍用上面的 gold 名次口径，一个字不改）。
        # RERANK_DISABLED=1（基线/CI）时不打这一列，否则会去加载 1.1GB 重排模型。
        if os.environ.get("RERANK_DISABLED") != "1":
            import rerank as _rk
            in_top1 = [vector_store.search_relevant_chunks(q["question"],
                                                           k=1, threshold=threshold)[0]
                       for q in in_scope]
            a_scores = [_rk.compute_scores(q["question"], [c])[0]
                        for q, c in zip(in_scope, in_top1)]
            print("\n[补丁2] 重排后 top1 的 rerank 分数（原样，不做 sigmoid/不四舍五入）：")
            print(f"  answerable 侧（n={len(a_scores)}）: "
                  f"min={min(a_scores)!r} median={sorted(a_scores)[len(a_scores)//2]!r} "
                  f"max={max(a_scores)!r}")
            o1_scores = []
            print("  OOS 侧逐条（5 条）：")
            for q in out_of_scope:
                r = vector_store.search_relevant_chunks(q["question"],
                                                        k=1, threshold=threshold)
                if r:
                    s = _rk.compute_scores(q["question"], [r[0]])[0]
                    o1_scores.append(s)
                    print(f"    id={q['id']} | rerank_score={s!r}")
                else:
                    print(f"    id={q['id']} | 空(N/A)")
            if a_scores and o1_scores:
                lo = max(min(a_scores), min(o1_scores))
                hi = min(max(a_scores), max(o1_scores))
                if lo <= hi:
                    print(f"  重叠：answerable[{min(a_scores)!r},{max(a_scores)!r}] 与 "
                          f"OOS[{min(o1_scores)!r},{max(o1_scores)!r}] 重叠段 "
                          f"[{lo!r},{hi!r}]")
                else:
                    print(f"  不重叠：answerable[{min(a_scores)!r},{max(a_scores)!r}] 与 "
                          f"OOS[{min(o1_scores)!r},{max(o1_scores)!r}]")
    finally:
        # Windows 下 Chroma 的后台持久化线程释放 sqlite 文件锁有延迟，
        # 先清全局引用 + 强制 gc + 等一小段，让锁释放后再删目录。
        vector_store.reset_store()
        gc.collect()
        time.sleep(1.0)
        shutil.rmtree(kb_dir, ignore_errors=True)
        if os.path.isdir(kb_dir):
            print(f"警告：临时目录未完全删除（文件锁占用？）：{kb_dir}")


if __name__ == "__main__":
    main()
