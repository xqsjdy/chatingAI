"""
RAG 评测脚本：基于 eval/golden.yaml 金标集评估检索质量。

两种模式：
  1) 单档评测（默认）：对金标集跑 Hit Rate@k 与拒答率。
  2) 网格扫描（--sweep）：扫一组阈值，输出 eval/threshold_sweep.md，
     选档规则为「Wilson 下界相对最优档下降 ≤ 2pp 内的最高阈值」，
     不自动写常量（冻结由人工确认后手动改 vector_store.SIMILARITY_THRESHOLD）。

核心指标（比例类，只输出趋势 + Wilson 区间，不参与门禁）：
  - Hit Rate@k：范围内问题，gold 事实是否出现在检索 Top-k。
  - 拒答率：超纲问题是否未被范围内事实误命中。
  - 样本量与 Wilson 置信区间。

门禁声明：
  比例指标（命中率、拒答率）在 100 样本下 Wilson 区间宽度远大于表观若干 pp
  差异，不用于判定失败。门禁只由确定性断言（gold 是否被召回）在 pytest 侧保证。
  本脚本不返回失败码。

阈值口径：
  --threshold 不设独立默认值，未显式传入时引用 vector_store.SIMILARITY_THRESHOLD，
  保证脚本与线上口径一致；报告会声明本次阈值的确切来源。

用法：
  python eval/run_eval.py                        # 单档，阈值取线上常量
  python eval/run_eval.py --threshold 0.5        # 单档，显式阈值
  python eval/run_eval.py --sweep                # 网格扫描输出 md
  python eval/run_eval.py --k 5 --kb <dir>       # 自定义 k 与向量库目录
"""
import argparse
import gc
import math
import os
import shutil
import statistics
import sys
import tempfile
import yaml

# 确保可从项目根目录导入 vector_store
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vector_store

GOLDEN_PATH = os.path.join(os.path.dirname(__file__), "golden.yaml")
SWEEP_PATH = os.path.join(os.path.dirname(__file__), "threshold_sweep.md")
# 网格扫描档位（覆盖“待标定”区间的典型档位）
DEFAULT_SWEEP = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]


def load_golden(path: str):
    """返回 (questions, meta)。meta 含语料目录等配置，供自检与报告使用。"""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["questions"], data.get("meta", {})


def load_corpus_text(corpus_dir: str) -> dict:
    """读入 eval/corpus/ 下全部文档，返回 {文件名: 全文}。

    评测语料独立于 tests/test_doc.txt；gold_span 必须取自这些文档。
    """
    texts = {}
    if not os.path.isdir(corpus_dir):
        raise SystemExit(f"评测语料目录不存在: {corpus_dir}")
    for fn in sorted(os.listdir(corpus_dir)):
        if fn.endswith(".txt"):
            with open(os.path.join(corpus_dir, fn), encoding="utf-8") as f:
                texts[fn] = f.read()
    if not texts:
        raise SystemExit(f"评测语料目录为空: {corpus_dir}")
    return texts


def validate_golden(questions: list, corpus_texts: dict, golden_path: str):
    """数据完整性自检：每条 answerable 样本的 gold_span 必须能在 eval/corpus 回溯。

    若不成立，说明金标与向量库对不上：检索永不命中，Hit Rate 恒 0，
    阈值扫描失去区分度，Phase 3/4 归因全部作废。因此 fail-fast 并列出行号。
    超纲样本（out_of_scope=True）不要求 gold_span，跳过。
    """
    all_text = "\n".join(corpus_texts.values())
    out = []
    for i, q in enumerate(questions, start=1):
        if q.get("out_of_scope"):
            continue
        span = q.get("gold_span")
        if not span:
            out.append(f"  [第{i}条, id={q.get('id')}] gold_span 为空（answerable 必须提供）")
            continue
        # 必须存在于至少一个语料文档；拼接兜底便于核对换行差异
        in_doc = any(span in t for t in corpus_texts.values())
        if not in_doc:
            found_in_all = span in all_text
            out.append(f"  [第{i}条, id={q.get('id')}] gold_span 不在任何语料文档: {span[:40]!r} "
                       f"(拼接命中={found_in_all})")
    if out:
        raise SystemExit(
            f"golden 自检失败（{len(out)} 条 gold_span 无法在 eval/corpus 回溯）:\n"
            + "\n".join(out)
            + f"\n请检查 {golden_path} 与 eval/corpus 是否对齐。"
        )
    print(f"golden 自检通过：所有 answerable 样本的 gold_span 均可在 eval/corpus 回溯")


def load_vector_store(kb_dir: str = None):
    """加载知识库（默认读取 KB_DIR 或 ./chroma_db）。"""
    return vector_store.init_vector_store(kb_dir)


def is_hit(retrieved, gold_span):
    """确定性判定：任一检索结果的内容里出现完整金标句即命中。

    gold_span 在 validate_golden 已保证可于 eval/corpus 回溯；这里判断该事实
    是否真的被某块召回（字符级包含），比关键词子串更钉死"gold 是否召回"。
    """
    return any(gold_span in r["content"] for r in retrieved)


def wilson_interval(success, n, z=1.96):
    """Wilson 得分区间（二项比例置信区间）。

    输出边界 clamped 到 [0,1]：在 success=0 或 success=n 的极端下，公式本身
    的浮点结果可能略越界（如 1.0000000000000002 或 -1e-16），对报告不友好。
    """
    if n == 0:
        return 0.0, 0.0
    p = success / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = max(0.0, centre - margin)
    hi = min(1.0, centre + margin)
    return lo, hi


def evaluate(k, threshold, kb_dir, questions):
    """跑单档评测，返回 (hits, n_in, correctly_no_hit, n_oos)。"""
    in_scope = [q for q in questions if not q["out_of_scope"]]
    out_of_scope = [q for q in questions if q["out_of_scope"]]

    hits = 0
    for q in in_scope:
        retrieved = vector_store.search_relevant_chunks(q["question"], k=k, threshold=threshold)
        if is_hit(retrieved, q["gold_span"]):
            hits += 1

    correctly_no_hit = 0
    for q in out_of_scope:
        retrieved = vector_store.search_relevant_chunks(q["question"], k=k, threshold=threshold)
        if len(retrieved) == 0:
            correctly_no_hit += 1

    return hits, len(in_scope), correctly_no_hit, len(out_of_scope)


def build_corpus_kb(kb_dir: str, corpus_dir: str):
    """把 eval/corpus 下全部 txt 逐个入库到 kb_dir，返回 (总块数, 文档数)。

    只在独立临时库上跑，绝不污染 ./chroma_db（那是 C 阶段 test_doc.txt 验证库）。
    """
    vector_store.init_vector_store(kb_dir)
    total = 0
    n_docs = 0
    for fn in sorted(os.listdir(corpus_dir)):
        if not fn.endswith(".txt"):
            continue
        added, _removed = vector_store.add_document(os.path.join(corpus_dir, fn), "txt", fn)
        total += added
        n_docs += 1
    return total, n_docs


def collect_metrics(k, threshold, questions) -> dict:
    """单遍评测：数二（hit@k / 拒答率）+ 数三（top-1 分分布 / 空结果）+ hit@1。"""
    in_scope = [q for q in questions if not q["out_of_scope"]]
    out_of_scope = [q for q in questions if q["out_of_scope"]]
    hits3 = hits1 = empty = correctly_no_hit = 0
    top1_scores = []
    for q in in_scope:
        retrieved = vector_store.search_relevant_chunks(q["question"], k=k, threshold=threshold)
        if is_hit(retrieved, q["gold_span"]):
            hits3 += 1
        if retrieved:
            top1_scores.append(retrieved[0]["score"])
            if is_hit(retrieved[:1], q["gold_span"]):
                hits1 += 1
        else:
            empty += 1
    for q in out_of_scope:
        retrieved = vector_store.search_relevant_chunks(q["question"], k=k, threshold=threshold)
        if len(retrieved) == 0:
            correctly_no_hit += 1
    return {
        "hits3": hits3, "n_in": len(in_scope),
        "hits1": hits1,
        "correctly_no_hit": correctly_no_hit, "n_oos": len(out_of_scope),
        "empty": empty, "top1_scores": top1_scores,
    }


def pick_sweep_threshold(rows):
    """选档规则：Wilson 下界相对最优档下降 ≤ 2pp 内的最高阈值。

    rows: [(threshold, hit_rate, ci_low, ci_hi)]，按阈值升序。
    返回选中的 threshold。
    """
    if not rows:
        return None
    best_low = max(r[2] for r in rows)  # 最优档 = 下界最高者
    tol = 0.02
    candidates = [r for r in rows if best_low - r[2] <= tol]
    # “下界下降≤2pp 内阈值最高”：在候选里取 threshold 最大者
    pick = max(candidates, key=lambda r: r[0])
    return pick[0]


def run_sweep(k, sweep, kb_dir, questions):
    """网格扫描：跑每档阈值，输出 threshold_sweep.md，返回选中阈值。"""
    rows = []
    for thr in sweep:
        hits, n, no_hit, n_oos = evaluate(k, thr, kb_dir, questions)
        hr = hits / n if n else 0.0
        lo, hi = wilson_interval(hits, n)
        rows.append((thr, hr, lo, hi))

    picked = pick_sweep_threshold(rows)

    lines = [
        "# 阈值网格扫描报告",
        "",
        f"- 金标样本：范围内 {n} 条 / 超纲 {n_oos} 条（来源 {GOLDEN_PATH}）",
        f"- Top-k：{k}；向量库：{kb_dir}",
        "- 扫描档位：" + ", ".join(f"{s:g}" for s in sweep),
        "- 门禁声明：比例指标只作趋势参考，不参与 gate；门禁由确定性断言负责。",
        "",
        "| 阈值 | Hit Rate@k | Wilson 95% 下界 | Wilson 95% 上界 |",
        "|------|-----------|-----------------|-----------------|",
    ]
    for thr, hr, lo, hi in rows:
        mark = " ◀ 选中" if thr == picked else ""
        lines.append(f"| {thr:g} | {hr:.2%} | {lo:.2%} | {hi:.2%} |{mark}")
    lines.append("")
    lines.append(f"**按「下界下降≤2pp 内阈值最高」选出阈值：{picked:g}**")
    lines.append("")
    lines.append("> 注：选档只给建议。冻结 = 人工确认后把 `vector_store.SIMILARITY_THRESHOLD` ")
    lines.append("> 改为该值，并删除旧 `chroma_db/` 重建。脚本不自动写常量。")

    with open(SWEEP_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return picked, (n, n_oos)


def main():
    ap = argparse.ArgumentParser(description="RAG 评测（检索侧，比例指标不参与门禁）")
    ap.add_argument("--golden", default=GOLDEN_PATH)
    ap.add_argument("--k", type=int, default=3, help="检索 Top-k")
    # 阈值不设独立默认值：未显式传入时引用线上常量，保证口径一致
    ap.add_argument("--threshold", type=float,
                    default=vector_store.SIMILARITY_THRESHOLD,
                    help=("相似度阈值。缺省取 vector_store.SIMILARITY_THRESHOLD="
                          f"{vector_store.SIMILARITY_THRESHOLD}，不另设默认值"))
    ap.add_argument("--kb", default=None,
                    help="向量库目录（缺省：在临时目录用 eval/corpus 现场建库，跑完删除）")
    ap.add_argument("--sweep", action="store_true", help="网格扫描阈值并输出 report md")
    args = ap.parse_args()

    questions, meta = load_golden(args.golden)

    # 数据完整性自检（在检索/扫描前 fail-fast）：
    # 每条 answerable 样本的 gold_span 必须在 eval/corpus 某文档中可回溯，
    # 否则检索永不命中 -> Hit Rate 恒 0 -> 阈值扫描失去区分度 -> Phase 3/4 归因作废。
    corpus_dir = meta.get("corpus", os.path.join(os.path.dirname(__file__), "corpus"))
    corpus_texts = load_corpus_text(corpus_dir)
    validate_golden(questions, corpus_texts, args.golden)

    # 建库：默认不碰 ./chroma_db（C 阶段 test_doc.txt 验证库），在临时目录现场建 corpus 库
    temp_kb = None
    if args.kb is None:
        temp_kb = tempfile.mkdtemp(prefix="eval_kb_")
        args.kb = temp_kb
        n_chunks, n_docs = build_corpus_kb(temp_kb, corpus_dir)
        print(f"数一 库内总块数：{n_docs} 个文档 → {n_chunks} 块（临时目录 {temp_kb}）")
        if n_chunks != n_docs:
            print(f"数一 异常：不是\"1 文档 = 1 块\"（{n_chunks} != {n_docs}）。"
                  f"chunk_size 理解有误，停止评测。")
            shutil.rmtree(temp_kb, ignore_errors=True)
            sys.exit(1)
    else:
        load_vector_store(args.kb)

    in_scope = [q for q in questions if not q["out_of_scope"]]
    out_of_scope = [q for q in questions if q["out_of_scope"]]

    try:
        # 阈值来源声明：网格扫描时由脚本显式传每档；单档时声明确凿来源
        if args.sweep:
            picked, (n_in, n_oos) = run_sweep(args.k, DEFAULT_SWEEP, args.kb, questions)
            print(f"网格扫描完成，报告已写入 {SWEEP_PATH}")
            print(f"范围内样本 {n_in}，超纲 {n_oos}")
            print(f"按选档规则选出的阈值：{picked:g}（冻结需人工修改 SIMILARITY_THRESHOLD）")
            return

        threshold = args.threshold
        threshold_src = (
            "--threshold 显式传入"
            if args.threshold != vector_store.SIMILARITY_THRESHOLD
            else f"默认引用 vector_store.SIMILARITY_THRESHOLD"
        )
        print(f"加载金标：共 {len(questions)} 条，范围内 {len(in_scope)} 条，超纲 {len(out_of_scope)} 条")
        print(f"本次阈值：{threshold:g}（{threshold_src}）")
        print(f"检索参数：Top-{args.k}，向量库目录 {args.kb}")

        m = collect_metrics(args.k, threshold, questions)
        n_in, n_oos = m["n_in"], m["n_oos"]
        hr = m["hits3"] / n_in if n_in else 0.0
        lo, hi = wilson_interval(m["hits3"], n_in)
        refusal = m["correctly_no_hit"] / n_oos if n_oos else 0.0
        hr1 = m["hits1"] / n_in if n_in else 0.0

        print("\n===== 单档评测（比例指标仅作趋势参考，不参与门禁） =====")
        print(f"数二 Hit Rate@{args.k}（范围内命中）: {m['hits3']}/{n_in} = {hr:.2%}")
        print(f"  Wilson 95% CI: [{lo:.2%}, {hi:.2%}]（样本量 n={n_in}）")
        print(f"数二 拒答率（超纲未召回任何块）: {m['correctly_no_hit']}/{n_oos} = {refusal:.2%}")
        if m["top1_scores"]:
            s = sorted(m["top1_scores"])
            print(f"数三 top-1 score 分布（n={len(s)}）：min={s[0]:.4f} "
                  f"median={statistics.median(s):.4f} max={s[-1]:.4f}")
        print(f"数三 空结果条数（被阈值 {threshold:g} 过滤光）: {m['empty']}/{n_in}")
        print(f"对比 hit@1（k 从 {args.k} 改 1）: {m['hits1']}/{n_in} = {hr1:.2%}"
              f"（相对 hit@{args.k} 掉 {(hr - hr1):.2%}）")
        print("\n门禁仅由确定性断言（gold 召回与否）在 pytest 侧保证；本脚本不返回失败。")
    finally:
        if temp_kb is not None:
            vector_store.reset_store()
            gc.collect()
            shutil.rmtree(temp_kb, ignore_errors=True)
            if os.path.isdir(temp_kb):
                print(f"警告：临时库目录未完全删除（可能被文件锁占用）：{temp_kb}")


if __name__ == "__main__":
    main()
