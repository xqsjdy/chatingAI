# 可答性评测：只读、临时库、离线开关，口径与 eval_once 一致（不接 backend）。
#
# 样本：20 条可答正样本（eval/golden_food_law.yaml）+ 50 条负样本
#       （30 条 eval/refusal_neg.yaml + 20 条 eval/hard_neg_candidates.yaml）。
#
# 关键约束：判定器的输入必须与线上生成器看到的完全一致——
#   直接调用 vector_store.search_relevant_chunks(q, k=3)，
#   即 threshold 过滤 + rerank + 取 top-k，不自己手搓检索。
#   给判定器看 30 块而生成器只看 3 块，结论无法迁移到线上。
#
# 第一道（免费，零调参）：检索返回空列表 → 判拒，不进模型。
# 第二道：其余每条，把「问题 + 候选块号与原文」交给 GLM-4-Flash，只输出一个 JSON：
#   {"verdict":"能答|不能答|拿不准","blocks":[块号...],"reason":"一句话"}
#   temperature=0；不给向量分/rerank 分，避免它复述阈值逻辑。
#
#
# 用法：D:\anaconda3\python.exe scripts\eval_answerability.py --pilot
#       D:\anaconda3\python.exe scripts\eval_answerability.py --full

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
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import vector_store  # noqa: E402
import run_eval      # noqa: E402
import answerability  # noqa: E402,ROOT
from answerability import (  # noqa: E402
    CAN, CAN_NO_EVID, CAN_BAD_EVID,
    CANNOT, UNSURE, PARSE_FAIL, CAN_MAPPED,
)

# 与线上生成器一致：判定器只看 search_relevant_chunks 返回的那几块
JUDGE_TOP_K = 3

# pilot 的 5 条负样本：901/905（近域硬骨头）+ 1001/1002/1011（难负里向量分最高）
PILOT_NEG_IDS = [901, 905, 1001, 1002, 1011]


def main():
    ap = argparse.ArgumentParser(description="可答性评测（GLM-4-Flash 判定）")
    ap.add_argument("--pilot", action="store_true",
                    help="自检：5 正 + 5 负（901/905/1001/1002/1011）")
    ap.add_argument("--full", action="store_true", help="全量：20 正 + 50 负")
    args = ap.parse_args()
    if args.pilot == args.full:
        sys.exit("必须显式给 --pilot 或 --full 之一")

    if not os.getenv("ZHIPU_API_KEY"):
        sys.exit("ZHIPU_API_KEY 未设置，无法调用 GLM-4-Flash")

    corpus_dir = os.path.join(ROOT, "eval", "corpus_food_law")
    golden_path = os.path.join(ROOT, "eval", "golden_food_law.yaml")
    neg30 = yaml.safe_load(
        open(os.path.join(ROOT, "eval", "refusal_neg.yaml"), encoding="utf-8"))
    hard20 = yaml.safe_load(
        open(os.path.join(ROOT, "eval", "hard_neg_candidates.yaml"), encoding="utf-8"))
    neg50 = neg30 + hard20

    kb_dir = tempfile.mkdtemp(prefix="answerability_kb_")
    try:
        n_chunks, _nd = run_eval.build_corpus_kb(kb_dir, corpus_dir)
        print(f"库内总块数：{n_chunks}")
        if n_chunks == 0:
            sys.exit("语料空，拒绝评测")

        questions, _meta = run_eval.load_golden(golden_path)
        pos = [q for q in questions if not q["out_of_scope"]]

        if args.pilot:
            pos_sel = pos[:5]
            by_id = {it["id"]: it for it in neg50}
            neg_sel = [by_id[i] for i in PILOT_NEG_IDS if i in by_id]
            missing = [i for i in PILOT_NEG_IDS if i not in by_id]
            if missing:
                print(f"[警告] pilot 负样本缺 id：{missing}")
        else:
            pos_sel = pos
            neg_sel = neg50

        rows = []
        total = len(pos_sel) + len(neg_sel)
        done = 0
        shape_printed = False
        for label, items in (("pos", pos_sel), ("neg", neg_sel)):
            for it in items:
                q = it["question"]
                qid = it["id"]
                done += 1
                print(f"[{done}/{total}] id={qid} {label} ", end="", flush=True)
                raw_res = vector_store.search_relevant_chunks(q, k=JUDGE_TOP_K)
                if args.pilot and not shape_printed and raw_res:
                    print(f"[返回结构自检] {repr(raw_res[0])[:200]}")
                    shape_printed = True
                blocks = [answerability.as_block(x) for x in raw_res]
                n = len(blocks)
                if n == 0:
                    rows.append({"id": qid, "label": label, "q": q, "n": 0,
                                 "verdict": CANNOT, "refs": [], "reason": "检索返回空",
                                 "raw": "", "where": "第一道"})
                    print("→ 检索空", flush=True)
                    continue
                verdict, refs, reason, raw = _llm_judge(q, blocks)
                rows.append({"id": qid, "label": label, "q": q, "n": n,
                             "verdict": verdict, "refs": refs, "reason": reason,
                             "raw": raw, "where": "第二道"})
                print(f"块数={n} → {verdict}", flush=True)

        # ---- 汇总 ----
        pos_rows = [r for r in rows if r["label"] == "pos"]
        neg_rows = [r for r in rows if r["label"] == "neg"]
        pos_ok = [r for r in pos_rows if r["verdict"] in (CAN, CAN_MAPPED)]
        pos_bad = [r for r in pos_rows if r["verdict"] not in (CAN, CAN_MAPPED)]
        neg_leak = [r for r in neg_rows if r["verdict"] in (CAN, CAN_MAPPED)]
        neg_caught = [r for r in neg_rows if r["verdict"] not in (CAN, CAN_MAPPED)]
        neg_empty = [r for r in neg_rows if r["where"] == "第一道"]

        print("\n===== 报告 =====")
        print(f"1) 正样本：通过 {len(pos_ok)}/{len(pos_rows)}，误拒 {len(pos_bad)}")
        for tag in (CANNOT, UNSURE, CAN_NO_EVID, CAN_BAD_EVID, PARSE_FAIL):
            n = sum(1 for r in pos_rows if r["verdict"] == tag)
            if n:
                print(f"     误拒细分 - {tag}: {n}")
        print(f"2) 负样本：拦住 {len(neg_caught)}/{len(neg_rows)}，漏放 {len(neg_leak)}")
        print(f"     其中第一道（检索返回空）拦下 {len(neg_empty)} 条")
        for tag in (CANNOT, UNSURE, CAN_NO_EVID, CAN_BAD_EVID, PARSE_FAIL):
            n = sum(1 for r in neg_rows if r["verdict"] == tag)
            if n:
                print(f"     拦住细分 - {tag}: {n}")
        counts = {t: sum(1 for r in rows if r["verdict"] == t)
                  for t in (CAN, CAN_MAPPED, CAN_NO_EVID, CAN_BAD_EVID,
                            CANNOT, UNSURE, PARSE_FAIL)}
        print("3) 各档总计：" + "，".join(f"{k} {v}" for k, v in counts.items()))

        print("\n4) 明细（id | label | 候选块数 | 判定 | 块号 | 问题）：")
        for r in rows:
            print(f"  {r['id']} | {r['label']} | {r['n']} | {r['verdict']} | "
                  f"{r['refs'] or '-'} | {r['q']}")

        print("\n5) 判错条目的原始响应：")
        errors = pos_bad + neg_leak
        if not errors:
            print("  （无）")
        for r in errors:
            print(f"---- id={r['id']} label={r['label']} 候选块数={r['n']} "
                  f"判定={r['verdict']} ----")
            print(f"[问题] {r['q']}")
            print(f"[reason] {r['reason']}")
            print(f"[原始响应] {r['raw']}")
            print()

    finally:
        vector_store.reset_store()
        gc.collect()
        time.sleep(1.0)
        shutil.rmtree(kb_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
