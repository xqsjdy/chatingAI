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
# 解析不许一票否决，分档记录：
#   能答 / 能答-无据（说能答但没给块号）/ 能答-无效据（块号全在候选外）/
#   不能答 / 拿不准 / 解析失败
#   只有「能答」算通过；其余档位对正样本算误拒，对负样本算拦住。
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
import json
import re
import shutil
import sys
import tempfile
import time

import requests
import yaml
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import vector_store  # noqa: E402
import run_eval      # noqa: E402

ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
_http = requests.Session()

# 与线上生成器一致：判定器只看 search_relevant_chunks 返回的那几块
JUDGE_TOP_K = 3

# pilot 的 5 条负样本：901/905（近域硬骨头）+ 1001/1002/1011（难负里向量分最高）
PILOT_NEG_IDS = [901, 905, 1001, 1002, 1011]

CAN = "能答"
CAN_NO_EVID = "能答-无据"
CAN_BAD_EVID = "能答-无效据"
CANNOT = "不能答"
UNSURE = "拿不准"
PARSE_FAIL = "解析失败"
CAN_MAPPED = "能答-按条号映射"

CLAUSE_RE = re.compile(r"第[一二三四五六七八九十百零〇]{1,8}条")


def _clause_map(blocks):
    """返回 (首条号→块号, 任意条号→块号) 两张表。"""
    prefix_map, any_map = {}, {}
    for b in blocks:
        head = CLAUSE_RE.match(b["content"].lstrip())
        if head:
            prefix_map.setdefault(head.group(0), b["chunk_no"])
        for c in CLAUSE_RE.findall(b["content"]):
            any_map.setdefault(c, b["chunk_no"])
    return prefix_map, any_map

SYSTEM_PROMPT = (
    "你是法律条文可答性判定器。输入是一个用户问题，和从《食品安全法》中检索出的若干候选条文块。\n"
    "\n"
    "判断这些候选块能否直接回答该问题，分三种：\n"
    "- 能答：候选块里至少有一段直接给出了答案所需的规则、主体、标准或处罚幅度，"
    "不需要额外推理，也不需要外部知识。\n"
    "- 不能答：候选块虽然与食品安全相关，但没有一段规定问题所问的那件事。\n"
    "- 拿不准：候选块信息不足以判断。\n"
    "- 若条文的适用前提（主体、情形、对象）与问题描述的情形不同，即使字面相近也判不能答。\n"
    "\n"
    "判「能答」时必须写出支持的候选块号，最多两个。\n"
    "候选块号指候选列表每行开头「[块N]」里的那个 N，不是法条条号。\n"
    "\n"
    "只输出一个 JSON 对象，不要输出其它任何文字，不要用代码块包裹：\n"
    '{"verdict":"能答","blocks":[12,45],"reason":"一句话说明依据"}\n'
    "判不能答或拿不准时 blocks 为空数组：\n"
    '{"verdict":"不能答","blocks":[],"reason":"缺什么"}'
)

def _as_block(item):
    return {"content": item["content"],
            "chunk_no": int(item["chunk_no"]),
            "source": item.get("source", "unknown")}


def _llm_judge(question, blocks):
    """问 GLM-4-Flash：这些候选块能否直接回答该问题。返回 (判定, 块号, 理由, 原始响应)。"""
    api_key = os.getenv("ZHIPU_API_KEY")
    if not api_key:
        raise RuntimeError("ZHIPU_API_KEY 未设置，无法调用 GLM-4-Flash")

    lines = ["候选条文块："]
    for b in blocks:
        lines.append(f"[块{b['chunk_no']}] {b['content']}")
    lines.append("")
    lines.append(f"问题：{question}")
    lines.append("")
    lines.append("请按 system 规定的 JSON 格式输出判定，只输出 JSON。")

    payload = {
        "model": "glm-4-flash",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "temperature": 0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    resp = _http.post(ZHIPU_URL, json=payload, headers=headers, timeout=(15, 120))
    if resp.status_code != 200:
        raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:200]}")
    content = resp.json()["choices"][0]["message"]["content"]
    verdict, refs, reason = _parse_verdict(content, blocks)
    return verdict, refs, reason, content


def _parse_verdict(content, blocks):
    t = (content or "").strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()

    obj = None
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except Exception:
            obj = None
    if obj is None:
        return PARSE_FAIL, [], ""

    allowed = [b["chunk_no"] for b in blocks]
    verdict = str(obj.get("verdict", "")).strip()
    reason = str(obj.get("reason", "")).strip()

    refs = []
    blocks_field = obj.get("blocks", [])
    if isinstance(blocks_field, list):
        for b in blocks_field:
            try:
                refs.append(int(b))
            except (TypeError, ValueError):
                pass

    if verdict == CANNOT:
        return CANNOT, [], reason
    if verdict == UNSURE:
        return UNSURE, refs, reason
    if verdict != CAN:
        return PARSE_FAIL, refs, reason

    if not refs:
        return CAN_NO_EVID, [], reason
    if any(r in allowed for r in refs):
        return CAN, refs, reason

    # blocks 落不到候选块号：模型把条号写进来了，按 reason 里的条号映射回块
    pmap, amap = _clause_map(blocks)
    hit = []
    for c in CLAUSE_RE.findall(reason):
        n = pmap.get(c) or amap.get(c)
        if n is not None:
            hit.append(n)
    if hit:
        return CAN_MAPPED, hit, reason
    return CAN_BAD_EVID, refs, reason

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
                blocks = [_as_block(x) for x in raw_res]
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
