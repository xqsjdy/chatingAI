# 可答性判定：提示词 / 判定调用 / 判定策略 的唯一来源。

import json
import os
import re

import requests

ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
_http = requests.Session()

# 判定器只给看生成器实际用到的 top-k 块
JUDGE_TOP_K = 3

CAN = "能答"
CAN_NO_EVID = "能答-无据"
CAN_BAD_EVID = "能答-无效据"
CAN_MAPPED = "能答-按条号映射"
CANNOT = "不能答"
UNSURE = "拿不准"
PARSE_FAIL = "解析失败"

# 判定能通过的档位（backend 据此放行）；其余档一律视为「拒答」。
PASS_VERDICTS = (CAN, CAN_MAPPED)

REFUSAL_MESSAGE = "根据现有资料，无法回答该问题。"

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

CLAUSE_RE = re.compile(r"第[一二三四五六七八九十百零〇]{1,8}条")


def as_block(item):
    """把检索返回的一项规整成判定器可见的块结构。"""
    return {"content": item["content"],
            "chunk_no": int(item["chunk_no"]),
            "source": item.get("source", "unknown")}


def build_user_lines(question, blocks):
    """拼判定请求的 user 内容。"""
    lines = ["候选条文块："]
    for b in blocks:
        lines.append(f"[块{b['chunk_no']}] {b['content']}")
    lines.append("")
    lines.append(f"问题：{question}")
    lines.append("")
    lines.append("请按 system 规定的 JSON 格式输出判定，只输出 JSON。")
    return "\n".join(lines)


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


def parse_verdict(content, blocks):
    """解析判定器 JSON 输出，返回 (档位, 块号列表, reason)。

    档位与 eval_answerability 的归类和 backend 的放行判定共用同一套；
    backend 放行只看 PASS_VERDICTS，评测把其余档位计入「拦下/误拒」。
    """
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


def call_llm_judge(question, blocks):
    """调 GLM-4-Flash 判定：候选块能否直接回答该问题。

    返回 (档位, 块号列表, reason, 原始响应)。HTTP 非 200 / 无法登录时抛异常，由调用方决定是放行还是拒答
    """
    api_key = os.getenv("ZHIPU_API_KEY")
    if not api_key:
        raise RuntimeError("ZHIPU_API_KEY 未设置，无法调用 GLM-4-Flash")

    payload = {
        "model": "glm-4-flash",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_lines(question, blocks)},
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
    verdict, refs, reason = parse_verdict(content, blocks)
    return verdict, refs, reason, content


def should_refuse_verdict(verdict):
    """按判定档位决定线上是否拒答（不调生成模型）。

    解析失败 → 放行；其余非 PASS 档（不能答/拿不准/能答无据/能答无效据）
    → 拒答。评测口径的差异点：eval 把「解析失败」和「检索返回空」也计入拦下，线上解析失败必须放行。
    """
    return verdict != PARSE_FAIL and verdict not in PASS_VERDICTS
