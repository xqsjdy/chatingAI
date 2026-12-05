"""重排层：在向量检索 top-N 候选上做 cross-encoder 重排。

职责边界
  - 只做重排：把候选集按重排分数降序截断到 top_n，返回**原四字段 dict**，
    score 恒等于向量相似度，绝不被重排分数替换。
  - 候选集：向量检索返回的 top-30（本集 gold 最大 rank=20，30 是给延迟留的
    余量，不是给分数留的；分数靠重排器去分，候选宽度只买时间）。
  - 候选为空时直接返回空列表，不进模型。

模型加载
  - 懒加载单例（与 embedding 模型同款模式），首次调用才 load；
  - 显式 device="cpu" 并断言参数在 cpu，不依赖 CUDA_VISIBLE_DEVICES
    （它必须在 import torch 之前生效，temp1.py 漏这一步才崩到 sm_61）；
  - HF_OFFLINE 由调用方/脚本在 import torch 之前设置；本模块不擅自开关。

开关
  - RERANK_DISABLED=1：rerank 变成恒等（保持原顺序、截断到 top_n），不加载
    模型、不联网。CI 与测试用它保证不下载模型。恒 etc 只是"不重排"，截断语义保留。
"""

import os

# 重排模型：本地目录（已在 scripts/dl_reranker.py 校验存在）。
RERANK_MODEL = r"E:\chatingAI\models\bge-reranker-base"

# 恒等开关：CI / 测试设 RERANK_DISABLED=1 时，不加载模型，原序截断。
RERANK_DISABLED = os.environ.get("RERANK_DISABLED") == "1"

# 向量候选宽度（不是给分数留的余量，报告里要写清这个取舍）。
RERANK_CANDIDATES = 30

# 长度守卫阈值：query+doc 字符估超此值即打 warning（防止 chunk_size 调大后
# cross-encoder 静默截掉尾部——截掉的恰好是结论句）。
MAX_SEQ_TOKENS = 510

_encoder = None
_warn_count = 0


def _load_encoder():
    """加载 CrossEncoder 到 CPU。加载失败必须 raise，禁止静默降级成不重排。"""
    global _encoder
    from sentence_transformers import CrossEncoder
    import torch

    ce = CrossEncoder(RERANK_MODEL, device="cpu")
    # 显式断言 device，不依赖 CUDA_VISIBLE_DEVICES
    assert str(next(ce.model.parameters()).device) == "cpu", "reranker 必须在 CPU 上运行"
    _encoder = ce
    return ce


def get_encoder():
    """懒加载单例：首次调用才 load。RERANK_DISABLED 下不能触模型，直接 raise。"""
    global _encoder
    if RERANK_DISABLED:
        raise RuntimeError("RERANK_DISABLED=1 时不加载 reranker（生产调用方不应触到它）")
    if _encoder is None:
        _encoder = _load_encoder()
    return _encoder


def compute_scores(query: str, chunks: list) -> list:
    """对 (query, 每个候选块) 跑重排器，返回与 chunks 对齐的原始分数列表。

    作为可测缝：纯函数测试 monkeypatch 这个函数注入假分数，不加载真模型。
    """
    global _warn_count
    enc = get_encoder()
    pairs = []
    for c in chunks:
        if len(query) + len(c["content"]) > MAX_SEQ_TOKENS:
            _warn_count += 1
            print(f"[rerank warn] query+doc 超过 {MAX_SEQ_TOKENS} 字，可能被截掉结论句: "
                  f"{c['content'][:20]!r}")
        pairs.append((query, c["content"]))
    logits = enc.predict(pairs)
    return [float(x) for x in logits]


def _select_top(chunks: list, scores: list, top_n: int) -> list:
    """按分数降序取前 top_n，返回顺序。只重排 dict 引用，不改任意字段。"""
    ranked = sorted(zip(chunks, scores), key=lambda z: z[1], reverse=True)
    return [c for c, _ in ranked[:top_n]]


def rerank(query: str, chunks: list, top_n: int) -> list:
    """对候选集重排并截断。返回仍是原四字段 dict，score=向量相似度不被替换。

    候选为空 -> 返回空列表，不进模型。
    RERANK_DISABLED=1 -> 恒等（原顺序 + 截断到 top_n），不加载模型。
    """
    if not chunks:
        return []
    if RERANK_DISABLED:
        return chunks[:top_n]
    scores = compute_scores(query, chunks)
    return _select_top(chunks, scores, top_n)


def rerank_stats() -> dict:
    """诊断辅助：本次进程里超长守卫命中的次数。"""
    return {"warn_count": _warn_count}
