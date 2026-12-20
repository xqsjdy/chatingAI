# 重排层：在向量检索 top-N 候选上做 cross-encoder 重排。

import os
import time

# 重排模型目录的环境变量名：优先于默认值，便于换机器不写死路径。
RERANK_MODEL_DIR_ENV = "RERANK_MODEL_DIR"


def resolve_model_dir() -> str:
    """返回重排模型目录。不加载模型，纯路径解析，便于测试。

    - 设置了 RERANK_MODEL_DIR 环境变量 → 用该值（首次加载前生效：get_encoder
      有 _encoder 缓存，加载成功后改 env 不会重载）；
    - 否则默认项目根目录下的 models/bge-reranker-base
      （项目根 = rerank.py 所在目录的上一级，不依赖 CWD）。
    """
    env = os.environ.get(RERANK_MODEL_DIR_ENV)
    if env:
        return env
    # 锚点法求项目根：从本文件所在目录逐级向上，第一个含 backend.py 的目录即项目根。
    # 数 dirname 层数的写法（dirname(dirname(__file__))）在文件被移动时会静默算错，
    # 且测试一旦照抄同一公式会一起绿——改用“找标记文件”的锚点，移动后依然成立。
    anchor = os.path.abspath(__file__)
    probe = os.path.dirname(anchor)
    while True:
        if os.path.exists(os.path.join(probe, "backend.py")):
            return os.path.join(probe, "models", "bge-reranker-base")
        parent = os.path.dirname(probe)
        if parent == probe:  # 已到磁盘根（父目录==自身），再往上是循环
            raise RuntimeError(
                "resolve_model_dir: 从 %r 向上逐级未找到含 backend.py 的项目根，"
                "请确认 backend.py 与 rerank.py 位于同一仓库。" % anchor)
        probe = parent


# 恒等开关：CI / 测试设 RERANK_DISABLED=1 时，不加载模型，原序截断。
RERANK_DISABLED = os.environ.get("RERANK_DISABLED") == "1"

# 向量候选宽度
RERANK_CANDIDATES = 30

# 长度守卫阈值：query+doc 字符估超此值即打 warning
MAX_SEQ_TOKENS = 510

_encoder = None
_warn_count = 0

# 预热状态：_loaded 在 warm_reranker() 成功触发 get_encoder() 后置 True；
# _load_ms 记录那次触发包含的模型加载耗时（首次 get_encoder 同时是 load）。
_loaded = False
_load_ms = 0.0


PREWARM_TEXT = "预热"


def _load_encoder():
    """加载 CrossEncoder 到 CPU"""
    global _encoder
    from sentence_transformers import CrossEncoder
    import torch

    # 加载时现场解析路径：支持首次加载前改 env 指定模型目录。
    ce = CrossEncoder(resolve_model_dir(), device="cpu")
    # 显式断言 device，不依赖 CUDA_VISIBLE_DEVICES
    assert str(next(ce.model.parameters()).device) == "cpu", "reranker 必须在 CPU 上运行"
    _encoder = ce
    return ce


def warm_reranker() -> bool:
    """预热重排器：触发 get_encoder() 完成真实模型加载，把 load 时间挪出首个请求。

    best-effort：任何失败只打日志并返回 False，绝不抛异常、绝不让 init 失败。
    成功则记录本次加载耗时，并置 _loaded=True（rerank_stats 暴露）。
    RERANK_DISABLED 下 get_encoder 会 raises —— 这里按 best-effort 吞掉打日志。
    """
    global _loaded, _load_ms
    try:
        # 计时必须覆盖 get_encoder()：首次调用里才是 load（_load_encoder → CrossEncoder 构造）。
        t0 = time.perf_counter()
        enc = get_encoder()
        _load_ms = (time.perf_counter() - t0) * 1000
        enc.predict([(PREWARM_TEXT, PREWARM_TEXT)], batch_size=1)
        _loaded = True
        print(f"[warm] reranker 就绪 load_ms={_load_ms:.1f}")
        return True
    except Exception as e:
        print(f"[warm] reranker 预热失败，跳过（best-effort）: {type(e).__name__}: {str(e)[:120]}")
        return False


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
    """诊断辅助：重排器加载状态 + 嵌入模型就绪状态。

    - loaded / load_ms：重排器是否已预热加载、那次加载耗时（预热进 init 后，
      首个请求的 rerank_ms 不再被 3.8s 模型加载污染，这是稳态读数的来源保证）。
    - warn_count：本次进程里超长守卫命中的次数。
    - embedding：嵌入模型就绪状态（ready / load_ms），来自 vector_store.warm_embedding。
      延迟 import：vector_store 在函数内引 rerank（search_relevant_chunks 里局部 import），
      这里反向取 embedding 状态同样延迟，不形成顶层循环依赖。
    """
    import vector_store

    return {
        "loaded": _loaded,
        "load_ms": _load_ms,
        "warn_count": _warn_count,
        "embedding": vector_store.embedding_stats(),
    }
