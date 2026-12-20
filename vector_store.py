import os
import json
import hashlib
import unicodedata
import time
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# 嵌入模型名：全仓库唯一定义处，构造 embeddings 与 manifest 校验都引用它。
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
# manifest 文件名，与 chroma.sqlite3 同级，记录建库时的度量与嵌入模型。
MANIFEST_NAME = "kb_manifest.json"

# 相似度阈值：低于该值的检索块不返回。当前为占位值，待评测集标定。
SIMILARITY_THRESHOLD = 0.5
# 单 block 字数上限（bge-small-zh 上限 512 token，中文约 1 字≈1 token，留余量）
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50
# 持久化目录默认值；可用环境变量 KB_DIR 覆盖（测试时指向临时目录实现隔离）
DEFAULT_PERSIST_DIR = "./chroma_db"

_store = None
_store_dir = None

# 嵌入模型就绪状态（预热专用）：_embeddings 持有 init 构造的实例，
# _embed_ready 在 warm_embedding() 真正跑过一次 embed_query 后才置真（触发真实加载）。
# 全部 best-effort：加载失败只留日志/计数，不许让 init 失败。
_embeddings = None
_embed_ready = False
_embed_load_ms = 0.0


class VectorStoreNotReady(RuntimeError):
    """向量库尚未初始化即被访问时抛出。"""


def _ensure_compatible(persist_dir: str) -> None:
    """校验已存在向量库与当前模型/度量兼容；不兼容报错提示删库重建，库不存在则写入 manifest。

    通过文件系统判定，不触碰 vs._collection 或任何私有属性：
      - 库已存在（persist_dir 里有 chroma.sqlite3）→ 必须存在 kb_manifest.json，
        且 hnsw:space == "cosine"、embedding_model == EMBEDDING_MODEL，否则 RuntimeError；
      - 库不存在 → 写入 {"schema":1, "hnsw:space":"cosine", "embedding_model":MODEL}。
    """
    db_file = os.path.join(persist_dir, "chroma.sqlite3")
    manifest_file = os.path.join(persist_dir, MANIFEST_NAME)
    if os.path.exists(db_file):
        if not os.path.exists(manifest_file):
            raise RuntimeError(
                "现有向量库缺少 kb_manifest.json（可能是旧版建库）。"
                f"请删除持久化目录 {persist_dir} 后重建。"
            )
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("hnsw:space") != "cosine" or manifest.get("embedding_model") != EMBEDDING_MODEL:
            raise RuntimeError(
                "现有向量库与当前模型/度量不兼容（manifest 记录的是 "
                f"hnsw:space={manifest.get('hnsw:space')!r}, model={manifest.get('embedding_model')!r}）。"
                "hnsw:space/嵌入模型只能在首次建库时指定。"
                f"请删除持久化目录 {persist_dir} 后重建。"
            )
    else:
        os.makedirs(persist_dir, exist_ok=True)
        manifest = {"schema": 1, "hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL}
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)


def get_store():
    """惰性获取全局向量库实例；未初始化时抛出，避免隐式加载模型。"""
    if _store is None:
        raise VectorStoreNotReady("向量库尚未初始化，请先调用 init_vector_store(或等待 /health 就绪)")
    return _store


PREWARM_TEXT = "预热"


def warm_embedding() -> bool:
    """预热嵌入模型：跑一次固定短句的 embed_query，把模型加载时间挪到 init 档。

    best-effort：任何失败只打日志并返回 False，绝不抛异常、绝不让 init 失败。
    成功则记录加载耗时，并将 _embed_ready 置 True（rerank_stats 暴露）。
    延迟加载：模型对象在 init 时构造但不下载，真正加载发生在首次 embed_query。
    """
    global _embed_ready, _embed_load_ms
    if _embeddings is None:
        return False
    try:
        t0 = time.perf_counter()
        _embeddings.embed_query(PREWARM_TEXT)
        _embed_load_ms = (time.perf_counter() - t0) * 1000
        _embed_ready = True
        print(f"[warm] embedding 就绪 load_ms={_embed_load_ms:.1f}")
        return True
    except Exception as e:
        print(f"[warm] embedding 预热失败，跳过（best-effort）: {type(e).__name__}: {str(e)[:120]}")
        return False


def embedding_stats() -> dict:
    """嵌入模型就绪状态（供 rerank_stats 暴露）：ready / load_ms。"""
    return {"ready": _embed_ready, "load_ms": _embed_load_ms}


def init_vector_store(persist_dir: str = None):
    """初始化向量库（幂等）。传入新 persist_dir 会重新加载，模型对象复用。

    初始化成功后触发一次模型预热（best-effort）：嵌入模型与重排器各一次，
    各打一条带耗时的日志。两处失败都只打日志，绝不抛异常——预热失败不允许拖垮 init。
    """
    global _store, _store_dir, _embeddings
    persist_dir = persist_dir or os.getenv("KB_DIR", DEFAULT_PERSIST_DIR)

    # 已初始化且目录未变时直接复用，避免重复加载 95MB 模型
    if _store is not None and _store_dir == persist_dir:
        return _store

    # 校验/写入 manifest（只走文件系统，不触碰 vs 私有属性）
    _ensure_compatible(persist_dir)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vs = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    _store = vs
    _store_dir = persist_dir
    _embeddings = embeddings

    # 预热只在 init 成功路径触发，不进模块 import（否则 CI / eval 一 import 就加载模型）。
    # 两处都 best-effort：失败只打日志，不许让 init 失败。
    warm_embedding()
    import rerank
    rerank.warm_reranker()

    return _store


def reset_store():
    """清空全局 store 引用（不销毁底层模型对象），测试隔离用。"""
    global _store, _store_dir, _embeddings, _embed_ready, _embed_load_ms
    _store = None
    _store_dir = None
    _embeddings = None
    _embed_ready = False
    _embed_load_ms = 0.0


def _chunk_hash(source: str, idx: int, chunk: str) -> str:
    """按 (来源 + 序号 + 内容前 60 字) 计算稳定 ID，保证同内容重传幂等。"""
    key = f"{source}:{idx}:{chunk[:60]}".encode("utf-8")
    return hashlib.md5(key).hexdigest()


def normalize_source(name: str) -> str:
    """source 的**唯一**归一化入口，避免在调用方/读取方各自推导造成歧义。

    顺序固定：NFC 归一化 → lower → strip。
      - NFC 不能省：macOS 上传的中文文件名常是 NFD，字节不同会导致按 source 的
        get(where=) 匹配失败——症状与“临时名当 source”一模一样但更难查。
      - lower + strip：把 "A.PDF " / "a.pdf" 视为同一文档（同名覆盖语义）。
    """
    return unicodedata.normalize("NFC", name).lower().strip()


def parse_document(path: str, file_type: str) -> str:
    """解析文件为文本。PDF/TXT 分支解析 + 整篇文本为空的拦截。

    异常类型与抛出位置保持原样：PDF 解析失败透传 ValueError（EmptyFileError /
    PdfReadError 等被原 except 转成 ValueError，不新增包装），file_type 不在白名单
    抛 ValueError。整篇文本为空时返回 ""（短路，不再走切块/入库，等价于原 (0, 0)
    拦截的下沉）。
    """
    if file_type == "pdf":
        # 只捕获“读不了 PDF 内容”的三类业务错误（坏/空/未解密）→ 转 ValueError（/upload 判 422）；
        # 其余异常（解析器自身 bug、IO 之外的意外）不 catch，让它们继续冒泡为 500，绝不吞 Exception。
        from pypdf.errors import EmptyFileError, PdfReadError, FileNotDecryptedError
        try:
            reader = PdfReader(path)
            # extract_text() 对空页/扫描页可能返回 None，逐页补 or "" 防止崩溃
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except (EmptyFileError, PdfReadError, FileNotDecryptedError) as e:
            raise ValueError(f"PDF 无法解析（空文件/损坏/未解密）：{e}")
    elif file_type == "txt":
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        raise ValueError("不支持的文件类型")

    if not text.strip():
        # 空文档/扫描版 PDF：不调用 add_texts（会报错），返回空串短路径
        return ""

    return text


def split_document(text: str) -> list[str]:
    """把文本切块并过滤空白块。splitter 构造位置保持原样（chunk_size/overlap 原值）。"""
    if not text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = splitter.split_text(text)
    # 过滤空白块（切分可能产生纯空白段落）
    chunks = [c.strip() for c in chunks if c.strip()]

    return chunks


def store_chunks(chunks: list[str], source: str) -> tuple[int, int]:
    """入库 + 差集删除，返回 (新增块数, 移除旧块数)。normalize_source 只在函数开头调用。"""
    # 空块短路必须位于 normalize_source 与任何副作用之前：
    # 若带着空 new_ids 走差集删除，会删掉同 source 的全部旧块（数据丢失级回归）。
    if not chunks:
        return 0, 0

    source = normalize_source(source)
    vs = get_store()

    # source 已由必填参数传入（在函数头部归一化）；不得再用 basename(file_path) 推导——
    # 那会把随机临时路径名当成 source，导致“同名覆盖/差集删除/source 溯源”全部失效。
    # 新块：id 基于 (来源, 序号, 内容前 60 字) 的哈希，内容不变则 id 稳定（同内容重传幂等）
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
    ids = [_chunk_hash(source, i, c) for i, c in enumerate(chunks)]

    vs.add_texts(chunks, ids=ids, metadatas=metadatas)

    # 差集删除：同一 source 更新时，旧块若不在本次新 ids 里则删除，避免旧内容残留。
    # 注：langchain_chroma 的 delete 只接受 ids，不接受 where=，所以先 get(where=...) 取旧 ids。
    existing = vs.get(where={"source": source}, include=[])
    old_ids = existing.get("ids", []) or []
    new_ids_set = set(ids)
    stale = [old for old in old_ids if old not in new_ids_set]
    if stale:
        vs.delete(ids=stale)

    return len(chunks), len(stale)


def add_document(file_path: str, file_type: str, source: str) -> tuple[int, int]:
    """解析文件并写入向量库，返回 (新增块数, 移除旧块数)。空文档返回 (0, 0)。"""
    text = parse_document(file_path, file_type)
    chunks = split_document(text)
    return store_chunks(chunks, source)


def search_relevant_chunks(query: str, k: int = 3, threshold: float = SIMILARITY_THRESHOLD,
                           timing: dict | None = None):
    """返回 list[dict]，每项四字段 {content, source, chunk_no, score}，score=1-distance，低于阈值过滤。

    timing 为 None 时零成本路径，什么都不写；
    retrieve_ms = 向量检索（含 query embedding）+ threshold 过滤与组装；
        early return 也写 timing：retrieve_ms 取实际已耗，rerank_ms 记 0.0
    chunk_no = metadata["chunk_index"] + 1（库里 0 起，用户看到"第 N 块"从 1 起）。
    用下标取，不给默认值：老块缺 chunk_index 无法溯源，默认值会让所有老块
    都显示"第 1 块"，全是错的还不报错。缺键直接抛错，提示删库重建。
    用 similarity_search_with_score 取原始 distance（cosine 空间），
    不依赖 relevance_scores（不同 langchain 版本换算不一致）。

    候选宽度：向量检索取 rerank.RERANK_CANDIDATES(30) 再交给 rerank 取 top_n=k。
    30 是本集 gold 最大 rank=20 之上留的延迟余量（不是给分数留的）：
    候选宽度只买"重排器能看到正确答案的机会"，分数排序完全交给重排器。
    RERANK_DISABLED=1 时 rerank 恒等（原序截断 top_n），CI/测试用，不加载模型。
    候选为空时直接返回空列表，不进重排器。
    """
    if _store is None:
        raise VectorStoreNotReady(
            "向量库未初始化，请先调 init_vector_store；如果你看到的是空列表而不是这个异常，"
            "说明有地方把这个异常吞了")
    # 候选集固定取 rerank.RERANK_CANDIDATES，不再由 k 决定候选宽度；
    # k 只决定最终 return 的 top_n。
    import rerank

    t0 = time.perf_counter()
    docs = _store.similarity_search_with_score(query, k=rerank.RERANK_CANDIDATES)
    t1 = time.perf_counter()
    results = []
    for doc, distance in docs:
        score = 1 - distance
        if score < threshold:
            continue
        try:
            chunk_no = doc.metadata["chunk_index"] + 1
        except KeyError:
            raise RuntimeError(
                "库内块缺少 chunk_index，无法生成引用，请删除 chroma_db 后重新入库")
        results.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "chunk_no": chunk_no,
            "score": score,
        })
    if not results:
        if timing is not None:
            timing["retrieve_ms"] = (t1 - t0) * 1000
            timing["rerank_ms"] = 0.0  # 重排被跳过，显式写 0.0：字段缺失有歧义
        return []
    t2 = time.perf_counter()
    ranked = rerank.rerank(query, results, top_n=k)
    t3 = time.perf_counter()
    if timing is not None:
        timing["retrieve_ms"] = (t1 - t0) * 1000
        timing["rerank_ms"] = (t3 - t2) * 1000
    return ranked
