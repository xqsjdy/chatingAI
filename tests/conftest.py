import os
# P0-2：新克隆仓库缺 .env 时，pytest 不得在 collection 阶段崩。
# 必须在 import backend（其顶层会检查 ZHIPU_API_KEY 并 raise）之前就垫一个假 key，
# 否则无 .env 的环境里测试收集阶段直接 fail。只影响测试，不改生产 backend.py 的 fail-fast。
os.environ.setdefault("ZHIPU_API_KEY", "test-key")
# P0-6: 重排层默认恒等。CI / 测试一律不走真实 reranker（1.1GB 模型），
# 且禁止下载。vector_store.search_relevant_chunks 内的 rerank.rerank 读到这个
# 变量为 1 时原序截断、不加载模型；test_rerank.py 用 monkeypatch 单独关掉它并
# 注入假分数来测纯排序逻辑。必须在 import vector_store / rerank 之前设置，
# 否则 rerank 模块级 RERANK_DISABLED 读到的是旧值。
os.environ.setdefault("RERANK_DISABLED", "1")
import sys
import tempfile
import time

import pytest
from fastapi.testclient import TestClient

import vector_store
import backend

# 让测试可 import eval 模块（run_eval 等纯逻辑，供 wilson/clamp/选档 单测）
# run_eval 使用与生产相同的 sys.path 技巧（把项目根挂进 path），这里把 eval/ 也挂上。
_EVAL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

# 在导入阶段就把 KB_DIR 指到临时目录：
# backend.vector_store 在 import 时就读取了持久化目录（PERSIST_DIR），
# 只有这里先设置环境变量，才能保证所有测试（含 lifespan 里的 init_vector_store）
# 都落在隔离目录，而不污染项目根目录的真实 chroma_db/。
os.environ["KB_DIR"] = tempfile.mkdtemp(prefix="test_kb_")


@pytest.fixture(scope="session")
def kb_dir():
    """返回当前 KB_DIR（test 隔离目录），供需要显式操作向量库的用例使用。"""
    return os.environ["KB_DIR"]


@pytest.fixture(scope="session")
def base_url():
    return "http://127.0.0.1:8000"


@pytest.fixture
def unique_sessionid():
    return f"test_{int(time.time()*1000)}_{os.getpid()}"


@pytest.fixture(scope="session")
def fresh_vector_store(kb_dir):
    """在隔离目录中初始化向量库，供不联网的 RAG 测试直接调用（无需启动服务）。"""
    vs = vector_store.init_vector_store(kb_dir)
    yield vs


@pytest.fixture
def mock_llm(monkeypatch):
    """mock 掉 backend.call_llm，让对话/RAG 测试不联网、不调用付费模型。

    默认返回一个固定的回复，RAG 上下文测试可在用例内覆盖为断言式实现。
    """

    def _fake_call_llm(messages):
        return "这是被 mock 的 LLM 回复（未调用真实模型）。"

    monkeypatch.setattr(backend, "call_llm", _fake_call_llm)
    return backend.call_llm


class _Engine:
    """把 backend 的网络/模型挂载点替换为本地实现（session 级）：不联网、不触发模型下载。

    仅保留两个「所有用例都不需要真实实现」的挂载：
      - init_vector_store → no-op（lifespan 里不会加载 95MB 的 bge 模型）
      - call_llm → 记录每次收到的完整 messages（供断言 system 拼接与截断）

    search_relevant_chunks **不属于这里**：test_low_score_chunk_filtered_by_threshold
    需要真函数 + 注入 fake collection 来验证阈值过滤，若在 session 级把它换成假函数，
    该用例走的就是假函数、根本不经过阈值判断。它改由 client fixture 的 function 级
    patch 提供（见 client），只在用 client 的用例作用域内生效，不污染直接调
    vector_store.search_relevant_chunks 的用例。
    """

    def __init__(self, mp):
        self.calls = []  # 每次 call_llm 收到的完整 messages
        mp.setattr(vector_store, "init_vector_store", lambda *a, **k: None)
        mp.setattr(backend, "call_llm", self._record_and_reply)

    def _record_and_reply(self, messages, **k):
        self.calls.append(list(messages))
        return "【mock回复】未调用真实模型"


@pytest.fixture(scope="session")
def engine():
    """session 级：整个测试过程只建一次，模型/网络挂载始终替换，跨用例复用。"""
    mp = pytest.MonkeyPatch()
    eng = _Engine(mp)
    yield eng
    mp.undo()


@pytest.fixture
def client(engine, request):
    """function 级：每个用 client 的用例独立建 TestClient + 独立 search patch。

    raise_server_exceptions=False：让 call_llm 异常路径以 HTTP 500 返回（而非由
    starlette 把内部异常抛给测试），使异常回滚用例能断言到真实响应码。

    search_relevant_chunks 只在**本用例作用域**内被替换为固定假返回（function 级
    patch，request.addfinalizer undo）：只有依赖 client 的用例才需要假检索，
    直接调 vector_store.search_relevant_chunks 的用例（如 test_low_score）不受污染。

    init_vector_store / call_llm 的 no-op 仍由 session 级 engine 提供（所有用例都不需要
    真实实现）；TestClient 每次重建 lifespan 里 init_vector_store 是 no-op，不加载模型。
    """
    backend.reset_store()
    mp = pytest.MonkeyPatch()
    mp.setattr(
        vector_store,
        "search_relevant_chunks",
        lambda *a, **k: [{"content": "检索到的参考内容。", "source": "test_doc.txt",
                         "chunk_no": 1, "score": 0.91}],
    )
    request.addfinalizer(mp.undo)
    with TestClient(backend.app, raise_server_exceptions=False) as c:
        yield c
    backend.reset_store()
