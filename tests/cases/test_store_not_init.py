import pytest

import vector_store


@pytest.fixture(autouse=True)
def _clean_store():
    """每条前先把 _store 打回 None，保证用例从"未初始化"状态开始。"""
    vector_store.reset_store()
    yield
    vector_store.reset_store()


@pytest.mark.smoke
def test_search_not_init_raises_not_ready():
    """_store 为 None 时调用必须抛 VectorStoreNotReady，而不是返回 []。"""
    assert vector_store._store is None, "前置：本轮从未初始化状态开始"
    with pytest.raises(vector_store.VectorStoreNotReady):
        vector_store.search_relevant_chunks(
            "餐厅后厨油烟太大被邻居投诉，归哪个部门管",
            k=3,
            threshold=vector_store.SIMILARITY_THRESHOLD,
        )
