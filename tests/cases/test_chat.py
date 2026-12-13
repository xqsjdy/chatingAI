import requests
import pytest


@pytest.mark.e2e
def test_chat_returns_reply(base_url, unique_sessionid):
    resp = requests.post(f"{base_url}/chat",
                         json={"session_id": "test_001", "message": "你好"})
    assert resp.status_code == 200
    assert "reply" in resp.json()


@pytest.mark.e2e
@pytest.mark.parametrize("invalid_body", [
    {"session_id": "test_001"},
    {"message": "你好"},

])

def test_chat_invalid_params(base_url, unique_sessionid, invalid_body):
    resp = requests.post(f"{base_url}/chat", json=invalid_body)
    assert resp.status_code == 422

@pytest.mark.e2e
def test_chat_empyt_message(base_url, unique_sessionid):
    resp = requests.post(f"{base_url}/chat", json={"session_id": "test_001", "message": ""})
    assert resp.status_code == 400
    assert "消息不能为空" in resp.json()["detail"]