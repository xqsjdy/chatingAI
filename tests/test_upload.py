from pathlib import Path

import pytest
import requests

# P1-1：原第 4 行用了根绝对路径 r"/tests/test_files/test_doc.txt"，
# 在非 Linux/无法挂载 /tests 的环境必然 FileNotFoundError。
# 改为相对本文件（tests/test_upload.py → tests/ → tests/test_files/）的路径。
TEST_FILES = Path(__file__).parent / "test_files"


@pytest.mark.e2e
def test_upload_txt(base_url, unique_sessionid):
    with open(TEST_FILES / "test_doc.txt", "rb") as f:
        resp = requests.post(f"{base_url}/upload",
                             files={"file": ("test_doc.txt", f, "text/plain")})
        assert resp.status_code == 200
        assert "message" in resp.json()