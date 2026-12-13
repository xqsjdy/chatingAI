from pathlib import Path

import pytest
import requests

TEST_FILES = Path(__file__).parent / "test_files"


@pytest.mark.e2e
def test_upload_txt(base_url, unique_sessionid):
    with open(TEST_FILES / "test_doc.txt", "rb") as f:
        resp = requests.post(f"{base_url}/upload",
                             files={"file": ("test_doc.txt", f, "text/plain")})
        assert resp.status_code == 200
        assert "message" in resp.json()