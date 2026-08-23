import requests

def test_upload_txt(base_url,unique_sessionid):
    with open(r"E:\chatingAI\tests\test_files\test_doc.txt", 'rb') as f:
        resp = requests.post(f"{base_url}/upload",
                             files={'file': ("test_doc.txt", f,"text/plain")})
        assert resp.status_code == 200
        assert "message" in resp.json()