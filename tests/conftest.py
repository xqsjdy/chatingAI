import pytest
import os
import time

@pytest.fixture
def base_url():
    return "http://127.0.0.1:8000"

@pytest.fixture
def unique_sessionid():
    return f"test_{int(time.time()*1000)}_{os.getpid()}"


