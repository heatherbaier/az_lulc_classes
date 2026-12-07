import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


class FakeResponse:
    def __init__(self, payload, url="https://example.org", redirect_to=None):
        self.payload = payload
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self.url = url
        self.is_redirect = redirect_to is not None
        self.headers = {"location": redirect_to} if redirect_to else {}

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class Redirect:
    """Queue this in a FakeSession to simulate a 302 to `location`."""

    def __init__(self, location):
        self.location = location


class FakeSession:
    """Returns canned payloads in order and records requested URLs/params."""

    def __init__(self, *payloads):
        self.payloads = list(payloads)
        self.calls = []

    def get(self, url, params=None, timeout=None, allow_redirects=True):
        self.calls.append((url, dict(params) if params else None))
        payload = self.payloads.pop(0)
        if isinstance(payload, Redirect):
            return FakeResponse("", url=url, redirect_to=payload.location)
        return FakeResponse(payload, url=url)


@pytest.fixture
def load_fixture():
    return lambda name: json.loads((FIXTURES / name).read_text())


@pytest.fixture
def fixtures_dir():
    return FIXTURES


@pytest.fixture(autouse=True)
def tmp_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AZCORPUS_DATA", str(tmp_path / "data"))
    return tmp_path / "data"
