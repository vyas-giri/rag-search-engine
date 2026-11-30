"""Rate limiter tests with a fake clock, plus the 429 wiring in the API."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.agents.graph import build_graph
from src.api.limits import RateLimiter
from src.api.main import create_app
from tests.fakes import FakeLLM, FakeRetriever


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_per_ip_limit_resets_after_a_minute():
    clock = Clock()
    limiter = RateLimiter(per_ip_per_minute=2, global_per_day=0, clock=clock)
    limiter.check("a"); limiter.check("a")
    with pytest.raises(HTTPException) as exc:
        limiter.check("a")
    assert exc.value.status_code == 429
    limiter.check("b")  # other clients are unaffected
    clock.now = 60
    limiter.check("a")


def test_global_daily_cap():
    clock = Clock()
    limiter = RateLimiter(per_ip_per_minute=0, global_per_day=3, clock=clock)
    for ip in "abc":
        limiter.check(ip)
    with pytest.raises(HTTPException):
        limiter.check("d")
    clock.now = 86_400
    limiter.check("d")


def test_api_returns_429_before_running_the_agent():
    llm = FakeLLM()  # nothing scripted: any LLM call would fail the test
    limiter = RateLimiter(per_ip_per_minute=1, global_per_day=0)
    limiter.check("testclient")  # TestClient's client host; its one request is used up
    app = create_app(graph=build_graph(llm=llm, retriever=FakeRetriever()), limiter=limiter)
    with TestClient(app) as client:
        stream = client.get("/chat/stream", params={"question": "bears"})
        chat = client.post("/chat", json={"question": "bears"})
    assert stream.status_code == chat.status_code == 429
    assert "Retry-After" in stream.headers
    assert llm.calls == []
