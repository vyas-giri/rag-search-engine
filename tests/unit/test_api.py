"""FastAPI tests: the real app and graph wiring, with a scripted LLM and retriever."""

import json

import pytest
from fastapi.testclient import TestClient

from src.agents import prompts
from src.agents.graph import build_graph
from src.agents.schemas import Answer, GradeResult, RewrittenQuery, RouteDecision
from src.api.main import create_app
from tests.fakes import FakeLLM, FakeRetriever, retrieve_route


def happy_llm():
    return FakeLLM({
        RouteDecision: [retrieve_route()],
        GradeResult: [GradeResult(relevant_ids=[1])],
        Answer: [Answer(answer="Try Paddington.", cited_ids=[1])],
    })


def make_client(llm, retriever=None):
    graph = build_graph(llm=llm, retriever=retriever or FakeRetriever([1, 2, 3]))
    return TestClient(create_app(graph=graph))  # use as a context manager to run lifespan


def sse_events(text: str) -> list[tuple[str, dict]]:
    """Parse an SSE body into (event, data) pairs."""
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields.get("event"), json.loads(fields["data"])))
    return events


def test_health():
    with make_client(FakeLLM()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_chat_returns_answer_citations_and_path():
    with make_client(happy_llm()) as client:
        body = client.post("/chat", json={"question": "bear movies"}).json()

    assert body["answer"] == "Try Paddington."
    assert body["citations"] == [
        {"id": 1, "title": "Paddington", "snippet": "A bear from Peru loves marmalade."}
    ]
    assert body["path"] == ["route", "retrieve", "grade", "generate"]
    assert body["rewrites"] == 0 and body["latency_ms"] >= 0


def test_chat_direct_route_has_no_citations():
    llm = FakeLLM({RouteDecision: [RouteDecision(route="direct", reason="greeting")]})
    with make_client(llm) as client:
        body = client.post("/chat", json={"question": "hi"}).json()
    assert body["path"] == ["route", "respond_direct"] and body["citations"] == []


def test_chat_insufficient_when_nothing_relevant():
    llm = FakeLLM({
        RouteDecision: [retrieve_route()],
        GradeResult: [GradeResult(relevant_ids=[])] * 3,
        RewrittenQuery: [
            RewrittenQuery(query=f"q{i}")
            for i in range(2)
        ],
    })
    with make_client(llm, FakeRetriever([3], [3], [3])) as client:
        body = client.post("/chat", json={"question": "underwater chess"}).json()
    assert body["answer"] == prompts.INSUFFICIENT_ANSWER
    assert body["rewrites"] == 2 and body["path"][-1] == "insufficient"


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_chat_rejects_invalid_questions(question):
    with make_client(FakeLLM()) as client:
        assert client.post("/chat", json={"question": question}).status_code == 422


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_stream_rejects_invalid_questions(question):
    with make_client(FakeLLM()) as client:
        assert client.get("/chat/stream", params={"question": question}).status_code == 422


def test_stream_sends_steps_in_order_then_answer():
    with make_client(happy_llm()) as client:
        response = client.get("/chat/stream", params={"question": "bear movies"})

    assert response.headers["content-type"].startswith("text/event-stream")
    events = sse_events(response.text)
    assert [e for e, _ in events] == ["step"] * 4 + ["answer"]
    assert [d["node"] for e, d in events if e == "step"] == ["route", "retrieve", "grade", "generate"]
    answer = events[-1][1]
    assert answer["answer"] == "Try Paddington." and answer["citations"][0]["id"] == 1


def test_stream_reports_failure_as_event():
    class BrokenRetriever:
        def retrieve(self, query, k=5):
            raise RuntimeError("qdrant down")

    llm = FakeLLM({RouteDecision: [retrieve_route()]})
    with make_client(llm, BrokenRetriever()) as client:
        events = sse_events(client.get("/chat/stream", params={"question": "bears"}).text)
    assert events[0] == ("step", {"node": "route"})
    assert events[-1][0] == "failed" and "message" in events[-1][1]


def test_cors_allows_configured_web_origin():
    with make_client(FakeLLM()) as client:
        response = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
