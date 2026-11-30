"""Scripted stand-ins for the LLM and retriever, shared by agent and API tests."""

from langchain_core.messages import AIMessage

from src.agents.schemas import RouteDecision

DOCS = {
    1: {"id": 1, "title": "Paddington", "description": "A bear from Peru loves marmalade."},
    2: {"id": 2, "title": "Brother Bear", "description": "A boy is turned into a bear."},
    3: {"id": 3, "title": "Jurassic Park", "description": "Dinosaurs escape a theme park."},
}


class FakeLLM:
    """Replays scripted structured outputs per schema and records every call.

    A scripted value may be an exception instance, which is raised instead.
    """

    def __init__(self, responses=None, direct_reply="Hi! I help you find movies."):
        self.responses = {schema: list(items) for schema, items in (responses or {}).items()}
        self.direct_reply = direct_reply
        self.calls = []

    def with_structured_output(self, schema, **_):
        llm = self

        class Bound:
            def invoke(self, messages):
                llm.calls.append((schema.__name__, messages))
                if not llm.responses.get(schema):
                    raise AssertionError(f"unexpected {schema.__name__} call")
                item = llm.responses[schema].pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return Bound()

    def invoke(self, messages):
        self.calls.append(("direct", messages))
        return AIMessage(self.direct_reply)


class FakeRetriever:
    """Returns the scripted id lists in order, one per call."""

    def __init__(self, *results):
        self.results = list(results)
        self.queries = []

    def retrieve(self, query, k=5):
        self.queries.append(query)
        ids = self.results.pop(0) if self.results else []
        return [dict(DOCS[i]) for i in ids][:k]


def retrieve_route():
    return RouteDecision(route="retrieve", reason="movie request")
