import logging, os, time
from collections.abc import Iterable
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from src.agents.graph import build_graph, run_agent, run_config
from src.api.limits import RateLimiter, client_ip
from src.observability import tracing

logger = logging.getLogger(__name__)
# At least one non-space character, so "   " is rejected with 422 instead of failing later.
QUESTION = dict(min_length=1, max_length=500, pattern=r"\S")

class ChatRequest(BaseModel):
    question: str = Field(**QUESTION)

class Citation(BaseModel):
    id: int
    title: str
    snippet: str

class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    path: list[str]
    final_query: str | None = None
    rewrites: int = 0
    latency_ms: float

def to_response(state: dict, started: float) -> ChatResponse:
    return ChatResponse(
        answer=state.get("answer", ""),
        citations=[Citation(id=d["id"], title=d["title"], snippet=d["description"][:240])
                   for d in state.get("citations", [])],
        path=state.get("path", []),
        final_query=state.get("query"),
        rewrites=state.get("rewrites", 0),
        latency_ms=(time.perf_counter() - started) * 1000,
    )

def create_app(graph=None, limiter: RateLimiter | None = None) -> FastAPI:
    limiter = limiter or RateLimiter(
        per_ip_per_minute=int(os.environ.get("RATE_LIMIT_PER_MINUTE", "10")),
        global_per_day=int(os.environ.get("RATE_LIMIT_PER_DAY", "500")),
    )

    def rate_limit(request: Request) -> None:  # runs before the handler, so 429 is a real status
        limiter.check(client_ip(request))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.graph = graph if graph is not None else build_graph()
        yield
        tracing.flush()  # send any buffered traces on shutdown

    app = FastAPI(title="Movie RAG Agent", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.environ.get("WEB_ORIGINS", "http://localhost:3000").split(","),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
    def chat(req: ChatRequest, request: Request):
        started = time.perf_counter()
        return to_response(run_agent(request.app.state.graph, req.question, run_name="chat"), started)

    @app.get("/chat/stream", response_class=EventSourceResponse, dependencies=[Depends(rate_limit)])
    def chat_stream(request: Request,
                    question: str = Query(**QUESTION)) -> Iterable[ServerSentEvent]:
        started = time.perf_counter()
        state: dict = {"path": []}
        try:
            for update in request.app.state.graph.stream(
                {"question": question.strip()},
                config=run_config("chat_stream"),
                stream_mode="updates",
            ):
                for node, delta in update.items():
                    state["path"].append(node)
                    state.update({k: v for k, v in delta.items() if k != "path"})
                    yield ServerSentEvent(data={"node": node}, event="step")
        except Exception:
            # Headers are already sent, so report the failure as an event instead of a 500.
            # (Not named "error": that collides with EventSource's built-in connection error.)
            logger.exception("agent stream failed")
            yield ServerSentEvent(data={"message": "The agent failed. Please try again."}, event="failed")
            return
        yield ServerSentEvent(data=to_response(state, started).model_dump(), event="answer")

    return app

app = create_app()
