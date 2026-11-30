# Agentic RAG Search Engine

[![CI](https://github.com/vyas-giri/rag-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/vyas-giri/rag-search-engine/actions/workflows/ci.yml)

**Live demo:** https://rag-search-engine-rosy.vercel.app (Next.js on Vercel →
FastAPI on Google Cloud Run → Qdrant Cloud). The API scales to zero, so the
first question after a quiet period takes ~30 s while the models load.

Movie discovery over a 5,000-film catalog, built up from keyword search to an
agentic RAG service. Current scope: BM25, dense, hybrid (RRF), cross-encoder
reranking, multimodal image search, and LLM generation via OpenRouter, with a
reproducible retrieval benchmark.

## Status

| Area | Status | Location |
|---|---|---|
| BM25, dense and hybrid (union RRF) retrieval | ✅ Done | `src/retrieval/` |
| Cross-encoder reranking | ✅ Done | `src/retrieval/reranker.py` |
| Retrieval metrics (P/R/MRR/nDCG, latency) + unit tests | ✅ Done | `src/evaluation/`, `tests/` |
| LLM generation, query rewriting, LLM reranking | 🧪 Experimental | `cli/lib/` |
| Multimodal (image → movie) search | 🧪 Experimental | `cli/lib/multimodal_search.py` |
| Qdrant vector store (dense chunks, grouped by movie) | ✅ Done | `src/retrieval/vector_store.py` |
| LangGraph agent (route → retrieve → grade → rewrite → generate) | ✅ Done | `src/agents/` |
| FastAPI service (SSE agent-step streaming) + Next.js chat UI | ✅ Done | `src/api/`, `web/` |
| RAGAS answer evaluation (dense RAG vs hybrid RAG vs agent) | ✅ Done | `eval/` |
| Langfuse tracing, rate limiting, Docker Compose, GitHub Actions CI | ✅ Done | `src/observability/`, `src/api/limits.py`, `Dockerfile`, `.github/` |

## Agent

A LangGraph workflow (a simplified Corrective RAG) that decides whether to
search, checks what it retrieved, rewrites weak queries, and answers only from
cited catalog records.

```mermaid
graph TD
  START([start]) --> route
  route -.->|movie request| retrieve
  route -.->|greeting / off-topic| respond_direct
  retrieve --> grade
  grade -.->|relevant docs| generate
  grade -.->|none, retries left| rewrite
  grade -.->|none, 2 rewrites used| insufficient
  rewrite --> retrieve
  generate --> END([end])
  respond_direct --> END
  insufficient --> END
```

| Node | What it does |
|---|---|
| `route` | LLM structured output (`retrieve` / `direct`); defaults to retrieve if the output is malformed |
| `retrieve` | Hybrid BM25 + Qdrant dense search with RRF (falls back to in-process dense if Qdrant is down) |
| `grade` | One LLM call grades all retrieved docs; ids the model invents are discarded |
| `rewrite` | Rewrites the search query toward plot terms; at most 2 rewrites |
| `generate` | Answers only from graded docs; citations not in the graded set are dropped, and an answer with no valid citation becomes an explicit "couldn't find" |
| `respond_direct` / `insufficient` | Small talk and off-topic replies; fixed no-result answer |

Guarantees enforced in code and covered by tests: every citation is a
retrieved, graded document; the rewrite loop is bounded (plus a LangGraph
recursion limit as a backstop); unsupported answers say so explicitly.

```bash
uv run python -m src.agents "that one where the guy is stuck alone on mars and grows potatoes"
uv run python -m src.agents --json "family-friendly movie with bears"
uv run python -m src.agents --mermaid   # print the graph
```

Live runs with `anthropic/claude-haiku-5.5` via OpenRouter:

| Question | Path | Result |
|---|---|---|
| family-friendly movie with bears | route → retrieve → grade → generate | 4 cited Care Bears / bear films, ~9 s |
| that one where the guy is stuck alone on mars and grows potatoes | route → retrieve → grade → generate | *The Martian*; notes the catalog text doesn't mention potatoes |
| something where a fish dad crosses the whole ocean to find his kid | route → retrieve → grade → generate | *Finding Nemo* |
| hi, what can you do? | route → respond_direct | capability summary, ~3 s |
| what's the capital of France? | route → respond_direct | polite decline |
| movies about competitive underwater chess tournaments | route → (retrieve → grade → rewrite) ×2 → retrieve → grade → insufficient | explicit "couldn't find", ~16 s |

Hybrid retrieval resolved every vague query on the first attempt, so the
rewrite-then-succeed path is exercised by the mocked tests rather than these
examples. Unit tests (`tests/unit/test_agent.py`) script the LLM and retriever
to cover every path, including malformed model output, without an API key.

## Answer quality (RAGAS)

25 questions (`eval/questions.jsonl`): 15 "find the movie" descriptions, 5
thematic requests and 5 questions the catalog cannot answer. Each reference
answer is grounded in the catalog text. Three systems share the same generator
(`anthropic/claude-haiku-5.5`), prompt and citation checks:

- **rag_dense**: top-5 dense retrieval, then generate.
- **rag_hybrid**: top-5 hybrid (BM25 + Qdrant, RRF), then generate.
- **agent**: the LangGraph agent (hybrid retrieval + grading + bounded rewrites).

| System | Correct movie (find) | Faithfulness | Ctx precision | Ctx recall | Answer relevancy | Refused (unanswerable) | False refusals | p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rag_dense | 7/15 | 0.758 | 0.443 | 0.500 | 0.626 | 5/5 | 6/20 | 3.2 s |
| rag_hybrid | 13/15 | **0.800** | 0.562 | 0.737 | **0.584** | 3/5 | 1/20 | 7.2 s |
| agent | **14/15** | 0.710 | **0.775** | **0.750** | 0.456 | **5/5** | **0/20** | 8.6 s |

Judge: `openai/gpt-5.4-mini` (a different model family from the generator, to
avoid self-preference); refusals are classified by meaning with
`openai/gpt-5.4-nano`. RAGAS metrics average over answerable questions each
system answered.

- **Hybrid retrieval drives answer accuracy.** It finds the right movie for
  13/15 vague descriptions vs 7/15 for dense alone, and cuts false refusals
  from 6 to 1.
- **The agent's grader trades no accuracy for precision.** Context precision
  rises from 0.56 to 0.78 because only graded documents reach the generator,
  and it is the only system that both refuses all 5 unanswerable questions
  and answers all 20 answerable ones. Without grading, hybrid RAG presented a
  near match as an answer on 2 of 5 unanswerable questions. On one question
  (*Back to the Future*) the first search failed and the agent recovered after
  two query rewrites.
- **Known weakness: lower faithfulness and relevancy.** The generator sees
  only the first 1,200 characters of each plot, so with a single graded
  document it often hedges ("the excerpt doesn't show the red pill"). The judge
  scores those hedges as noncommittal (answer relevancy) and partly
  unsupported (faithfulness). The baselines pass 5 documents and hedge less.
  Next step: pass the best-matching chunk instead of a truncated description.

Caveats: 25 questions and one judge model, so differences of a few hundredths
are not significant. Reproduce (needs Qdrant and `OPENROUTER_API_KEY`; about
$1.50 of judge calls; new OpenRouter accounts are limited to 20 requests/min,
which the scorer respects):

```bash
uv run python eval/generate.py                 # answers -> eval/runs/<system>.jsonl
uv run --group eval python eval/score.py       # RAGAS -> eval/results.md
```

## Retrieval benchmark

10-query golden set, k=5. All rows measured in one session, with one untimed
warm-up query; latency is the median per query.

| Configuration | P@5 | R@5 | MRR@5 | nDCG@5 | p50 latency |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.420 | 0.541 | 0.783 | 0.667 | 1,782 ms |
| Dense, in-process (all-MiniLM-L6-v2, 72,909 chunks) | 0.320 | 0.461 | 0.758 | 0.551 | 546 ms |
| **Dense, Qdrant (HNSW, `hnsw_ef=512`)** | 0.320 | 0.461 | 0.758 | 0.551 | **62 ms** |
| Hybrid, in-process dense (union RRF) | 0.440 | 0.567 | 0.808 | 0.678 | 1,765 ms |
| **Hybrid, Qdrant dense (union RRF)** | **0.440** | **0.567** | 0.808 | **0.678** | **1,313 ms** |
| Hybrid Qdrant + cross-encoder (5 candidates) | 0.440 | 0.567 | 0.950 | 0.716 | 1,390 ms |
| Hybrid Qdrant + cross-encoder (20 candidates) | 0.400 | 0.509 | 0.950 | 0.679 | 1,347 ms |

Absolute latencies vary by ±50% between runs on a shared desktop; the ratios
between rows are stable. In a quieter run Qdrant dense measured 15 ms vs 420 ms.

### Phase 2: Qdrant

- **Same quality, ~9-28x faster dense search.** Qdrant stores the same cached
  vectors (one point per chunk) and groups hits by `movie_id` on the server,
  so each movie is scored by its best chunk. Metrics are identical to the
  in-process search, and hybrid results match on all 10 queries.
- **HNSW is approximate, so `hnsw_ef` was tuned.** HNSW is Qdrant's
  approximate nearest-neighbour index, and `hnsw_ef` is how many candidates it
  explores per query. With Qdrant's default, its top-100 movies overlapped
  exact search by only 88% (hybrid uses 100 candidates):

  | Search | Overlap@100 with exact | Search time |
  |---|---:|---:|
  | HNSW, default | 0.884 | 9 ms |
  | HNSW, `hnsw_ef=256` | 0.967 | 11 ms |
  | **HNSW, `hnsw_ef=512`** | **0.991** | **17 ms** |
  | Exact (brute force) | 1.000 | 22 ms |

  At 73k points exact search is still cheap; HNSW matters as the catalog grows.
- **BM25 is now the bottleneck.** It accounts for nearly all of hybrid's
  latency (a pure-Python loop over every document). Moving BM25 into Qdrant as
  sparse vectors is the next optimization.

### Phase 1: hybrid fixes

Union RRF improved nDCG@5 from 0.670 to 0.678 and cut hybrid latency from
~3.9 s to ~1.7 s. What changed from the original hybrid search:

- **Union instead of intersection.** The original scored only documents found
  by *both* retrievers. RRF now scores the union, so keyword-only or
  semantic-only matches survive.
- **Rank maps instead of list scans.** Fusion was O(docs × list length); it is
  now a single pass (`src/retrieval/fusion.py`).
- **Index loaded once**, not unpickled on every query.
- **No rounding before sorting.** Sorting on `round(score, 3)` created ties that
  were broken by movie id instead of relevance.

Caveats: 10 queries is too few for ~0.01 nDCG differences to be significant.
Reranking 20 candidates scores lower than 5 largely because the cross-encoder
surfaces good but unlabeled titles (e.g. *Resident Evil: Apocalypse* for
"zombie apocalypse"), so the golden set needs expanding before choosing a
reranker configuration.

Reproduce:

```bash
uv run python -m src.retrieval.evaluate --retriever hybrid_qdrant --k 5
uv run python -m src.retrieval.evaluate --retriever hybrid_qdrant \
  --reranker cross_encoder --k 5 --candidates 20
```

`--retriever` accepts `bm25`, `dense`, `qdrant`, `hybrid` or `hybrid_qdrant`.
The Qdrant options need the setup below.

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

**Data.** `data/` and `cache/` are gitignored. Place these files locally:

- `data/movies.json`: the movie catalog
- `data/stopwords.txt`
- `data/golden_dataset.json`: relevance judgments for evaluation

Indexes and embeddings are built into `cache/` on first run, and models are
downloaded on first use. Setting `HF_TOKEN` avoids Hugging Face rate limits.

**Qdrant.** Start the server, then load the cached chunk embeddings into it
(about 30 s, no re-embedding):

```bash
docker compose up -d                        # Qdrant 1.20 on :6333, data in the qdrant_data volume
uv run python -m src.retrieval.ingest       # add --recreate to rebuild
curl -s localhost:6333/collections/movie_chunks   # expect points_count 72909
```

The dashboard is at http://localhost:6333/dashboard. Set `QDRANT_URL` to use
a different server. Unit tests use Qdrant's in-memory mode and need no server.

**LLM features.** Generation, query rewriting and LLM reranking need an
OpenRouter key in `.env` (never committed):

```env
OPENROUTER_API_KEY=your_key_here
AGENT_MODEL=anthropic/claude-haiku-5.5   # optional; any OpenRouter model with structured outputs
```

Retrieval, evaluation and tests run without a key.

## Web app

```bash
uv run uvicorn src.api.main:app --port 8000                       # API (needs Qdrant + .env)
cd web && echo 'NEXT_PUBLIC_API_URL=http://localhost:8000' > .env.local && npm install && npm run dev
```

Open http://localhost:3000. The page streams each agent step (`route →
retrieve → grade → …`) over Server-Sent Events, then shows the answer and the
cited movies. API docs are at http://localhost:8000/docs.

## Run everything with Docker

```bash
docker compose build api && docker compose build web   # one at a time on small machines
docker compose up -d                                     # qdrant + api (:8000) + web (:3000)
docker compose run --rm api python -m src.retrieval.ingest   # first run only: load vectors
```

The API image (CPU-only PyTorch, MiniLM baked in, runs as a non-root user)
includes `data/` and `cache/` from the build context. `.env` supplies
`OPENROUTER_API_KEY` and, optionally, Langfuse keys.

## Deployment

| Piece | Where | Notes |
|---|---|---|
| Web UI | Vercel (`web/`) | `NEXT_PUBLIC_API_URL` points at the API |
| API | Google Cloud Run, `asia-south1` | Built from `Dockerfile` with `gcloud run deploy --source .`; 4 GiB, max 1 instance |
| Vectors | Qdrant Cloud (free tier) | Loaded with `src.retrieval.ingest` |
| Secrets | Google Secret Manager | `OPENROUTER_API_KEY`, `QDRANT_API_KEY`, `LANGFUSE_SECRET_KEY` |

`WEB_ORIGINS` on the API must list the Vercel domain (CORS).
`.gcloudignore` keeps the gitignored `data/` and `cache/` in the upload.

## Observability and safeguards

- **Tracing (Langfuse).** Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
  `LANGFUSE_BASE_URL` in `.env` and every run (API, stream, CLI) becomes one
  trace with a span per graph node and per LLM call, including prompts, token
  counts, cost and latency. Without keys tracing is off, so tests and CI need
  no account (`src/observability/tracing.py`).
- **Rate limits.** `/chat` and `/chat/stream` allow 10 requests per IP per
  minute and 500 per day in total (`RATE_LIMIT_PER_MINUTE`,
  `RATE_LIMIT_PER_DAY`), returning 429 before any LLM call. A credit limit on
  the OpenRouter key is the hard backstop for a public demo.
- **CI.** GitHub Actions runs the Python tests (locked, CPU-only deps, no API
  keys) and lints, type-checks and builds the web app on every push.

## CLI

The original command-line tools in `cli/` still work:

```bash
# Keyword / semantic
uv run python cli/keyword_search_cli.py build
uv run python cli/keyword_search_cli.py bm25search "space adventure" --limit 5
uv run python cli/semantic_search_cli.py search_chunked "revenge drama" --limit 5

# Hybrid, with optional LLM query rewrite and reranking
uv run python cli/hybrid_search_cli.py rrf-search "heist thriller" --limit 5
uv run python cli/hybrid_search_cli.py rrf-search "scary bear movie" \
  --enhance rewrite --rerank-method cross_encoder --limit 5

# RAG generation (needs OPENROUTER_API_KEY)
uv run python cli/augmented_generation_cli.py rag "best dystopian movies"
uv run python cli/augmented_generation_cli.py citations "movies about survival" --limit 5

# Multimodal
uv run python cli/multimodal_search_cli.py image_search data/paddington.jpeg
```

Each script supports `--help`.

## Layout

```text
src/
  api/           # FastAPI app: /health, POST /chat, GET /chat/stream (SSE), rate limits
  observability/ # Optional Langfuse tracing
  agents/        # LangGraph state, nodes, prompts, graph and CLI
  retrieval/     # Retriever protocol; BM25, dense, Qdrant, hybrid, fusion,
                 # reranker, ingest and evaluator
  evaluation/    # Ranking metrics
tests/unit/      # Agent, API, rate-limit, tracing, fusion, metrics, vector store tests
web/             # Next.js chat UI (live agent steps, answer, citation cards)
eval/            # RAGAS question set, generation and scoring scripts, results
cli/             # Original CLI tools; cli/lib holds the underlying implementations
docker-compose.yml
```

`src/` is the application layer that new features go into. Its BM25 and dense
adapters wrap the implementations in `cli/lib`, which will be migrated over
one capability at a time.

## Roadmap

1. **Phase 1:** validated dataset loading; commit the golden set so
   CI can evaluate; grow it to ~30 queries.
2. **Phase 2, Qdrant:** dense retrieval in Qdrant, benchmarked above.
   Follow-up: BM25 as Qdrant sparse vectors (a movie-level collection with
   the IDF modifier), so that server-side prefetch + RRF fusion can be
   compared against the Python RRF and the BM25 bottleneck goes away.
3. **Phase 3, agent:** LangGraph workflow with bounded rewrites,
   validated citations and an explicit no-result answer (see Agent above).
4. **Phase 4, API and UI:** FastAPI `/chat` and SSE `/chat/stream`, plus a
   Next.js chat UI that shows the agent's steps live.
5. **Phase 5, evaluation:** RAGAS comparison above. Follow-up: give the
   generator the matching chunk instead of a truncated description.
6. **Phase 6, ops:** ✅ Langfuse tracing, rate limits, Docker Compose for the
   full stack, and GitHub Actions running tests with mocked LLM calls.
7. **Phase 7, deployment:** ✅ API on Cloud Run (secrets in Secret Manager,
   one instance max, rate-limited), vectors in Qdrant Cloud, UI on Vercel.
8. **Next:** BM25 as Qdrant sparse vectors; chunk-level context for the
   generator; a faster model for the routing step (the slowest node in traces).

## License

GPL-3.0. See [LICENSE](LICENSE).
