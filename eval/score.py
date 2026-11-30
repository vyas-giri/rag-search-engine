"""Score eval/runs/<system>.jsonl with RAGAS and write eval/results.md.

    uv run --group eval python eval/score.py            # all rows
    uv run --group eval python eval/score.py --limit 3  # cheap dry run

Columns:
- RAGAS metrics (judge LLM) on answerable questions where the system gave an answer.
- Correct movie: for "find" questions, does the response name the expected title?
- Refused / unanswerable: did the system say nothing matches? Judged by meaning,
  since baselines refuse in their own words rather than with the fixed
  INSUFFICIENT_ANSWER text.
- False refusals: refused on a question the catalog can answer.
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

EVAL = Path(__file__).resolve().parent
load_dotenv(EVAL.parent / ".env")
SYSTEMS = ("rag_dense", "rag_hybrid", "agent")
JUDGE = os.environ.get("JUDGE_MODEL", "openai/gpt-5.4-mini")  # different family from the generator
REFUSAL_JUDGE = os.environ.get("REFUSAL_JUDGE_MODEL", "openai/gpt-5.4-nano")  # simple yes/no task
RPM = int(os.environ.get("JUDGE_RPM", "18"))  # new OpenRouter accounts: 20 requests/min per model


def rate_limited_client(rpm: int) -> AsyncOpenAI:
    """OpenRouter client that spaces requests to stay under ``rpm`` (RAGAS makes many per metric)."""
    lock, last = asyncio.Lock(), [0.0]

    async def wait_turn(_request):
        async with lock:
            delay = last[0] + 60 / rpm - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            last[0] = time.monotonic()

    return AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=6,  # backs off on 429s that still slip through
        http_client=httpx.AsyncClient(timeout=120, event_hooks={"request": [wait_turn]}),
    )


client = rate_limited_client(RPM)
refusal_client = rate_limited_client(RPM)
judge = llm_factory(JUDGE, provider="openai", client=client)
emb = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
METRICS = {
    "faithfulness": Faithfulness(llm=judge),
    "context_precision": ContextPrecision(llm=judge),
    "context_recall": ContextRecall(llm=judge),
    "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=emb),
}
SEM = asyncio.Semaphore(4)  # stay under OpenRouter rate limits

REFUSAL_PROMPT = """A user asked a movie search assistant: {question}

The assistant replied:
<reply>
{response}
</reply>

Does the reply present at least one movie as a match for the request? Answer "no" if
it says nothing in the catalog matches, even if it mentions loosely related titles.
Respond with exactly one word: yes or no."""


async def refused(row) -> bool:
    if row["abstained"]:  # the fixed INSUFFICIENT_ANSWER text
        return True
    try:
        out = await refusal_client.chat.completions.create(
            model=REFUSAL_JUDGE, max_completion_tokens=200,
            messages=[{"role": "user", "content": REFUSAL_PROMPT.format(**row)}],
        )
    except Exception as e:
        print("WARN refusal", row["system"], row["id"], repr(e)[:200], flush=True)
        return False
    return (out.choices[0].message.content or "").strip().lower().startswith("no")


async def ragas_scores(row) -> dict:
    q, a, ctx, ref = row["question"], row["response"], row["retrieved_contexts"], row["reference"]
    calls = {
        "faithfulness": lambda: METRICS["faithfulness"].ascore(user_input=q, response=a, retrieved_contexts=ctx),
        "context_precision": lambda: METRICS["context_precision"].ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
        "context_recall": lambda: METRICS["context_recall"].ascore(user_input=q, retrieved_contexts=ctx, reference=ref),
        "answer_relevancy": lambda: METRICS["answer_relevancy"].ascore(user_input=q, response=a),
    }
    out = {}
    for name, call in calls.items():
        async with SEM:
            try:
                out[name] = (await call()).value
            except Exception as e:  # one bad judge call shouldn't kill the run
                print("WARN", row["system"], row["id"], name, repr(e)[:200], flush=True)
                out[name] = None
    return out


def correct_movie(row) -> bool:
    title = row["reference"].split(":", 1)[0].strip().lower()  # find refs start "Title: ..."
    return title in row["response"].lower()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else float("nan")


async def score_system(system: str, limit: int | None) -> str:
    rows = [json.loads(l) for l in (EVAL / "runs" / f"{system}.jsonl").read_text().splitlines() if l.strip()]
    if limit:
        rows = rows[:limit] + [r for r in rows if not r["answerable"]][:limit]
    flags = await asyncio.gather(*(refused(r) for r in rows))
    for r, f in zip(rows, flags):
        r["refused"] = f

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    find = [r for r in ans if r["type"] == "find"]
    scored = [r for r in ans if not r["refused"] and r["retrieved_contexts"]]
    scores = await asyncio.gather(*(ragas_scores(r) for r in scored))

    with open(EVAL / "runs" / f"{system}.scores.jsonl", "w") as f:
        for r in rows:
            s = scores[scored.index(r)] if r in scored else {}
            f.write(json.dumps({"id": r["id"], "refused": r["refused"],
                                "correct_movie": correct_movie(r) if r["type"] == "find" else None, **s}) + "\n")

    col = lambda k: mean([s[k] for s in scores])
    line = (f"| {system} | {sum(map(correct_movie, find))}/{len(find)} | {col('faithfulness'):.3f} | "
            f"{col('context_precision'):.3f} | {col('context_recall'):.3f} | {col('answer_relevancy'):.3f} | "
            f"{sum(r['refused'] for r in una)}/{len(una)} | {sum(r['refused'] for r in ans)}/{len(ans)} | "
            f"{statistics.median(r['latency_ms'] for r in rows) / 1000:.1f} s |")
    print(line, flush=True)
    return line


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="score only the first N answerable + N unanswerable rows")
    args = parser.parse_args()

    header = ["| System | Correct movie (find) | Faithfulness | Ctx precision | Ctx recall | "
              "Answer relevancy | Refused (unanswerable) | False refusals | p50 latency |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines = [await score_system(s, args.limit) for s in SYSTEMS]
    if not args.limit:
        (EVAL / "results.md").write_text(
            f"Judge: `{JUDGE}` (refusals: `{REFUSAL_JUDGE}`). Generator: agent model. k=5. RAGAS metrics are averaged over "
            f"answerable questions the system answered.\n\n" + "\n".join(header + lines) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
