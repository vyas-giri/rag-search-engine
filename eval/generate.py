"""Run each system on every question; save answers + contexts to eval/runs/<system>.jsonl."""
import json, sys, time
from pathlib import Path

# Running `python eval/generate.py` puts eval/ (not the repo root) on sys.path; add the root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieval._compat import load_movies
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import QdrantDenseRetriever
from src.agents.graph import build_graph, run_agent
from src.agents.nodes import AgentNodes
from src.agents.llm import get_chat_model
from src.agents.prompts import INSUFFICIENT_ANSWER

EVAL = Path(__file__).parent
K = 5

def context(doc):                    # what the judge sees as one "retrieved context"
    return f"{doc['title']}: {doc['description']}"

def main(only: set[str] | None = None):
    questions = [json.loads(l) for l in (EVAL / "questions.jsonl").read_text().splitlines() if l.strip()]
    docs = load_movies()                                   # load data + models ONCE
    dense = QdrantDenseRetriever(docs)
    hybrid = HybridRetriever(docs, dense=dense)            # reuse the same dense retriever
    llm = get_chat_model()
    graph = build_graph(llm=llm, retriever=hybrid)

    def one_shot(retriever):
        nodes = AgentNodes(llm, retriever, k=K)
        def run(q):
            retrieved = retriever.retrieve(q, K)
            out = nodes.generate({"question": q, "relevant": retrieved})
            return out["answer"], retrieved, ["retrieve", "generate"]
        return run

    def agent(q):
        r = run_agent(graph, q)
        used = r.get("relevant") or r.get("documents") or []   # graded docs; last retrieval if none passed
        return r["answer"], used, r["path"]

    systems = {"rag_dense": one_shot(dense), "rag_hybrid": one_shot(hybrid), "agent": agent}
    (EVAL / "runs").mkdir(exist_ok=True)
    for name, run in systems.items():
        if only and name not in only:
            continue
        with open(EVAL / "runs" / f"{name}.jsonl", "w") as f:
            for row in questions:
                t = time.perf_counter()
                try:
                    answer, used, path = run(row["question"])
                except Exception as e:                 # e.g. API timeout: log it, keep going
                    print(name, row["id"], "FAILED", repr(e), flush=True)
                    continue
                f.write(json.dumps({**row, "system": name, "response": answer,
                    "retrieved_contexts": [context(d) for d in used],
                    "retrieved_ids": [d["id"] for d in used], "path": path,
                    "abstained": answer == INSUFFICIENT_ANSWER,
                    "latency_ms": (time.perf_counter() - t) * 1000}) + "\n")
                f.flush()
                print(name, row["id"], f"{(time.perf_counter()-t):.1f}s", flush=True)

if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
