Judge: `openai/gpt-5.4-mini` (refusals: `openai/gpt-5.4-nano`). Generator: agent model. k=5. RAGAS metrics are averaged over answerable questions the system answered.

| System | Correct movie (find) | Faithfulness | Ctx precision | Ctx recall | Answer relevancy | Refused (unanswerable) | False refusals | p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rag_dense | 7/15 | 0.758 | 0.443 | 0.500 | 0.626 | 5/5 | 6/20 | 3.2 s |
| rag_hybrid | 13/15 | 0.800 | 0.562 | 0.737 | 0.584 | 3/5 | 1/20 | 7.2 s |
| agent | 14/15 | 0.710 | 0.775 | 0.750 | 0.456 | 5/5 | 0/20 | 8.6 s |
