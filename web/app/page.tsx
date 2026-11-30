"use client";
import { useEffect, useRef, useState } from "react";

type Citation = { id: number; title: string; snippet: string };
type Turn = {
  question: string;
  steps: string[];
  answer?: string;
  citations?: Citation[];
  latency_ms?: number;
  error?: string;
};

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const EXAMPLES = [
  "family-friendly movie with bears",
  "that one where the guy is stuck alone on mars and grows potatoes",
  "movies about competitive underwater chess tournaments",
];

export default function Chat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const esRef = useRef<EventSource | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  // Close any open stream if the page unmounts mid-answer.
  useEffect(() => () => esRef.current?.close(), []);
  useEffect(() => bottomRef.current?.scrollIntoView({ behavior: "smooth" }), [turns]);

  const update = (fn: (t: Turn) => Turn) =>
    setTurns((ts) => [...ts.slice(0, -1), fn(ts[ts.length - 1])]);

  function finish(es: EventSource) {
    es.close(); // close, or EventSource auto-reconnects and asks again
    esRef.current = null;
    setBusy(false);
  }

  function ask(question: string) {
    question = question.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);
    setTurns((ts) => [...ts, { question, steps: [] }]);

    const es = new EventSource(`${API}/chat/stream?question=${encodeURIComponent(question)}`);
    esRef.current = es;
    es.addEventListener("step", (ev) => {
      const { node } = JSON.parse((ev as MessageEvent).data);
      update((t) => ({ ...t, steps: [...t.steps, node] }));
    });
    es.addEventListener("answer", (ev) => {
      const r = JSON.parse((ev as MessageEvent).data);
      update((t) => ({ ...t, answer: r.answer, citations: r.citations, latency_ms: r.latency_ms }));
      finish(es);
    });
    es.addEventListener("failed", (ev) => {
      const { message } = JSON.parse((ev as MessageEvent).data);
      update((t) => ({ ...t, error: message }));
      finish(es);
    });
    es.onerror = () => {
      update((t) =>
        t.answer || t.error
          ? t
          : { ...t, error: "Couldn't reach the agent. It may be busy or rate-limited; try again in a minute." },
      );
      finish(es);
    };
  }

  return (
    <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-4 py-8">
      <header className="mb-6">
        <h1 className="text-2xl font-semibold">Movie RAG Agent</h1>
        <p className="text-sm opacity-70">
          Describe a movie, even vaguely. The agent searches a 5,000-film catalog, checks what it
          found, and answers only from cited records.
        </p>
      </header>

      <section className="flex flex-1 flex-col gap-6">
        {turns.length === 0 && (
          <div className="flex flex-wrap gap-2">
            {EXAMPLES.map((q) => (
              <button
                key={q}
                onClick={() => ask(q)}
                className="rounded-full border border-current/20 px-3 py-1 text-sm hover:bg-current/5"
              >
                {q}
              </button>
            ))}
          </div>
        )}

        {turns.map((t, i) => (
          <article key={i} className="flex flex-col gap-3">
            <p className="self-end rounded-2xl bg-blue-600 px-4 py-2 text-white">{t.question}</p>

            <Steps steps={t.steps} done={Boolean(t.answer || t.error)} />

            {t.error && <p className="text-sm text-red-600">{t.error}</p>}

            {t.answer && (
              <div className="rounded-2xl border border-current/15 px-4 py-3">
                <p className="whitespace-pre-wrap leading-relaxed">{t.answer}</p>
                {t.latency_ms !== undefined && (
                  <p className="mt-2 text-xs opacity-60">{(t.latency_ms / 1000).toFixed(1)} s</p>
                )}
              </div>
            )}

            {t.citations && t.citations.length > 0 && (
              <div className="grid gap-2 sm:grid-cols-2">
                {t.citations.map((c) => (
                  <div key={c.id} className="rounded-xl border border-current/15 p-3 text-sm">
                    <p className="font-medium">
                      {c.title} <span className="text-xs opacity-50">#{c.id}</span>
                    </p>
                    <p className="mt-1 line-clamp-3 opacity-70">{c.snippet}</p>
                  </div>
                ))}
              </div>
            )}
          </article>
        ))}
        <div ref={bottomRef} />
      </section>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(input);
        }}
        className="sticky bottom-0 mt-6 flex gap-2 bg-background py-3"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          maxLength={500}
          disabled={busy}
          placeholder={busy ? "Thinking…" : "Ask about a movie…"}
          className="flex-1 rounded-xl border border-current/20 bg-transparent px-4 py-2 outline-none focus:border-blue-600 disabled:opacity-60"
        />
        <button
          type="submit"
          disabled={busy || !input.trim()}
          className="rounded-xl bg-blue-600 px-4 py-2 font-medium text-white disabled:opacity-50"
        >
          Ask
        </button>
      </form>
    </main>
  );
}

function Steps({ steps, done }: { steps: string[]; done: boolean }) {
  if (steps.length === 0 && done) return null;
  return (
    <ol className="flex flex-wrap items-center gap-1 text-xs" aria-label="Agent steps">
      {steps.map((s, i) => (
        <li key={i} className="flex items-center gap-1">
          {i > 0 && <span className="opacity-40">→</span>}
          <span className="rounded-md bg-current/10 px-2 py-0.5 font-mono">{s}</span>
        </li>
      ))}
      {!done && <li className="animate-pulse opacity-60">{steps.length ? " …" : "starting…"}</li>}
    </ol>
  );
}
