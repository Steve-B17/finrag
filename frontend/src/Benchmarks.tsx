import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { RefreshCw } from "lucide-react";
import { api, type Metrics } from "./api";
import { CARD } from "./ui";

type K = "hit_rate_at_5" | "mrr_at_5" | "context_recall" | "faithfulness";
const asPercent = (v: number) => `${(v * 100).toFixed(1)}%`;
const asMrr = (v: number) => v.toFixed(2);
const Q: {
  key: K;
  label: string;
  description: string;
  format: (v: number) => string;
}[] = [
  {
    key: "hit_rate_at_5",
    label: "Hit Rate@5",
    description: "How often the expected report page appears in the top 5 results.",
    format: asPercent,
  },
  {
    key: "mrr_at_5",
    label: "MRR@5",
    description: "Rewards finding the expected page near the top; 1.00 means rank #1.",
    format: asMrr,
  },
  {
    key: "context_recall",
    label: "Context Recall",
    description: "LLM-judged estimate of how much expected answer content was retrieved.",
    format: asPercent,
  },
  {
    key: "faithfulness",
    label: "Faithfulness",
    description: "LLM-judged estimate of whether answers are supported by retrieved text.",
    format: asPercent,
  },
];

function Card({
  title,
  description,
  b,
  f,
  fmt,
  higherBetter,
}: {
  title: string;
  description: string;
  b: number | null;
  f: number | null;
  fmt: (v: number) => string;
  higherBetter: boolean;
}) {
  const d = b != null && f != null ? f - b : null;
  const good = d != null && (higherBetter ? d > 0 : d < 0);
  return (
    <div className={`${CARD} overflow-hidden`}>
      <div className="h-1 bg-brand" />
      <div className="p-4 space-y-2">
        <div className="text-[11px] uppercase tracking-wider text-muted" title={description}>
          {title}
        </div>
        <p className="text-[11px] leading-relaxed text-muted min-h-8">
          {description}
        </p>
        <div className="flex justify-between items-end">
          <div>
            <div className="text-[11px] text-muted">Baseline</div>
            <div className="text-lg font-semibold text-muted">
              {b == null ? "—" : fmt(b)}
            </div>
          </div>
          <div className="text-right">
            <div className="text-[11px] text-accent">FinRAG</div>
            <div className="text-2xl font-bold">{f == null ? "—" : fmt(f)}</div>
          </div>
        </div>
        {d != null && (
          <span
            className={`inline-block px-2 py-0.5 rounded-full text-[11px] font-medium ${d === 0 ? "bg-soft text-muted" : good ? "bg-ok-bg text-ok-fg" : "bg-bad-bg text-bad-fg"}`}
          >
            {d === 0 ? "No change" : `${d > 0 ? "+" : ""}${fmt(d)}`} vs baseline
          </span>
        )}
      </div>
    </div>
  );
}

export default function Benchmarks({ dark }: { dark: boolean }) {
  const [m, setM] = useState<Metrics | null>(null);
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(false);
  const load = useCallback(() => {
    setLoading(true);
    api
      .metrics()
      .then((d) => {
        setM(d);
        setErr("");
      })
      .catch((e: Error) => setErr(e.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  if (err)
    return (
      <div className="p-6 text-sm space-y-2">
        <p className="text-bad-fg">Can't reach the API: {err}</p>
        <button
          onClick={load}
          className="inline-flex items-center gap-1 text-accent"
        >
          <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          Retry
        </button>
      </div>
    );
  if (!m) return <p className="p-6 text-sm text-muted">Loading…</p>;
  if (!m.available || !m.pipelines) {
    return (
      <div className="p-6 max-w-2xl mx-auto mt-12 text-sm space-y-4">
        <div className="text-center space-y-2">
          <h2 className="font-semibold text-lg">No evaluation results yet</h2>
          <p className="text-muted">
          {m.detail ??
            "Run the evaluation script from the backend folder, then refresh."}
          </p>
        </div>
        <div className={`${CARD} p-4 space-y-3`}>
          <h3 className="font-semibold">What this tab is for</h3>
          <p className="text-muted leading-relaxed">
            It checks whether FinRAG finds the expected pages for a set of
            financial-report questions, compares it with a simpler search
            baseline, and summarizes answer quality and response time.
          </p>
          <p className="text-muted leading-relaxed">
            First index reports in Workspace. Then, from the backend folder,
            create a test set and run it:
          </p>
          <pre className="rounded-lg bg-soft p-3 whitespace-pre-wrap">
            python -m scripts.make_dataset --n 20{"\n"}
            python -m scripts.evaluate
          </pre>
          <p className="text-xs text-muted">
            Review the generated questions and expected answers before running:
            they are AI-generated and can be wrong. These commands use your
            configured LLM. Refresh only reloads saved results; it does not
            start a new evaluation.
          </p>
        </div>
        <div className="text-center">
          <button
            onClick={load}
            disabled={loading}
            className="inline-flex items-center gap-1 text-accent disabled:opacity-50"
          >
            <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
            Refresh saved results
          </button>
        </div>
      </div>
    );
  }
  const { baseline: b, finrag: f } = m.pipelines;
  const ms = (v: number) => `${Math.round(v)}ms`;
  const questions = m.per_question ?? [];
  const hasAnswerReview = questions.some(
    (q) => q.expected_answer !== undefined || q.finrag_answer !== undefined,
  );
  const wins = questions.filter(
    (q) =>
      q.finrag_rank !== null &&
      (q.baseline_rank === null || q.finrag_rank < q.baseline_rank),
  ).length;
  const ties = questions.filter(
    (q) => q.baseline_rank === q.finrag_rank,
  ).length;
  const found = questions.filter((q) => q.finrag_rank !== null).length;
  const quality = Q.map(({ key, label }) => ({
    metric: label,
    Baseline: b[key] ?? undefined,
    FinRAG: f[key] ?? undefined,
  }));
  const rr = (p: typeof b) => p.latency_ms.retrieval + p.latency_ms.rerank;
  const latency = [
    { stage: "Retrieval + rerank", Baseline: rr(b), FinRAG: rr(f) },
    { stage: "LLM", Baseline: b.latency_ms.llm, FinRAG: f.latency_ms.llm },
    {
      stage: "Total",
      Baseline: b.latency_ms.total,
      FinRAG: f.latency_ms.total,
    },
  ];
  const c = {
    grid: dark ? "#263040" : "#dde1e8",
    text: dark ? "#8b97aa" : "#667085",
    base: dark ? "#5c6879" : "#aab2bf",
    fin: dark ? "#5b8fd0" : "#1e3a5f",
    bg: dark ? "#121821" : "#ffffff",
  };
  const tip = {
    contentStyle: {
      background: c.bg,
      border: `1px solid ${c.grid}`,
      borderRadius: 12,
      color: c.text,
    },
    cursor: { fill: dark ? "rgba(255,255,255,.05)" : "rgba(0,0,0,.04)" },
  };
  const axis = { fontSize: 11, tick: { fill: c.text }, stroke: c.grid };
  const chart = (
    data: object[],
    key: string,
    domain?: [number, number],
    tickFormatter?: (value: number) => string,
  ) => (
    <ResponsiveContainer width="100%" height={280}>
      <BarChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke={c.grid} />
        <XAxis dataKey={key} {...axis} />
        <YAxis domain={domain} tickFormatter={tickFormatter} {...axis} />
        <Tooltip {...tip} />
        <Legend wrapperStyle={{ color: c.text, fontSize: 12 }} />
        <Bar dataKey="Baseline" fill={c.base} radius={[6, 6, 0, 0]} />
        <Bar dataKey="FinRAG" fill={c.fin} radius={[6, 6, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">
            How well does FinRAG find report evidence?
          </h1>
          <p className="text-xs text-muted">
            {m.n_questions} test questions · configured model: {m.judge} ·{" "}
            {m.generated_at && new Date(m.generated_at).toLocaleString()}
          </p>
        </div>
        <button
          onClick={load}
          disabled={loading}
          title="Reload saved evaluation results"
          aria-label="Reload saved evaluation results"
          className="p-2 rounded-lg text-muted hover:text-fg hover:bg-soft"
        >
          <RefreshCw size={16} className={loading ? "animate-spin" : ""} />
        </button>
      </div>
      <section className={`${CARD} p-4 space-y-2`}>
        <h2 className="text-sm font-semibold">What this evaluation tells you</h2>
        <p className="text-sm text-muted leading-relaxed">
          It replays saved questions against a simple search baseline and FinRAG.
          The question-level results show whether each system retrieved the
          expected report page; the quality scores estimate whether answers
          used the retrieved evidence. This is a check on the saved test set,
          not a rating of every uploaded report.
        </p>
        <details className="text-xs text-muted">
          <summary className="cursor-pointer text-accent">
            How to refresh the test set
          </summary>
          <p className="mt-2 leading-relaxed">
            Results do not update automatically when reports change. After
            adding or deleting reports, generate questions from the current
            indexed reports, then rerun the evaluation from the backend folder:
          </p>
          <pre className="mt-2 rounded-lg bg-soft p-3 whitespace-pre-wrap">
            python -m scripts.make_dataset --n 20{"\n"}
            python -m scripts.evaluate
          </pre>
          <p className="mt-2 leading-relaxed">
            Dataset generation and evaluation use your configured LLM. Context
            Recall and Faithfulness show a dash when the LLM judge was skipped
            or could not score the answers.
          </p>
          <p className="mt-2 leading-relaxed">
            Generated questions and expected answers can be imperfect; review
            them before trusting the scores.
          </p>
        </details>
      </section>
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {Q.map(({ key, label, description, format }) => (
          <Card
            key={key}
            title={label}
            description={description}
            b={b[key]}
            f={f[key]}
            fmt={format}
            higherBetter
          />
        ))}
        <Card
          title="Total latency"
          description="Average time per question for retrieval, reranking, and answer generation. Lower is better."
          b={b.latency_ms.total}
          f={f.latency_ms.total}
          fmt={ms}
          higherBetter={false}
        />
      </div>
      {questions.length > 0 && (
        <section className={`${CARD} p-4 space-y-3`}>
          <div>
            <h2 className="text-sm font-semibold">Results on your test questions</h2>
            <p className="text-xs text-muted mt-1">
              FinRAG found the expected page in {found} of {questions.length}{" "}
              questions. It ranked ahead of the baseline on {wins}, had the
              same result on {ties}, and ranked behind on{" "}
              {questions.length - wins - ties}.
            </p>
          </div>
          {!hasAnswerReview && (
            <p className="text-xs text-muted">
              This saved run does not include expected and generated answers.
              Rerun the evaluation to enable answer-by-answer review.
            </p>
          )}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-muted border-b border-line">
                <tr>
                  <th className="py-2 pr-4 font-medium">Question</th>
                  <th className="py-2 px-3 font-medium whitespace-nowrap">Expected page</th>
                  <th className="py-2 px-3 font-medium whitespace-nowrap">Baseline rank</th>
                  <th className="py-2 pl-3 font-medium whitespace-nowrap">FinRAG rank</th>
                  <th className="py-2 pl-3 font-medium whitespace-nowrap">Answer comparison</th>
                </tr>
              </thead>
              <tbody>
                {questions.map((q, index) => (
                  <tr key={`${q.question}-${index}`} className="border-b border-line last:border-0">
                    <td className="py-3 pr-4 min-w-64">
                      <div>{q.question}</div>
                      {(q.company || q.source_file) && (
                        <div className="mt-1 text-[11px] text-muted">
                          {[q.company, q.fiscal_year && `FY${q.fiscal_year}`, q.source_file]
                            .filter(Boolean)
                            .join(" · ")}
                        </div>
                      )}
                    </td>
                    <td className="py-3 px-3 whitespace-nowrap">
                      {Array.isArray(q.gold_page) ? q.gold_page.join(", ") : q.gold_page}
                    </td>
                    <td className="py-3 px-3 whitespace-nowrap">
                      {q.baseline_rank === null ? "Not found" : `#${q.baseline_rank}`}
                    </td>
                    <td className={`py-3 pl-3 whitespace-nowrap font-medium ${
                      q.finrag_rank === null
                        ? "text-muted"
                        : q.baseline_rank === null || q.finrag_rank < q.baseline_rank
                          ? "text-ok-fg"
                          : q.finrag_rank > q.baseline_rank
                            ? "text-bad-fg"
                            : "text-muted"
                    }`}>
                      {q.finrag_rank === null ? "Not found" : `#${q.finrag_rank}`}
                    </td>
                    <td className="py-3 pl-3">
                      <details>
                        <summary className="cursor-pointer text-accent whitespace-nowrap">
                          Review answers
                        </summary>
                        <div className="mt-2 min-w-80 space-y-3 rounded-lg bg-soft p-3">
                          <div>
                            <h4 className="font-medium">Expected answer</h4>
                            <p className="mt-1 whitespace-pre-wrap text-muted">
                              {q.expected_answer || "Not recorded in this evaluation."}
                            </p>
                          </div>
                          <div className="grid gap-3 sm:grid-cols-2">
                            <div>
                              <h4 className="font-medium">Baseline answer</h4>
                              <p className="mt-1 whitespace-pre-wrap text-muted">
                                {q.baseline_answer || "No answer recorded."}
                              </p>
                            </div>
                            <div>
                              <h4 className="font-medium">FinRAG answer</h4>
                              <p className="mt-1 whitespace-pre-wrap text-muted">
                                {q.finrag_answer || "No answer recorded."}
                              </p>
                            </div>
                          </div>
                        </div>
                      </details>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[11px] text-muted">
            Rank is the position of the expected report page in the retrieved
            results (1 is best; only the top 5 are checked).
          </p>
        </section>
      )}
      <div className="grid lg:grid-cols-2 gap-4">
        <div className={`${CARD} p-4`}>
          <h3 className="text-sm font-semibold mb-2">
            Quality (higher is better)
          </h3>
          {chart(quality, "metric", [0, 1], (v) => `${Math.round(v * 100)}%`)}
        </div>
        <div className={`${CARD} p-4`}>
          <h3 className="text-sm font-semibold mb-2">
            Latency in ms (lower is better)
          </h3>
          {chart(latency, "stage")}
        </div>
      </div>
    </div>
  );
}
