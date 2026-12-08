import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Loader2,
  RefreshCw,
  Send,
  Sparkles,
  Table2,
  Trash2,
  Upload,
  X,
  Zap,
} from "lucide-react";
import { api, type Citation, type Doc, type QueryResp } from "./api";
import { CARD, PRIMARY } from "./ui";

type Msg = { q: string; resp?: QueryResp; error?: string };

const SUGGESTED = [
  "What was Apple's total net sales in fiscal 2026?",
  "Compare the revenue of Infosys and TCS in FY2026",
  "What was Nvidia's net income in fiscal 2026?",
  "Which company reported the highest operating margin?",
];
const CONF = {
  high: "bg-ok-bg text-ok-fg",
  medium: "bg-warn-bg text-warn-fg",
  low: "bg-bad-bg text-bad-fg",
};
const toggle = <T,>(arr: T[], v: T) =>
  arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v];

function Chip({
  on,
  onClick,
  children,
}: {
  on: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      className={`px-2.5 py-1 rounded-full text-xs border transition ${
        on
          ? "bg-brand border-transparent text-brand-fg"
          : "bg-surface text-muted border-line hover:text-fg hover:border-accent/60"
      }`}
    >
      {children}
    </button>
  );
}

function Label({ children }: { children: ReactNode }) {
  return (
    <h3 className="text-[11px] font-medium uppercase tracking-wider text-muted">
      {children}
    </h3>
  );
}

function CitationCard({ c }: { c: Citation }) {
  const table = c.chunk_type === "table";
  return (
    <div className={`${CARD} p-3 space-y-2 rise`}>
      <div className="flex items-center justify-between text-xs">
        <span className="font-semibold">
          {c.company} · p.{c.page}
        </span>
        <span
          className={`flex items-center gap-1 px-2 py-0.5 rounded-full ${table ? "bg-info-bg text-info-fg" : "bg-soft text-muted"}`}
        >
          {table ? <Table2 size={12} /> : <FileText size={12} />}
          {table ? "Table" : "Text"}
        </span>
      </div>
      <blockquote
        className={`bg-mark-bg border-l-4 border-mark-line rounded-md p-2 text-xs whitespace-pre-wrap overflow-x-auto ${table ? "font-mono" : ""}`}
      >
        {c.quote}
      </blockquote>
    </div>
  );
}

function UploadModal({
  onClose,
  onDone,
}: {
  onClose: () => void;
  onDone: () => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [company, setCompany] = useState("");
  const [year, setYear] = useState("");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit() {
    if (!file || !company.trim() || !/^\d{4}$/.test(year)) {
      setStatus(
        "Choose a PDF, enter a company name and a 4-digit fiscal year.",
      );
      return;
    }
    setBusy(true);
    setStatus("Uploading…");
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("company", company.trim());
      fd.append("fiscal_year", year);
      const { job_id } = await api.ingest(fd);
      for (;;) {
        await new Promise((r) => setTimeout(r, 2000));
        const job = await api.job(job_id);
        if (job.status === "done") {
          setStatus(`Done: indexed ${job.chunks} chunks.`);
          onDone();
          break;
        }
        if (job.status === "failed")
          throw new Error(job.error || "Ingestion failed");
        setStatus(
          "Indexing… large reports can take several minutes. Keep the backend running.",
        );
      }
    } catch (e) {
      setStatus((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const input =
    "w-full bg-soft border border-line rounded-xl px-3 py-2 text-sm outline-none focus:border-accent";
  return (
    <div className="fixed inset-0 bg-black/50 backdrop-blur-sm grid place-items-center z-10">
      <div className={`${CARD} p-5 w-[26rem] space-y-3 shadow-2xl rise`}>
        <div className="flex justify-between items-center">
          <h3 className="font-semibold">Upload annual report</h3>
          <button
            onClick={onClose}
            disabled={busy}
            className="text-muted hover:text-fg"
          >
            <X size={18} />
          </button>
        </div>
        <input
          type="file"
          accept=".pdf"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className={`${input} file:mr-3 file:rounded-lg file:border-0 file:bg-surface file:px-3 file:py-1 file:text-xs file:text-fg`}
        />
        <input
          className={input}
          placeholder="Company (e.g. Infosys)"
          value={company}
          onChange={(e) => setCompany(e.target.value)}
        />
        <input
          className={input}
          placeholder="Fiscal year (e.g. 2026)"
          value={year}
          onChange={(e) => setYear(e.target.value)}
        />
        {status && <p className="text-xs text-muted">{status}</p>}
        <button
          onClick={submit}
          disabled={busy}
          className={`${PRIMARY} w-full rounded-xl py-2.5 text-sm flex items-center justify-center gap-2`}
        >
          {busy && <Loader2 size={16} className="animate-spin" />}
          {busy ? "Working…" : "Upload & index"}
        </button>
      </div>
    </div>
  );
}

export default function Workspace() {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [err, setErr] = useState("");
  const [companies, setCompanies] = useState<string[]>([]);
  const [years, setYears] = useState<number[]>([]);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [sel, setSel] = useState<number | null>(null);
  const [modal, setModal] = useState(false);
  const [loading, setLoading] = useState(false);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [deleteErr, setDeleteErr] = useState("");
  const end = useRef<HTMLDivElement>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const d = await api.documents();
      setDocs(d.documents);
      setCompanies((prev) =>
        prev.filter((company) => d.documents.some((doc) => doc.company === company)),
      );
      setYears((prev) =>
        prev.filter((year) => d.documents.some((doc) => doc.fiscal_year === year)),
      );
      setErr("");
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);
  useEffect(() => {
    void load();
  }, [load]);
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth" });
  }, [msgs]);

  const allCompanies = [...new Set(docs.map((d) => d.company))].sort();
  const allYears = [...new Set(docs.map((d) => d.fiscal_year))].sort();

  async function removeDocument(doc: Doc) {
    const key = JSON.stringify([doc.company, doc.fiscal_year, doc.source_file]);
    if (
      !window.confirm(
        `Delete ${doc.company} FY${doc.fiscal_year} report "${doc.source_file}"? It will be removed from search.`,
      )
    ) {
      return;
    }
    setDeleting(key);
    setDeleteErr("");
    try {
      const result = await api.deleteDocument(doc);
      await load();
      if (result.warning) setDeleteErr(result.warning);
    } catch (e) {
      setDeleteErr((e as Error).message);
    } finally {
      setDeleting(null);
    }
  }

  async function ask(q: string) {
    if (!q.trim() || busy) return;
    const i = msgs.length;
    setInput("");
    setBusy(true);
    setMsgs((m) => [...m, { q }]);
    try {
      const resp = await api.query({
        query: q,
        companies: companies.length ? companies : undefined,
        fiscal_years: years.length ? years : undefined,
      });
      setMsgs((m) => m.map((x, k) => (k === i ? { ...x, resp } : x)));
      if (resp.citations.length) setSel(i);
    } catch (e) {
      setMsgs((m) =>
        m.map((x, k) => (k === i ? { ...x, error: (e as Error).message } : x)),
      );
    } finally {
      setBusy(false);
    }
  }

  const evidence = sel !== null ? (msgs[sel]?.resp?.citations ?? []) : [];

  return (
    <div className="flex h-full">
      <aside className="w-72 shrink-0 border-r border-line bg-surface flex flex-col">
        <div className="p-4 border-b border-line flex items-center justify-between">
          <h2 className="font-semibold text-sm">Documents</h2>
          <div className="flex gap-1.5">
            <button
              onClick={load}
              disabled={loading}
              title="Refresh"
              className="p-1.5 rounded-lg text-muted hover:text-fg hover:bg-soft"
            >
              <RefreshCw size={15} className={loading ? "animate-spin" : ""} />
            </button>
            <button
              onClick={() => setModal(true)}
              className={`${PRIMARY} flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs`}
            >
              <Upload size={13} />
              Upload
            </button>
          </div>
        </div>
        <div className="p-4 overflow-y-auto space-y-6">
          {err && (
            <p className="text-bad-fg text-xs">Can't reach the API: {err}</p>
          )}
          {deleteErr && <p className="text-bad-fg text-xs">{deleteErr}</p>}
          {loading && (
            <p className="text-muted text-xs">Loading documents...</p>
          )}
          <section className="space-y-2">
            <Label>Companies</Label>
            <div className="flex flex-wrap gap-1.5">
              {allCompanies.map((c) => (
                <Chip
                  key={c}
                  on={companies.includes(c)}
                  onClick={() => setCompanies(toggle(companies, c))}
                >
                  {c}
                </Chip>
              ))}
            </div>
          </section>
          <section className="space-y-2">
            <Label>Fiscal years</Label>
            <div className="flex flex-wrap gap-1.5">
              {allYears.map((y) => (
                <Chip
                  key={y}
                  on={years.includes(y)}
                  onClick={() => setYears(toggle(years, y))}
                >
                  FY{y}
                </Chip>
              ))}
            </div>
            <p className="text-[11px] text-muted">
              No filter selected = detected from your question.
            </p>
          </section>
          <section className="space-y-2">
            <Label>Indexed files</Label>
            {docs.length === 0 && (
              <p className="text-xs text-muted">
                Nothing indexed yet. Upload a PDF.
              </p>
            )}
            {docs.map((d) => (
              <div
                key={JSON.stringify([d.company, d.fiscal_year, d.source_file])}
                className="flex items-center gap-3 border border-line rounded-xl p-2.5 bg-canvas/50"
              >
                <div className="w-9 h-9 rounded-lg bg-soft grid place-items-center text-sm font-bold text-accent">
                  {d.company[0]}
                </div>
                <div className="min-w-0 flex-1 text-xs">
                  <div className="font-medium truncate">
                    {d.company} · FY{d.fiscal_year}
                  </div>
                  <div className="text-muted truncate" title={d.source_file}>
                    {d.source_file}
                  </div>
                  <div className="text-muted">
                    {d.chunks} chunks · {d.table_chunks} tables
                  </div>
                </div>
                <button
                  onClick={() => void removeDocument(d)}
                  disabled={deleting !== null || loading}
                  title={`Delete ${d.source_file}`}
                  aria-label={`Delete ${d.company} FY${d.fiscal_year} report`}
                  className="shrink-0 p-1.5 rounded-lg text-muted hover:text-bad-fg hover:bg-bad-bg disabled:opacity-50"
                >
                  {deleting === JSON.stringify([d.company, d.fiscal_year, d.source_file]) ? (
                    <Loader2 size={15} className="animate-spin" />
                  ) : (
                    <Trash2 size={15} />
                  )}
                </button>
              </div>
            ))}
          </section>
        </div>
      </aside>

      <main className="flex-1 flex flex-col min-w-0">
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {msgs.length === 0 && (
            <div className="max-w-2xl mx-auto mt-14 text-center rise">
              <div className="w-14 h-14 mx-auto rounded-2xl bg-brand grid place-items-center text-brand-fg shadow-lg">
                <Sparkles size={26} />
              </div>
              <h1 className="text-2xl font-semibold tracking-tight mt-4">
                Ask your financial reports anything
              </h1>
              <p className="text-sm text-muted mt-1">
                Grounded answers with page citations and number verification.
              </p>
              <div className="grid sm:grid-cols-2 gap-3 mt-8 text-left">
                {SUGGESTED.map((s) => (
                  <button
                    key={s}
                    onClick={() => ask(s)}
                    className={`${CARD} px-4 py-3 text-sm hover:border-accent/60 hover:-translate-y-0.5 transition`}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {msgs.map((m, i) => {
            const r = m.resp;
            const refused = r?.answer.startsWith("Insufficient data");
            return (
              <div key={i} className="max-w-3xl mx-auto space-y-3 rise">
                <div className="flex justify-end">
                  <div className="bg-brand text-brand-fg rounded-2xl rounded-br-md px-4 py-2.5 text-sm max-w-[80%] shadow-sm">
                    {m.q}
                  </div>
                </div>
                <div className="flex gap-3">
                  <div className="w-8 h-8 shrink-0 rounded-xl bg-soft grid place-items-center text-accent">
                    <Sparkles size={15} />
                  </div>
                  <div className="flex-1 min-w-0">
                    {m.error && (
                      <div className="text-bad-fg bg-bad-bg rounded-xl p-3 text-sm">
                        {m.error}
                      </div>
                    )}
                    {!m.error && !r && (
                      <div className="flex items-center gap-2 text-muted text-sm pt-1.5">
                        <Loader2 size={16} className="animate-spin" />
                        Searching and reasoning…
                      </div>
                    )}
                    {r && (
                      <div className={`${CARD} p-4 space-y-3`}>
                        <p
                          className={`text-sm whitespace-pre-wrap leading-relaxed ${refused ? "text-muted italic" : ""}`}
                        >
                          {r.answer}
                        </p>
                        <div className="flex flex-wrap items-center gap-2 text-xs">
                          <span
                            className={`px-2.5 py-1 rounded-full font-medium ${CONF[r.confidence]}`}
                          >
                            Confidence: {r.confidence}
                          </span>
                          {!refused &&
                            (r.unverified_numbers.length === 0 ? (
                              <span className="flex items-center gap-1 px-2.5 py-1 rounded-full bg-ok-bg text-ok-fg">
                                <CheckCircle2 size={13} />
                                Numbers verified
                              </span>
                            ) : (
                              <span className="flex items-center gap-1 px-2.5 py-1 rounded-full bg-warn-bg text-warn-fg">
                                <AlertTriangle size={13} />
                                Unverified: {r.unverified_numbers.join(", ")}
                              </span>
                            ))}
                          {r.citations.length > 0 && (
                            <button
                              onClick={() => setSel(i)}
                              className="flex items-center gap-1 px-2.5 py-1 rounded-full bg-soft text-accent hover:brightness-110"
                            >
                              <FileText size={13} />
                              {r.citations.length} sources
                            </button>
                          )}
                        </div>
                        <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-soft text-muted text-[11px] font-mono">
                          <Zap size={11} />
                          Retrieval: {Math.round(r.latency_ms.retrieval)}ms |
                          Rerank: {Math.round(r.latency_ms.rerank)}ms | LLM:{" "}
                          {Math.round(r.latency_ms.llm)}ms
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
          <div ref={end} />
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            ask(input);
          }}
          className="p-4 border-t border-line bg-surface/80 backdrop-blur"
        >
          <div className="max-w-3xl mx-auto flex items-center gap-2 bg-soft border border-line rounded-2xl p-1.5 focus-within:border-accent transition">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={busy}
              placeholder="Ask a question about the reports…"
              className="flex-1 bg-transparent px-3 py-2 text-sm outline-none placeholder:text-muted"
            />
            <button
              disabled={busy || !input.trim()}
              className={`${PRIMARY} w-9 h-9 rounded-xl grid place-items-center`}
            >
              <Send size={16} />
            </button>
          </div>
        </form>
      </main>

      <aside className="hidden lg:flex w-96 shrink-0 border-l border-line bg-surface flex-col">
        <div className="p-4 border-b border-line font-semibold text-sm">
          Evidence
        </div>
        <div className="p-4 overflow-y-auto space-y-3">
          {evidence.length === 0 && (
            <p className="text-xs text-muted">
              Citations for the selected answer appear here.
            </p>
          )}
          {evidence.map((c, k) => (
            <CitationCard key={k} c={c} />
          ))}
        </div>
      </aside>
      {modal && <UploadModal onClose={() => setModal(false)} onDone={load} />}
    </div>
  );
}
