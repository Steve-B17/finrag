const API_BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/+$/, "")
const apiUrl = (path: string) => `${API_BASE}${path}`

export type Citation = { company: string; page: number; quote: string; chunk_type: string }
export type QueryResp = {
  answer: string
  citations: Citation[]
  confidence: 'high' | 'medium' | 'low'
  unverified_numbers: string[]
  latency_ms: { retrieval: number; rerank: number; llm: number }
  filters_applied: { companies?: string[]; fiscal_years?: number[] }
}
export type Doc = {
  company: string; fiscal_year: number; source_file: string
  chunks: number; table_chunks: number; text_chunks: number
}
export type PipelineMetrics = {
  label: string
  hit_rate_at_5: number | null; mrr_at_5: number | null
  context_recall: number | null; faithfulness: number | null
  latency_ms: { retrieval: number; rerank: number; llm: number; total: number }
}
export type EvaluationQuestion = {
  question: string
  gold_page: number | number[]
  baseline_rank: number | null
  finrag_rank: number | null
  expected_answer?: string
  company?: string
  fiscal_year?: number
  source_file?: string
  baseline_answer?: string
  finrag_answer?: string
}
export type Metrics = {
  available: boolean; detail?: string; generated_at?: string; n_questions?: number; judge?: string
  pipelines?: { baseline: PipelineMetrics; finrag: PipelineMetrics }
  per_question?: EvaluationQuestion[]
}

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    const b = await r.json().catch(() => ({}))
    const d = b.detail
    throw new Error(d ? (typeof d === 'string' ? d : JSON.stringify(d)) : r.statusText)
  }
  return r.json()
}

export const api = {
  documents: () => fetch(apiUrl('/api/documents'), { cache: 'no-store' }).then(j<{ documents: Doc[]; total_chunks: number }>),
  deleteDocument: (doc: Pick<Doc, 'company' | 'fiscal_year' | 'source_file'>) => {
    const query = new URLSearchParams({
      company: doc.company,
      fiscal_year: String(doc.fiscal_year),
      source_file: doc.source_file,
    })
    return fetch(apiUrl(`/api/documents?${query}`), { method: 'DELETE' }).then(
      j<{ deleted: boolean; files_deleted: number; warning?: string | null }>,
    )
  },
  query: (body: { query: string; companies?: string[]; fiscal_years?: number[] }) =>
    fetch(apiUrl('/api/query'), { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body) }).then(j<QueryResp>),
  ingest: (fd: FormData) => fetch(apiUrl('/api/ingest'), { method: 'POST', body: fd }).then(j<{ job_id: string }>),
  job: (id: string) => fetch(apiUrl(`/api/ingest/${id}`), { cache: 'no-store' }).then(j<{ status: string; error?: string; chunks?: number }>),
  metrics: () => fetch(apiUrl('/api/metrics'), { cache: 'no-store' }).then(j<Metrics>),
}
