import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'

// Optional API key (only needed when backend API_KEY is set): VITE_API_KEY
const API_KEY = import.meta.env.VITE_API_KEY || ''
const headers = (extra = {}) => ({ ...(API_KEY ? { 'X-API-Key': API_KEY } : {}), ...extra })

async function api(path, options = {}) {
  const res = await fetch('/api' + path, { ...options, headers: headers(options.headers) })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = data.detail || {}
    throw new Error(detail.message || detail || `Request failed (${res.status})`)
  }
  return data
}

const FIELDS = ['invoice_number', 'invoice_date', 'supplier_name', 'customer_name',
  'subtotal', 'tax', 'total', 'currency']
const NUMERIC = ['subtotal', 'tax', 'total']

const css = `
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif;
         background: #f4f6f9; color: #17202a; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 1.5rem 1rem 3rem; }
  header h1 { margin: 0 0 .25rem; font-size: 1.7rem; }
  header p { margin: 0 0 1.25rem; color: #4a5a6a; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
           gap: .75rem; margin-bottom: 1rem; }
  .card { background: #fff; border: 1px solid #dde4ec; border-radius: 10px; padding: .9rem 1rem; }
  .card .num { font-size: 1.6rem; font-weight: 700; }
  .card .lbl { color: #4a5a6a; font-size: .85rem; }
  .panel { background: #fff; border: 1px solid #dde4ec; border-radius: 10px;
           padding: 1rem; margin-bottom: 1rem; }
  .drop { border: 2px dashed #9db4c8; border-radius: 10px; padding: 1.4rem;
          text-align: center; background: #f8fbfe; }
  .drop.drag { border-color: #1668b4; background: #eaf3fb; }
  .row { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; }
  input, select, button { font: inherit; padding: .45rem .6rem; border-radius: 6px;
                          border: 1px solid #b9c7d6; background: #fff; }
  button { cursor: pointer; background: #1668b4; color: #fff; border-color: #1668b4; }
  button.secondary { background: #fff; color: #1668b4; }
  button:disabled { opacity: .55; cursor: wait; }
  button:focus-visible, input:focus-visible, select:focus-visible,
  tr[tabIndex]:focus-visible { outline: 3px solid #7db8e8; outline-offset: 1px; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: .5rem .6rem; border-bottom: 1px solid #e4ebf2;
           vertical-align: top; }
  tbody tr { cursor: pointer; }
  tbody tr:hover, tbody tr.selected { background: #eef5fc; }
  .badge { display: inline-block; padding: .12rem .55rem; border-radius: 999px;
           font-size: .78rem; font-weight: 600; white-space: nowrap; }
  .b-completed { background: #dff3e2; color: #14632b; }
  .b-processing, .b-queued { background: #fff1cf; color: #7a5600; }
  .b-failed { background: #fbdcdc; color: #8c1d1d; }
  .b-review { background: #f3e2fd; color: #5b21b6; }
  .b-ai { background: #e0ecfd; color: #144a8c; }
  .ai-panel { border: 1px solid #bcd3f2; background: #f4f8fe; border-radius: 8px;
              padding: .8rem 1rem; margin: .8rem 0; }
  .dist { display: flex; flex-wrap: wrap; gap: .4rem; margin: .4rem 0; }
  .error { background: #fdecec; border: 1px solid #f2b8b8; color: #7a1616;
           border-radius: 8px; padding: .7rem 1rem; margin-bottom: 1rem; }
  .muted { color: #63758a; }
  .conf { height: 8px; background: #e4ebf2; border-radius: 4px; min-width: 70px; }
  .conf > div { height: 100%; border-radius: 4px; background: #2e9e5b; }
  pre { white-space: pre-wrap; word-break: break-word; background: #f7f9fc;
        border: 1px solid #e4ebf2; border-radius: 8px; padding: .8rem; max-height: 320px;
        overflow: auto; }
  .scroll { overflow-x: auto; }
  @media (max-width: 640px) { th.hide, td.hide { display: none; } }
`

function Badge({ status }) {
  return <span className={`badge b-${status}`}>{status}</span>
}


function Distribution({ dist }) {
  if (!dist || !Object.keys(dist).length) return null
  return (
    <div className="dist" aria-label="AI choice distribution">
      {Object.entries(dist).map(([k, v]) => (
        <span key={k} className="badge b-ai">{k}: {typeof v === 'number' ? v.toFixed(2) : v}</span>
      ))}
    </div>
  )
}

function AiPanel({ ai, llm }) {
  if (!ai && !llm) return null
  return (
    <div className="ai-panel" aria-label="Advisory AI decision">
      <h3>Advisory AI — Articul8 Bivia <span className="badge b-ai">second opinion only</span></h3>
      <p className="muted">Deterministic validation rules are authoritative. The AI can only
         raise a manual-review flag (disagreement / abstain / low probability) — it can
         never auto-approve over a rule failure. Only a compact feature summary is sent,
         never the document text.</p>
      {!ai || ai.status === 'disabled' ? (
        <p><b>Status: disabled</b> — no <code>ARTICUL8_API_KEY</code> configured on the
           backend, so no AI decision was requested. Rules alone decided this record.</p>
      ) : ai.status === 'stale_after_correction' ? (
        <p><b>Status: stale</b> — a field was manually corrected after the AI decision;
           reprocess the document to request a fresh advisory decision.</p>
      ) : (
        <>
          <p>Rule verdict: <b>{ai.rule_verdict}</b>
             {ai.routing && <> · AI routing: <b>{ai.routing.abstain ? 'ABSTAIN' : ai.routing.value ?? ai.routing.status}</b>
               {ai.routing.probability != null && <> (probability {ai.routing.probability})</>}
               {ai.routing.agreement != null && <> · agreement with rules: <b>{ai.routing.agreement ? 'yes' : 'NO'}</b></>}
               {ai.routing.latency_ms != null && <> · {ai.routing.latency_ms} ms</>}</>}
          </p>
          <Distribution dist={ai.routing?.distribution} />
          {ai.document_type && <p>AI document type: <b>{ai.document_type.abstain ? 'ABSTAIN' : ai.document_type.value ?? ai.document_type.status}</b>
            {ai.document_type.probability != null && <> (probability {ai.document_type.probability})</>}</p>}
          <Distribution dist={ai.document_type?.distribution} />
          {ai.total_candidate_suggestion && (
            <p>AI total-candidate suggestion (advisory only, <b>not applied</b>):{' '}
              <b>{ai.total_candidate_suggestion.abstain ? 'ABSTAIN' : ai.total_candidate_suggestion.value}</b>
              {ai.total_candidate_suggestion.suggestion_matches_extracted != null &&
                <> · matches extracted total: {ai.total_candidate_suggestion.suggestion_matches_extracted ? 'yes' : 'NO'}</>}</p>
          )}
          {ai.manual_review_raised && <p><b>Manual review raised by AI:</b> {(ai.reasons || []).join('; ')}</p>}
        </>
      )}
      {llm && llm.status !== 'disabled' && (
        <p>Free local LLM fallback ({llm.model || 'ollama'}): <b>{llm.status}</b>
          {llm.filled_fields?.length > 0 && <> · filled: {llm.filled_fields.join(', ')} (source: llm_local, grounded in text)</>}
          {llm.rejected_ungrounded_fields?.length > 0 && <> · rejected ungrounded: {llm.rejected_ungrounded_fields.join(', ')}</>}
          {llm.conflict_fields?.length > 0 && <> · conflict with rules (rule kept): {llm.conflict_fields.join(', ')}</>}
          {llm.latency_ms != null && <> · {llm.latency_ms} ms</>}</p>
      )}
    </div>
  )
}

function App() {
  const [docs, setDocs] = useState([])
  const [stats, setStats] = useState(null)
  const [health, setHealth] = useState(null)
  const [selectedId, setSelectedId] = useState(null)
  const [history, setHistory] = useState([])
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState('keyword')
  const [statusFilter, setStatusFilter] = useState('')
  const [reviewOnly, setReviewOnly] = useState(false)
  const [edit, setEdit] = useState({})
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [drag, setDrag] = useState(false)
  const [error, setError] = useState('')
  const [searching, setSearching] = useState(false)
  const fileRef = useRef(null)

  const selected = useMemo(() => docs.find(d => d.id === selectedId) || null, [docs, selectedId])

  const load = useCallback(async () => {
    try {
      const params = new URLSearchParams({ limit: '100' })
      if (statusFilter) params.set('status', statusFilter)
      if (reviewOnly) params.set('manual_review', 'true')
      const [list, st] = await Promise.all([
        api(`/documents?${params}`), api('/stats')])
      setDocs(list.documents)
      setStats(st)
      setError('')
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [statusFilter, reviewOnly])

  useEffect(() => { load() }, [load])
  useEffect(() => { api('/health').then(setHealth).catch(() => setHealth(null)) }, [])
  // Poll only while something is still processing.
  useEffect(() => {
    if (!docs.some(d => d.status === 'queued' || d.status === 'processing')) return
    const t = setInterval(load, 2500)
    return () => clearInterval(t)
  }, [docs, load])
  useEffect(() => {
    if (!selectedId) { setHistory([]); return }
    api(`/documents/${selectedId}/history`).then(r => setHistory(r.history)).catch(() => setHistory([]))
  }, [selectedId, docs])

  const uploadFiles = async fileList => {
    const files = [...fileList]
    if (!files.length) return
    setUploading(true)
    setError('')
    try {
      const fd = new FormData()
      files.forEach(f => fd.append('files', f))
      await api('/documents/upload', { method: 'POST', body: fd })
      setSearching(false)
      await load()
    } catch (e) {
      setError(e.message)
    } finally {
      setUploading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const search = async () => {
    if (!query.trim()) return
    try {
      const r = await api(`/search?q=${encodeURIComponent(query)}&mode=${mode}`)
      setDocs(r.results.map(x => x.document))
      setSearching(true)
      setError('')
    } catch (e) { setError(e.message) }
  }

  const correct = async field => {
    const raw = edit[field]
    if (raw === undefined || raw === '') return
    const value = NUMERIC.includes(field) ? parseFloat(raw) : raw
    try {
      await api(`/documents/${selected.id}/correct`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ field, value }),
      })
      setEdit({ ...edit, [field]: '' })
      await load()
    } catch (e) { setError(e.message) }
  }

  const reprocess = async (e, id) => {
    e.stopPropagation()
    try { await api(`/documents/${id}/reprocess`, { method: 'POST' }); await load() }
    catch (err) { setError(err.message) }
  }

  const exportResults = async format => {
    try {
      const res = await fetch(`/api/export?format=${format}`, { headers: headers() })
      if (!res.ok) throw new Error(`Export failed (${res.status})`)
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `invoice-results.${format}`
      a.click()
      URL.revokeObjectURL(url)
    } catch (e) { setError(e.message) }
  }

  const crossErrors = (selected?.errors || []).filter(e => e.code.includes('CROSS_VERIFY'))

  return (
    <div className="wrap">
      <style>{css}</style>
      <header>
        <h1>AI Document Intelligence</h1>
        <p>Upload invoices — PDF, JPG, PNG, TIFF, XLSX, XLS, CSV, including skewed,
           blurred and rotated scans. Missing fields stay <b>null</b> (never invented);
           uncertain records are flagged for manual review.
           {health && <> OCR engine: <b>{health.ocr_engine || 'unavailable'}</b>.
           {' '}Articul8 Bivia advisory AI: <b>{health.articul8_enabled ? 'enabled' : 'disabled (no key configured)'}</b>.
           {' '}Free local LLM fallback: <b>{health.llm_fallback_enabled ? health.llm_model : 'disabled'}</b>.</>}</p>
      </header>

      {error && <div className="error" role="alert">{error}</div>}

      <section className="cards" aria-label="Summary statistics">
        <div className="card"><div className="num">{stats?.total ?? '—'}</div><div className="lbl">Documents</div></div>
        <div className="card"><div className="num">{stats?.by_status?.completed ?? 0}</div><div className="lbl">Completed</div></div>
        <div className="card"><div className="num">{(stats?.by_status?.processing ?? 0) + (stats?.by_status?.queued ?? 0)}</div><div className="lbl">Processing / queued</div></div>
        <div className="card"><div className="num">{stats?.by_status?.failed ?? 0}</div><div className="lbl">Failed</div></div>
        <div className="card"><div className="num">{stats?.manual_review ?? 0}</div><div className="lbl">Manual review</div></div>
        <div className="card"><div className="num">{stats?.ai?.ai_agreement_rate != null
          ? `${Math.round(stats.ai.ai_agreement_rate * 100)}%` : '—'}</div>
          <div className="lbl">AI–rules agreement ({stats?.ai?.decisions ?? 0} decisions)</div></div>
      </section>

      <section className="panel">
        <div className={`drop${drag ? ' drag' : ''}`}
             onDragOver={e => { e.preventDefault(); setDrag(true) }}
             onDragLeave={() => setDrag(false)}
             onDrop={e => { e.preventDefault(); setDrag(false); uploadFiles(e.dataTransfer.files) }}>
          <p><b>Drop invoice files here</b> or choose files. Processing runs in the background.</p>
          <label>
            <span className="muted">Select files&nbsp;</span>
            <input ref={fileRef} type="file" multiple disabled={uploading}
                   accept=".pdf,.jpg,.jpeg,.png,.tiff,.tif,.xlsx,.xls,.csv"
                   onChange={e => uploadFiles(e.target.files)} />
          </label>
          {uploading && <p aria-live="polite">Uploading…</p>}
        </div>
      </section>

      <section className="panel">
        <div className="row" role="search">
          <label>Search <input value={query} onChange={e => setQuery(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && search()} placeholder="invoice, supplier, total…" /></label>
          <label>Mode <select value={mode} onChange={e => setMode(e.target.value)}>
            <option value="keyword">Keyword</option>
            <option value="semantic">Semantic (TF-IDF)</option>
          </select></label>
          <button onClick={search}>Search</button>
          <label>Status <select value={statusFilter} onChange={e => setStatusFilter(e.target.value)}>
            <option value="">All</option><option>queued</option><option>processing</option>
            <option>completed</option><option>failed</option>
          </select></label>
          <label><input type="checkbox" checked={reviewOnly}
            onChange={e => setReviewOnly(e.target.checked)} /> Manual review only</label>
          <button className="secondary" onClick={() => { setSearching(false); load() }}>Show all</button>
          <button className="secondary" onClick={() => exportResults('csv')}>Export CSV</button>
          <button className="secondary" onClick={() => exportResults('json')}>Export JSON</button>
        </div>
        {searching && <p className="muted">{docs.length} search result(s)</p>}
      </section>

      <section className="panel scroll" aria-label="Documents">
        {loading ? <p aria-live="polite">Loading documents…</p>
          : docs.length === 0 ? <p className="muted">No documents yet — upload an invoice to begin.</p>
          : (
          <table>
            <thead><tr><th>File</th><th>Status</th><th>Invoice</th>
              <th className="hide">Supplier</th><th>Total</th><th>Review</th><th></th></tr></thead>
            <tbody>{docs.map(d => (
              <tr key={d.id} tabIndex={0} className={d.id === selectedId ? 'selected' : ''}
                  onClick={() => setSelectedId(d.id)}
                  onKeyDown={e => e.key === 'Enter' && setSelectedId(d.id)}>
                <td>{d.filename}{d.error && <div className="muted">{d.error}</div>}</td>
                <td><Badge status={d.status} /></td>
                <td>{d.result?.invoice_number ?? '—'}</td>
                <td className="hide">{d.result?.supplier_name ?? '—'}</td>
                <td>{d.result?.total ?? '—'} {d.result?.currency ?? ''}</td>
                <td>{d.manual_review && <span className="badge b-review">MANUAL REVIEW</span>}</td>
                <td>{d.status === 'failed' &&
                  <button className="secondary" onClick={e => reprocess(e, d.id)}>Reprocess</button>}</td>
              </tr>))}</tbody>
          </table>)}
      </section>

      {selected && (
        <section className="panel" aria-label="Document detail">
          <h2>{selected.filename} <Badge status={selected.status} />
            {selected.manual_review && <> <span className="badge b-review">MANUAL_REVIEW_REQUIRED</span></>}</h2>
          {selected.meta && <p className="muted">
            {selected.meta.method}
            {selected.meta.pages ? ` · ${selected.meta.pages} page(s), ${selected.meta.ocr_pages} OCR` : ''}
            {selected.meta.ocr_pass ? ` · OCR pass: ${selected.meta.ocr_pass} (${selected.meta.ocr_passes_tried} tried)` : ''}
            {selected.meta.sheets ? ` · sheets: ${selected.meta.sheets.join(', ')}` : ''}
          </p>}
          {selected.errors?.length > 0 && (
            <>
              <h3>Validation errors</h3>
              <ul>{selected.errors.map((e, i) =>
                <li key={i}><b>{e.code}</b>{e.field ? ` (${e.field})` : ''}: {e.message}</li>)}</ul>
            </>)}
          {crossErrors.length > 0 && (
            <p><b>Cross-verification:</b> this invoice number was also processed from
               another document and {crossErrors.length} field(s) disagree — see errors above.</p>)}
          <AiPanel ai={selected.ai_decision} llm={selected.result?._llm} />
          {selected.result ? (
            <>
              <h3>Extracted fields</h3>
              <div className="scroll"><table>
                <thead><tr><th>Field</th><th>Value</th><th>Confidence</th>
                  <th className="hide">Source</th><th>Correct value</th></tr></thead>
                <tbody>{FIELDS.map(f => {
                  const meta = selected.result._field_meta?.[f] || {}
                  const conf = meta.confidence ?? 0
                  return (
                    <tr key={f}>
                      <td><b>{f}</b></td>
                      <td>{selected.result[f] ?? <span className="muted">null</span>}</td>
                      <td><div className="conf" role="img" aria-label={`confidence ${conf}`}>
                        <div style={{ width: `${Math.round(conf * 100)}%` }} /></div>
                        <span className="muted">{conf}</span></td>
                      <td className="hide muted">{meta.source ?? '—'}</td>
                      <td><label className="muted">New {f} <input value={edit[f] || ''}
                        onChange={e => setEdit({ ...edit, [f]: e.target.value })} /></label>{' '}
                        <button className="secondary" onClick={() => correct(f)}>Save</button></td>
                    </tr>)
                })}</tbody>
              </table></div>
              <h3>Line items</h3>
              {selected.result.line_items?.length ? (
                <div className="scroll"><table>
                  <thead><tr><th>Description</th><th>Qty</th><th>Unit price</th><th>Amount</th></tr></thead>
                  <tbody>{selected.result.line_items.map((it, i) => (
                    <tr key={i}><td>{it.description}</td><td>{it.quantity}</td>
                      <td>{it.unit_price}</td><td>{it.amount}</td></tr>))}</tbody>
                </table></div>
              ) : <p className="muted">No line items extracted.</p>}
            </>
          ) : <p className="muted">No extracted result{selected.error ? `: ${selected.error}` : ' yet.'}</p>}
          <h3>Extracted text</h3>
          <pre>{selected.extracted_text || '(none)'}</pre>
          <h3>History</h3>
          {history.length ? <ul>{history.map((h, i) =>
            <li key={i}><b>{h.event}</b> <span className="muted">{h.created_at}</span>
              {h.detail ? <> — {h.detail}</> : null}</li>)}</ul>
            : <p className="muted">No history recorded.</p>}
        </section>)}
    </div>
  )
}

createRoot(document.getElementById('root')).render(<App />)
