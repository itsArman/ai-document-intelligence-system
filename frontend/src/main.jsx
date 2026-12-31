import React, { useCallback, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'

// No access key/auth by default: reviewers run this with zero credentials
// (see SECURITY.md). If the operator enabled AUTH_ENABLED=1, the key is
// asked once and kept in sessionStorage only.
const headers = (extra = {}) => {
  const key = sessionStorage.getItem('docintel_api_key')
  return key ? { ...extra, 'X-API-Key': key } : { ...extra }
}

async function api(path, options = {}, retried = false) {
  const res = await fetch('/api' + path, { ...options, headers: headers(options.headers) })
  const data = await res.json().catch(() => ({}))
  if (res.status === 401 && !retried) {
    // Single prompt + single retry only: a wrong key must never loop.
    const key = window.prompt('This deployment requires an API key:')
    if (key) {
      sessionStorage.setItem('docintel_api_key', key)
      return api(path, options, true)
    }
  }
  if (!res.ok) {
    if (res.status === 401) sessionStorage.removeItem('docintel_api_key')
    const detail = data.detail || {}
    throw new Error(detail.message || (typeof detail === 'string' ? detail : '')
      || `Request failed (${res.status})`)
  }
  return data
}

const FIELDS = ['invoice_number', 'invoice_date', 'due_date', 'po_number',
  'supplier_name', 'supplier_address', 'supplier_phone', 'supplier_email', 'tax_id',
  'customer_name', 'customer_address', 'subtotal', 'tax', 'discount',
  'shipping_charge', 'total', 'amount_paid', 'balance_due', 'currency', 'payment_terms']
const NUMERIC = ['subtotal', 'tax', 'total', 'discount', 'shipping_charge',
  'amount_paid', 'balance_due']
const REQUIRED = ['invoice_number', 'invoice_date', 'supplier_name', 'total']
const PAGE_SIZE = 50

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
  button.danger { background: #b42318; border-color: #b42318; color: #fff; }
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
  .b-quarantined { background: #3b0a0a; color: #ffd7d7; }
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
  .modal-backdrop { position: fixed; inset: 0; background: rgba(10,20,35,.55);
    display: flex; align-items: center; justify-content: center; z-index: 50; padding: 1rem; }
  .modal { background: #fff; border-radius: 12px; max-width: 1100px; width: 100%;
    max-height: 92vh; overflow: auto; padding: 1.2rem; }
  .review-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  @media (max-width: 820px) { .review-grid { grid-template-columns: 1fr; } }
  .preview img { max-width: 100%; border: 1px solid #dde4ec; border-radius: 8px; }
  .preview img.zoom { max-width: none; width: 180%; cursor: zoom-out; }
  .preview iframe { width: 100%; height: 520px; border: 1px solid #dde4ec; border-radius: 8px; }
  .problem { border: 1px solid #e7c3f5; background: #faf2fe; border-radius: 8px;
    padding: .7rem .9rem; margin-bottom: .7rem; }
  .problem label { display: block; margin-top: .4rem; }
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

function ReviewModal({ doc, onClose, onSaved, onNext, hasNext }) {
  const [previewUrl, setPreviewUrl] = useState('')
  const [zoom, setZoom] = useState(false)
  const [values, setValues] = useState({})
  const [saving, setSaving] = useState(false)
  const [msg, setMsg] = useState('')
  const [newField, setNewField] = useState('')
  const [newValue, setNewValue] = useState('')
  const patchField = async (field, value, action = 'set') => {
    const updated = await api(`/documents/${doc.id}/correct`, {
      method: 'PATCH', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ field, value, action }),
    })
    await onSaved(updated)
    return updated
  }
  const closeRef = useRef(null)
  const ext = (doc.filename.split('.').pop() || '').toLowerCase()
  const isImage = ['jpg', 'jpeg', 'png'].includes(ext)
  const isTiff = ['tiff', 'tif'].includes(ext)  // browsers cannot render TIFF in <img>
  const errors = doc.errors || []
  const lowConf = FIELDS.filter(f => {
    const c = doc.result?._field_meta?.[f]?.confidence
    return doc.result?.[f] != null && c != null && c < 0.7
  })
  const problemFields = [...new Set([
    ...errors.map(e => e.field).filter(f => FIELDS.includes(f)), ...lowConf,
    ...(errors.some(e => e.code === 'TOTAL_MISMATCH')
      ? ['subtotal', 'tax', 'discount', 'shipping_charge', 'total'] : []),
  ])]

  useEffect(() => {
    let url = ''
    fetch(`/api/documents/${doc.id}/original`, { headers: headers() })
      .then(r => (r.ok ? r.blob() : Promise.reject(new Error('preview unavailable'))))
      .then(b => { url = URL.createObjectURL(b); setPreviewUrl(url) })
      .catch(() => setPreviewUrl(''))
    closeRef.current?.focus()
    const onKey = e => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => { window.removeEventListener('keydown', onKey)
                   if (url) URL.revokeObjectURL(url) }
  }, [doc.id, onClose])

  const save = async () => {
    setSaving(true); setMsg('')
    try {
      // Validate every numeric edit first: 'abc' must never become
      // NaN -> JSON null and silently clear the field (and no partial save).
      const edits = []
      for (const f of problemFields) {
        const raw = values[f]
        if (raw === undefined || raw === '' || String(raw) === String(doc.result?.[f] ?? '')) continue
        const value = NUMERIC.includes(f) ? Number(String(raw).trim()) : raw
        if (NUMERIC.includes(f) && !Number.isFinite(value)) {
          setMsg(`"${raw}" is not a valid number for ${f} — nothing saved.`)
          return
        }
        edits.push([f, value])
      }
      let updated = doc
      for (const [f, value] of edits) {
        updated = await api(`/documents/${doc.id}/correct`, {
          method: 'PATCH', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ field: f, value }),
        })
      }
      await onSaved(updated)
      if (!updated.manual_review) {
        if (hasNext) onNext()
        else onClose()
      } else {
        setMsg('Saved, but still needs review: ' +
          (updated.errors || []).map(e => e.code).join(', '))
      }
    } catch (e) { setMsg(e.message) } finally { setSaving(false) }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true"
           aria-label={`Review ${doc.filename}`} onClick={e => e.stopPropagation()}>
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <h2>Manual review — {doc.filename}</h2>
          <button ref={closeRef} className="secondary" onClick={onClose}>Close (Esc)</button>
        </div>
        <div className="review-grid">
          <div className="preview">
            <h3>Original document</h3>
            {isImage && previewUrl
              ? <img src={previewUrl} alt={`Original ${doc.filename}`}
                     className={zoom ? 'zoom' : ''} onClick={() => setZoom(!zoom)}
                     title="Click to zoom" />
              : ext === 'pdf' && previewUrl
                ? <iframe src={previewUrl} title={`Original ${doc.filename}`} />
                : <>
                    {isTiff && previewUrl && (
                      <p><a href={previewUrl} download={doc.filename}>
                        Download original TIFF</a>{' '}
                        <span className="muted">(browsers cannot preview TIFF inline;
                        extracted text below)</span></p>)}
                    <pre>{doc.extracted_text || '(no preview — download via export)'}</pre>
                  </>}
          </div>
          <div>
            <h3>Sections to review</h3>
            {errors.length === 0 && lowConf.length === 0 &&
              <p className="muted">No validation errors — low-confidence or AI-flagged.</p>}
            {errors.map((e, i) => (
              <div className="problem" key={i}>
                <b>{e.code}</b>{e.field ? <> — section: <b>{e.field}</b></> : null}
                <div>{e.message}</div>
                {e.code === 'TOTAL_MISMATCH' && doc.result && (
                  <div className="muted">Math: subtotal {doc.result.subtotal} + tax {doc.result.tax}
                    {' '}- discount {doc.result.discount ?? 0} + shipping {doc.result.shipping_charge ?? 0}
                    {' '}vs total {doc.result.total}</div>)}
              </div>))}
            {lowConf.map(f => (
              <div className="problem" key={f}><b>LOW_CONFIDENCE</b> — section: <b>{f}</b>
                <div>Extracted “{String(doc.result[f])}” with confidence{' '}
                  {doc.result._field_meta[f].confidence}. Check against the original.</div>
              </div>))}
            {problemFields.map(f => (
              <div className="problem" key={'edit-' + f}>
                <label><b>{f}</b> (extracted: {String(doc.result?.[f] ?? 'null')})
                  <input style={{ display: 'block', width: '100%', marginTop: '.3rem' }}
                    defaultValue={doc.result?.[f] ?? ''}
                    onChange={e => setValues({ ...values, [f]: e.target.value })} />
                </label>
              </div>))}
            <h3>Fields in this document</h3>
            {Object.entries(doc.result?.extra_fields || {}).map(([k, v]) => (
              <div className="problem" key={'dyn-' + k}>
                <b>{k}</b>: {v}{' '}
                <button className="secondary" onClick={async () => {
                  try { await patchField(k, null, 'remove') } catch (e) { setMsg(e.message) }
                }}>Remove field</button>
              </div>))}
            <div className="row">
              <input placeholder="New field name" value={newField}
                onChange={e => setNewField(e.target.value)} aria-label="New field name" />
              <input placeholder="Value" value={newValue}
                onChange={e => setNewValue(e.target.value)} aria-label="New field value" />
              <button className="secondary" disabled={!newField.trim() || !newValue.trim()}
                onClick={async () => {
                  try {
                    await patchField(newField.trim(), newValue.trim())
                    setNewField(''); setNewValue('')
                  } catch (e) { setMsg(e.message) }
                }}>Add field</button>
            </div>
            {msg && <p role="alert">{msg}</p>}
            <div className="row">
              <button onClick={save} disabled={saving}>
                {saving ? 'Saving…' : 'Fix & update'}</button>
              {hasNext && <button className="secondary" onClick={onNext}>Next review item</button>}
            </div>
            <h3>Extracted text</h3>
            <pre>{doc.extracted_text || '(none)'}</pre>
          </div>
        </div>
      </div>
    </div>
  )
}


function App() {
  const [docs, setDocs] = useState([])
  const [stats, setStats] = useState(null)
  const [health, setHealth] = useState(null)
  const [selectedId, setSelectedId] = useState(null)
  const [selectedDoc, setSelectedDoc] = useState(null)
  const [total, setTotal] = useState(0)
  const [loadingMore, setLoadingMore] = useState(false)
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
  const [searchMeta, setSearchMeta] = useState(null)
  const [searchScores, setSearchScores] = useState({})
  const [filterCurrency, setFilterCurrency] = useState('')
  const [filterMinTotal, setFilterMinTotal] = useState('')
  const [filterMaxTotal, setFilterMaxTotal] = useState('')
  const [filterDateFrom, setFilterDateFrom] = useState('')
  const [filterDateTo, setFilterDateTo] = useState('')
  const [reviewId, setReviewId] = useState(null)
  const [checked, setChecked] = useState(() => new Set())
  const [confirmClear, setConfirmClear] = useState(false)
  const [clearText, setClearText] = useState('')
  const [newField, setNewField] = useState('')
  const [newValue, setNewValue] = useState('')
  const selectAllRef = useRef(null)
  const fileRef = useRef(null)
  const detailRef = useRef(null)
  const filterKeyRef = useRef('')
  const searchingRef = useRef(false)
  const selectedIdRef = useRef(null)
  const updateSearching = v => { searchingRef.current = v; setSearching(v) }
  const changeSelectedId = id => { selectedIdRef.current = id; setSelectedId(id) }

  // Detail panel is keyed by ID, independent of the list page: polling or
  // new uploads pushing the document out of the latest 50 must never make
  // the panel (or typed corrections) disappear.
  const selected = selectedDoc && selectedDoc.id === selectedId ? selectedDoc : null

  const load = useCallback(async () => {
    if (searchingRef.current) {
      // Polling/refresh while search results are shown: update stats only,
      // never replace the result list the user is looking at.
      try { setStats(await api('/stats')) } catch { /* keep last stats */ }
      setLoading(false)
      return
    }
    try {
      const params = new URLSearchParams({ limit: String(PAGE_SIZE) })
      if (statusFilter) params.set('status', statusFilter)
      if (reviewOnly) params.set('manual_review', 'true')
      const [list, st] = await Promise.all([
        api(`/documents?${params}`), api('/stats')])
      const key = `${statusFilter}|${reviewOnly}`
      setDocs(prev => {
        if (filterKeyRef.current !== key) { filterKeyRef.current = key; return list.documents }
        const fresh = new Set(list.documents.map(d => d.id))
        return [...list.documents, ...prev.filter(d => !fresh.has(d.id))]
      })
      setTotal(list.total)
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
    const t = setInterval(load, 5000)
    return () => clearInterval(t)
  }, [docs, load])
  const refreshSelected = useCallback(async id => {
    if (!id) return
    try {
      const [doc, hist] = await Promise.all([
        api(`/documents/${id}`), api(`/documents/${id}/history`)])
      if (selectedIdRef.current !== id) return  // user moved on; drop stale reply
      setSelectedDoc(doc)
      setHistory(hist.history)
    } catch { /* keep last fetched copy; panel must not vanish on a poll hiccup */ }
  }, [])
  useEffect(() => {
    if (!selectedId) { setHistory([]); setSelectedDoc(null); return }
    refreshSelected(selectedId)
  }, [selectedId, refreshSelected])
  // Keep the open detail fresh while that document itself is processing.
  useEffect(() => {
    if (!selected || (selected.status !== 'queued' && selected.status !== 'processing')) return
    const t = setInterval(() => refreshSelected(selected.id), 5000)
    return () => clearInterval(t)
  }, [selected, refreshSelected])

  const selectDoc = d => {
    changeSelectedId(d.id)
    setSelectedDoc(d)
    setEdit({})
    requestAnimationFrame(() =>
      detailRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
  }

  const loadMore = async () => {
    setLoadingMore(true)
    try {
      const params = new URLSearchParams({
        limit: String(PAGE_SIZE), offset: String(docs.length) })
      if (statusFilter) params.set('status', statusFilter)
      if (reviewOnly) params.set('manual_review', 'true')
      const list = await api(`/documents?${params}`)
      setDocs(prev => {
        const seen = new Set(prev.map(d => d.id))
        return [...prev, ...list.documents.filter(d => !seen.has(d.id))]
      })
      setTotal(list.total)
    } catch (e) { setError(e.message) } finally { setLoadingMore(false) }
  }

  const uploadFiles = async fileList => {
    const files = [...fileList]
    if (!files.length) return
    setUploading(true)
    setError('')
    try {
      const fd = new FormData()
      files.forEach(f => fd.append('files', f))
      await api('/documents/upload', { method: 'POST', body: fd })
      updateSearching(false); setSearchMeta(null); setSearchScores({})
      await load()
    } catch (e) {
      setError(e.message)
    } finally {
      setUploading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const search = async () => {
    const filters = {
      currency: filterCurrency.trim().toUpperCase(),
      min_total: filterMinTotal.trim(), max_total: filterMaxTotal.trim(),
      date_from: filterDateFrom, date_to: filterDateTo,
    }
    const active = Object.entries(filters).filter(([, v]) => v !== '')
    if (!query.trim() && !active.length) return
    for (const k of ['min_total', 'max_total']) {
      if (filters[k] && !Number.isFinite(Number(filters[k]))) {
        setError(`${k.replace('_', ' ')} must be a number.`); return
      }
    }
    if (filters.min_total && filters.max_total
        && Number(filters.min_total) > Number(filters.max_total)) {
      setError('Min total must not exceed max total.'); return
    }
    if (filters.date_from && filters.date_to && filters.date_from > filters.date_to) {
      setError('Date from must not be after date to.'); return
    }
    try {
      const params = new URLSearchParams({ mode })
      if (query.trim()) params.set('q', query.trim())
      active.forEach(([k, v]) => params.set(k, v))
      const r = await api(`/search?${params}`)
      setDocs(r.results.map(x => x.document))
      setSearchScores(Object.fromEntries(
        r.results.map(x => [x.document.id, x.score ?? null])))
      setSearchMeta({ mode: r.mode || mode, note: r.note || '',
                      embeddingModel: r.embedding_model || '' })
      updateSearching(true)
      setError('')
    } catch (e) { setError(e.message) }
  }

  const correct = async field => {
    const raw = edit[field]
    if (raw === undefined || raw === '') return
    const value = NUMERIC.includes(field) ? Number(String(raw).trim()) : raw
    if (NUMERIC.includes(field) && !Number.isFinite(value)) {
      setError(`"${raw}" is not a valid number for ${field} — nothing saved.`)
      return
    }
    try {
      const updated = await api(`/documents/${selected.id}/correct`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ field, value }),
      })
      if (updated?.id) setDocs(prev => prev.map(d => (d.id === updated.id ? updated : d)))
      setEdit({ ...edit, [field]: '' })
      await Promise.all([load(), refreshSelected(selected.id)])
    } catch (e) { setError(e.message) }
  }

  const patchField = async (field, value, action = 'set') => {
    try {
      const updated = await api(`/documents/${selected.id}/correct`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ field, value, action }),
      })
      if (updated?.id) setDocs(prev => prev.map(d => (d.id === updated.id ? updated : d)))
      await Promise.all([load(), refreshSelected(selected.id)])
    } catch (e) { setError(e.message) }
  }

  const deleteSelected = async () => {
    if (!checked.size) return
    if (!window.confirm(`Delete ${checked.size} selected record(s)? This cannot be undone.`)) return
    try {
      await api('/documents/delete-selected', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids: [...checked] }),
      })
      setDocs(prev => prev.filter(d => !checked.has(d.id)))
      setChecked(new Set())
      if (selectedId && checked.has(selectedId)) changeSelectedId(null)
      await load()
    } catch (e) { setError(e.message) }
  }

  const clearAll = async () => {
    try {
      await api('/documents', {
        method: 'DELETE', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ confirm: true }),
      })
      setConfirmClear(false); setClearText('')
      setChecked(new Set()); changeSelectedId(null); setDocs([]); setTotal(0)
      await load()
    } catch (e) { setError(e.message) }
  }

  const reprocess = async (e, id) => {
    e.stopPropagation()
    try { await api(`/documents/${id}/reprocess`, { method: 'POST' }); await load() }
    catch (err) { setError(err.message) }
  }

  const exportResults = async (format, ids = null, retried = false) => {
    try {
      const qs = ids ? `&ids=${encodeURIComponent(ids.join(','))}` : ''
      const res = await fetch(`/api/export?format=${format}${qs}`, { headers: headers() })
      if (res.status === 401 && !retried) {
        const key = window.prompt('This deployment requires an API key:')
        if (key) { sessionStorage.setItem('docintel_api_key', key); return exportResults(format, ids, true) }
      }
      if (!res.ok) throw new Error(`Export failed (${res.status})`)
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = ids ? `invoice-results-selected.${format}` : `invoice-results.${format}`
      a.click()
      URL.revokeObjectURL(url)
    } catch (e) { setError(e.message) }
  }

  // Selection is a Set of ids kept outside the list page, so it survives
  // pagination, polling and filtering until the user clears it.
  const toggleChecked = id => setChecked(prev => {
    const next = new Set(prev)
    if (next.has(id)) next.delete(id); else next.add(id)
    return next
  })
  const pageIds = docs.map(d => d.id)
  const pageChecked = pageIds.filter(id => checked.has(id)).length
  const allPageChecked = pageIds.length > 0 && pageChecked === pageIds.length
  useEffect(() => {
    if (selectAllRef.current)
      selectAllRef.current.indeterminate = pageChecked > 0 && !allPageChecked
  }, [pageChecked, allPageChecked])
  const togglePage = () => setChecked(prev => {
    const next = new Set(prev)
    if (allPageChecked) pageIds.forEach(id => next.delete(id))
    else pageIds.forEach(id => next.add(id))
    return next
  })

  const reviewDocs = docs.filter(d => d.manual_review)
  // List rows are summaries (no extracted_text); fetch the full record
  // only for the one document opened in the review popup.
  const [reviewFull, setReviewFull] = useState(null)
  useEffect(() => {
    if (!reviewId) { setReviewFull(null); return }
    let live = true
    api(`/documents/${reviewId}`).then(d => { if (live) setReviewFull(d) }).catch(() => {})
    return () => { live = false }
  }, [reviewId])
  const reviewDoc = (reviewFull && reviewFull.id === reviewId)
    ? reviewFull : docs.find(d => d.id === reviewId) || null
  const nextReview = () => {
    const rest = reviewDocs.filter(d => d.id !== reviewId)
    setReviewId(rest.length ? rest[0].id : null)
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
           {' '}Local LLM extraction: <b>{health.llm?.active
             ? `ready (${health.llm.model})`
             : health.llm?.reason === 'model_not_pulled'
               ? 'Ollama found, model not pulled — rules-only'
               : health.llm?.reason === 'off' ? 'off — rules-only'
               : 'not detected — rules-only (install Ollama for label-less invoices)'}</b>.
           {' '}Semantic search: <b>{health.semantic_backend === 'embeddings'
             ? `embeddings (${health.embedding_model})` : 'TF-IDF fallback'}</b>.
           {' '}Queue: <b>persistent</b>, DB: <b>{health.database || 'sqlite'}</b>.
           {' '}Bangla OCR: <b>{health.bangla_ocr_available
             ? 'ready (Tesseract ben+eng)'
             : health.bangla_ocr?.reason === 'ben_data_missing'
               ? 'not ready — Bengali (ben) data missing; restart via START to auto-download it'
               : 'not ready — Tesseract not installed; restart via START to auto-install it'}</b>.
           {' '}Mode: <b>{health.performance_mode || 'balanced'}</b>, workers: <b>{health.worker_concurrency}</b> (OCR {health.ocr_concurrency ?? 1} at a time), max <b>{health.max_files_per_upload}</b> files/upload.
           {' '}Security guard: <b>on</b> (upload quarantine, headers, rate limit; no access key by design).</>}</p>
      </header>

      {error && <div className="error" role="alert">{error}</div>}

      <section className="cards" aria-label="Summary statistics">
        <div className="card"><div className="num">{stats?.total ?? '—'}</div><div className="lbl">Documents</div></div>
        <div className="card"><div className="num">{stats?.by_status?.completed ?? 0}</div><div className="lbl">Completed</div></div>
        <div className="card"><div className="num">{(stats?.by_status?.processing ?? 0) + (stats?.by_status?.queued ?? 0)}</div><div className="lbl">Processing / queued</div></div>
        <div className="card"><div className="num">{stats?.by_status?.failed ?? 0}</div><div className="lbl">Failed</div></div>
        <div className="card"><div className="num">{stats?.by_status?.quarantined ?? 0}</div><div className="lbl">Quarantined (security)</div></div>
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
          <p><b>Drop invoice files here</b> or choose files (up to 2000 at once).
             Processing runs in parallel in the background; the list loads
             {PAGE_SIZE} documents at a time (Load more for older ones),
             export all includes everything, or tick rows to export only selected.</p>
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
            <option value="semantic">Semantic</option>
          </select></label>
          <button onClick={search}>Search</button>
          <label>Currency <input value={filterCurrency} size={5} placeholder="BDT"
            onChange={e => setFilterCurrency(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && search()} /></label>
          <label>Min total <input type="number" step="any" value={filterMinTotal}
            style={{ width: '7rem' }} onChange={e => setFilterMinTotal(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && search()} /></label>
          <label>Max total <input type="number" step="any" value={filterMaxTotal}
            style={{ width: '7rem' }} onChange={e => setFilterMaxTotal(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && search()} /></label>
          <label>Invoice date from <input type="date" value={filterDateFrom}
            onChange={e => setFilterDateFrom(e.target.value)} /></label>
          <label>to <input type="date" value={filterDateTo}
            onChange={e => setFilterDateTo(e.target.value)} /></label>
          <label>Status <select value={statusFilter} onChange={e => setStatusFilter(e.target.value)}>
            <option value="">All</option><option>queued</option><option>processing</option>
            <option>completed</option><option>failed</option><option>quarantined</option>
          </select></label>
          <label><input type="checkbox" checked={reviewOnly}
            onChange={e => setReviewOnly(e.target.checked)} /> Manual review only</label>
          <button className="secondary" onClick={() => {
            updateSearching(false); setSearchMeta(null); setSearchScores({}); load()
          }}>Show all</button>
          <button onClick={() => exportResults('xlsx')}>Export all Excel</button>
          <button className="secondary" onClick={() => exportResults('csv')}>Export all CSV</button>
          <button className="secondary" onClick={() => exportResults('json')}>Export all JSON</button>
          <button disabled={checked.size === 0}
            onClick={() => exportResults('xlsx', [...checked])}>
            Export selected Excel ({checked.size})</button>
          <button className="secondary" disabled={checked.size === 0}
            onClick={() => exportResults('csv', [...checked])}>
            Export selected CSV ({checked.size})</button>
          <button className="secondary" disabled={checked.size === 0}
            onClick={() => exportResults('json', [...checked])}>
            Export selected JSON ({checked.size})</button>
          {checked.size > 0 && (
            <button className="secondary" onClick={() => setChecked(new Set())}>
              Clear selection</button>)}
          <button className="danger" disabled={checked.size === 0} onClick={deleteSelected}>
            Delete selected ({checked.size})</button>
          <button className="danger" disabled={!stats?.total}
            onClick={() => setConfirmClear(true)}>
            Clear all records ({stats?.total ?? 0})</button>
        </div>
        {searching && (
          <p className="muted">{docs.length} search result(s){' '}
            {searchMeta && <span className="badge b-ai">{
              searchMeta.mode === 'semantic_embeddings'
                ? `Semantic · embeddings${searchMeta.embeddingModel ? ` (${searchMeta.embeddingModel})` : ''}`
                : searchMeta.mode === 'semantic_tfidf'
                  ? 'Semantic · TF-IDF fallback (lexical, not embeddings)'
                  : 'Keyword'}</span>}
            {searchMeta?.note && <> {searchMeta.note}</>}</p>)}
      </section>

      {selected && (
        <section className="panel" aria-label="Document detail" ref={detailRef}>
          <h2>{selected.filename}
            {(selected.part_total ?? 1) > 1 &&
              <span className="muted"> (part {selected.part_index}/{selected.part_total})</span>}
            {' '}<Badge status={selected.status} />{' '}
            {(selected.status === 'failed' || selected.meta?.failed_pages?.length > 0
              || (selected.errors || []).some(e => e.code === 'PAGES_FAILED')) && (
              <><button className="secondary"
                onClick={e => reprocess(e, selected.id)}>Reprocess</button>{' '}</>)}
            <button className="secondary" onClick={() => changeSelectedId(null)}>Close</button>
            {selected.manual_review && <> <span className="badge b-review">MANUAL_REVIEW_REQUIRED</span></>}</h2>
          {selected.meta && <p className="muted">
            {selected.meta.method}
            {selected.meta.pages ? ` · ${selected.meta.pages} page(s), ${selected.meta.ocr_pages} OCR` : ''}
            {selected.meta.failed_pages?.length
              ? ` · failed pages: ${selected.meta.failed_pages.join(', ')} (Reprocess retries them)` : ''}
            {selected.meta.split_reason ? ` · split: ${selected.meta.split_reason}` : ''}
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
                <tbody>{FIELDS.filter(f =>
                  selected.result[f] != null || REQUIRED.includes(f)).map(f => {
                  const meta = selected.result._field_meta?.[f] || {}
                  const conf = meta.confidence ?? 0
                  return (
                    <tr key={f}>
                      <td><b>{f}</b>{selected.result[f] == null &&
                        <> <span className="badge b-review">missing — required</span></>}</td>
                      <td>{selected.result[f] ?? <span className="muted">null</span>}</td>
                      <td><div className="conf" role="img" aria-label={`confidence ${conf}`}>
                        <div style={{ width: `${Math.round(conf * 100)}%` }} /></div>
                        <span className="muted">{conf}</span></td>
                      <td className="hide muted">{meta.source ?? '—'}</td>
                      <td><label className="muted">New {f} <input value={edit[f] || ''}
                        onChange={e => setEdit({ ...edit, [f]: e.target.value })} /></label>{' '}
                        <button className="secondary" onClick={() => correct(f)}>Save</button>{' '}
                        {selected.result[f] != null && (
                          <button className="secondary"
                            onClick={() => patchField(f, null, 'remove')}>Remove</button>)}</td>
                    </tr>)
                })}</tbody>
              </table></div>
              <h3>Extra fields (dynamic — only what this document has)</h3>
              {Object.keys(selected.result.extra_fields || {}).length > 0 ? (
                <div className="scroll"><table><tbody>
                  {Object.entries(selected.result.extra_fields).map(([k, v]) => (
                    <tr key={k}><td><b>{k}</b></td><td>{v}</td>
                      <td><label className="muted">New {k} <input value={edit[k] || ''}
                        onChange={e => setEdit({ ...edit, [k]: e.target.value })} /></label>{' '}
                        <button className="secondary"
                          onClick={() => patchField(k, edit[k])}>Save</button>{' '}
                        <button className="secondary"
                          onClick={() => patchField(k, null, 'remove')}>Remove field</button></td>
                    </tr>))}
                </tbody></table></div>
              ) : <p className="muted">No extra fields in this document.</p>}
              <div className="row">
                <input placeholder="New field name (e.g. ব্যাংক)" value={newField}
                  onChange={e => setNewField(e.target.value)} aria-label="New field name" />
                <input placeholder="Value" value={newValue}
                  onChange={e => setNewValue(e.target.value)} aria-label="New field value" />
                <button className="secondary" disabled={!newField.trim() || !newValue.trim()}
                  onClick={async () => {
                    await patchField(newField.trim(), newValue.trim())
                    setNewField(''); setNewValue('')
                  }}>Add field</button>
              </div>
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
      <section className="panel scroll" aria-label="Documents">
        {loading ? <p aria-live="polite">Loading documents…</p>
          : docs.length === 0 ? <p className="muted">No documents yet — upload an invoice to begin.</p>
          : (
          <table>
            <thead><tr><th><input type="checkbox" ref={selectAllRef}
              checked={allPageChecked} onChange={togglePage}
              aria-label="Select all documents on this page" /></th>
              <th>File</th><th>Status</th><th>Invoice</th>
              {searching && <th>Score</th>}
              <th className="hide">Supplier</th><th>Total</th><th>Review</th><th></th></tr></thead>
            <tbody>{docs.map(d => (
              <tr key={d.id} tabIndex={0} className={d.id === selectedId ? 'selected' : ''}
                  onClick={() => selectDoc(d)}
                  onKeyDown={e => e.key === 'Enter' && selectDoc(d)}>
                <td onClick={e => e.stopPropagation()}>
                  <input type="checkbox" checked={checked.has(d.id)}
                    onChange={() => toggleChecked(d.id)}
                    aria-label={`Select ${d.filename} for export`} /></td>
                <td>{d.filename}
                  {(d.part_total ?? 1) > 1 &&
                    <span className="muted"> (part {d.part_index}/{d.part_total})</span>}
                  {d.error && <div className="muted">{d.error}</div>}</td>
                <td><Badge status={d.status} />
                  {d.status === 'processing' && d.meta?.pages_total &&
                    <div className="muted">pages {d.meta.pages_done ?? 0}/{d.meta.pages_total}
                      {d.meta.failed_pages?.length
                        ? ` · failed: ${d.meta.failed_pages.join(',')}` : ''}</div>}</td>
                <td>{d.result?.invoice_number ?? '—'}</td>
                {searching && <td>{searchScores[d.id] != null
                  ? Number(searchScores[d.id]).toFixed(4) : '—'}</td>}
                <td className="hide">{d.result?.supplier_name ?? '—'}</td>
                <td>{d.result?.total ?? '—'} {d.result?.currency ?? ''}</td>
                <td>{d.manual_review && <button className="badge b-review"
                  onClick={e => { e.stopPropagation(); setReviewId(d.id) }}>MANUAL REVIEW</button>}</td>
                <td>{d.manual_review &&
                  <button className="secondary"
                    onClick={e => { e.stopPropagation(); setReviewId(d.id) }}>Review</button>}
                  {(d.status === 'failed' || d.meta?.failed_pages?.length > 0
                    || (d.errors || []).some(e => e.code === 'PAGES_FAILED')) &&
                  <button className="secondary" onClick={e => reprocess(e, d.id)}>Reprocess</button>}</td>
              </tr>))}</tbody>
          </table>)}
        {!searching && docs.length > 0 && (
          <div className="row" style={{ marginTop: '.75rem' }}>
            <span className="muted">Showing {docs.length} of {total} documents</span>
            {docs.length < total && (
              <button className="secondary" disabled={loadingMore} onClick={loadMore}>
                {loadingMore ? 'Loading…' : 'Load more'}</button>)}
          </div>)}
      </section>

      {confirmClear && (
        <div className="modal-backdrop" onClick={() => setConfirmClear(false)}>
          <div className="modal" role="dialog" aria-modal="true" aria-label="Clear all records"
               style={{ maxWidth: 520 }} onClick={e => e.stopPropagation()}>
            <h2>Clear all records?</h2>
            <p>This permanently deletes <b>{stats?.total ?? 0} document(s)</b>, their
               history and original files. This cannot be undone.
               Type <b>CLEAR</b> to confirm.</p>
            <div className="row">
              <input value={clearText} onChange={e => setClearText(e.target.value)}
                placeholder="CLEAR" aria-label="Type CLEAR to confirm" autoFocus />
              <button className="danger" disabled={clearText !== 'CLEAR'} onClick={clearAll}>
                Delete all {stats?.total ?? 0} records</button>
              <button className="secondary" onClick={() => setConfirmClear(false)}>Cancel</button>
            </div>
          </div>
        </div>)}

      {reviewDoc && (
        <ReviewModal key={reviewDoc.id + ':' + (reviewDoc.errors?.length || 0)
            + ':' + (reviewDoc.updated_at || '')}
          doc={reviewDoc} onClose={() => setReviewId(null)}
          hasNext={reviewDocs.some(d => d.id !== reviewDoc.id)}
          onNext={nextReview}
          onSaved={async updated => {
            if (updated?.id === reviewId) setReviewFull(updated)
            await load()
          }} />)}
    </div>
  )
}

createRoot(document.getElementById('root')).render(<App />)
