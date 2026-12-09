import { useRef, useState } from 'react'
import Icon from './Icon.jsx'
import { CATEGORY_STYLE, money } from '../api.js'

const MAX_MB = 2

// Upload a bank statement (CSV or text). The server reads every line,
// the model categorises each one, and all of them are added as payments.
export default function UploadStatement({ onUpload, onCorrect, categories }) {
  const input = useRef(null)
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  const readFile = async (file) => {
    if (!file) return
    setError('')
    setResult(null)
    if (!/\.(csv|txt)$/i.test(file.name)) {
      return setError('Upload a .csv or .txt statement. Most bank apps can export one ("Download statement > CSV").')
    }
    if (file.size > MAX_MB * 1024 * 1024) return setError(`The file is over ${MAX_MB} MB.`)
    setBusy(true)
    const text = await file.text()
    const r = await onUpload(file.name, text)
    setBusy(false)
    if (input.current) input.current.value = ''
    if (r?.error) setError(r.error)
    else if (r) setResult(r)
  }

  const fix = async (p, category) => {
    await onCorrect(p.id, category)
    setResult((res) => ({
      ...res,
      payments: res.payments.map((x) => (x.id === p.id ? { ...x, category, needs_check: false, corrected: true } : x)),
    }))
  }

  const toCheck = result ? result.payments.filter((p) => p.needs_check || p.corrected) : []

  return (
    <div className="upload">
      <div className="ordivider"><span>or upload a bank statement</span></div>
      <label
        className={`dropzone ${drag ? 'drag' : ''} ${busy ? 'busy' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); readFile(e.dataTransfer.files[0]) }}>
        <input ref={input} type="file" accept=".csv,.txt,text/csv,text/plain" className="sr-only"
          disabled={busy} onChange={(e) => readFile(e.target.files[0])} />
        <Icon name="upload" size={26} color="var(--accent)" />
        <span className="strong">{busy ? 'Reading your statement…' : 'Choose a statement file or drag it here'}</span>
        <span className="muted small">CSV or TXT, up to {MAX_MB} MB. Each line is read and categorised automatically.</span>
      </label>
      <p className="muted small mt8">
        No statement to hand? <a href="/sample-statement.csv" download>Download a sample statement</a>, then upload it.
      </p>
      {error && <p className="error" role="alert">{error}</p>}

      {result && (
        <div className="uploadresult" role="status">
          <div className="strong">
            Imported {result.imported} payment{result.imported === 1 ? '' : 's'} from {result.filename}
          </div>
          <div className="muted small">
            {result.duplicates > 0 && <>{result.duplicates} already added, skipped. </>}
            {result.skipped > 0 && <>{result.skipped} line{result.skipped === 1 ? '' : 's'} without an amount, skipped. </>}
            {result.unsure > 0
              ? <>{result.unsure} need{result.unsure === 1 ? 's' : ''} checking: the model wasn’t sure.</>
              : <>The model was confident about every line.</>}
          </div>
          <div className="catcounts">
            {Object.entries(result.by_category).sort((a, b) => b[1] - a[1]).map(([c, n]) => (
              <span key={c} className="catcount" style={{ background: CATEGORY_STYLE[c].bg, color: CATEGORY_STYLE[c].ink }}>
                {c} · {n}
              </span>
            ))}
          </div>
          {toCheck.length > 0 && (
            <>
              <div className="small strong mt12">Please check these</div>
              <ul className="paylist">
                {toCheck.map((p) => {
                  const cs = CATEGORY_STYLE[p.category]
                  return (
                    <li key={p.id}>
                      <div className="paymain">
                        <div className="mono ellipsis" title={p.description}>{p.description}</div>
                        <div className="paymeta">
                          <label className="sr-only" htmlFor={`up-${p.id}`}>Category for {p.description}</label>
                          <select id={`up-${p.id}`} className="catselect" value={p.category}
                            style={{ background: cs.bg, color: cs.ink }}
                            onChange={(e) => fix(p, e.target.value)}>
                            {categories.map((c) => <option key={c} value={c}>{c}</option>)}
                          </select>
                          <span>{p.corrected ? 'corrected by you' : `model ${Math.round(p.confidence * 100)}%`}</span>
                        </div>
                      </div>
                      <span className="amt">{money(p.amount)}</span>
                    </li>
                  )
                })}
              </ul>
            </>
          )}
        </div>
      )}
    </div>
  )
}
