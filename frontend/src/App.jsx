import { useEffect, useState } from 'react'
import { api } from './api.js'
import Icon from './components/Icon.jsx'
import SummaryCards from './components/SummaryCards.jsx'
import AddPayment from './components/AddPayment.jsx'
import Evaluation from './components/Evaluation.jsx'
import BudgetBars from './components/BudgetBars.jsx'
import SpendingDonut from './components/SpendingDonut.jsx'
import RecentPayments from './components/RecentPayments.jsx'
import AiExplain from './components/AiExplain.jsx'
import BudgetSettings from './components/BudgetSettings.jsx'
import ModelResults from './components/ModelResults.jsx'
import Hero from './components/Hero.jsx'
import UploadStatement from './components/UploadStatement.jsx'

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August',
  'September', 'October', 'November', 'December']

export default function App() {
  const [s, setS] = useState(null)
  const [last, setLast] = useState(null)       // latest payment + prediction + evaluation
  const [metrics, setMetrics] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [editing, setEditing] = useState(false)

  const run = async (fn) => {
    setError('')
    try { return await fn() } catch (e) {
      setError(e.message.includes('fetch') || e.message.includes('Failed')
        ? 'Can’t reach the backend. Start it with: uvicorn backend.main:app --port 8000'
        : e.message)
      return null
    }
  }

  useEffect(() => {
    run(async () => setS(await api.state()))
    api.metrics().then(setMetrics).catch(() => {})
  }, [])

  const addPayment = async (desc, amount) => {
    setBusy(true)
    const r = await run(() => api.addPayment(desc, amount))
    setBusy(false)
    if (r) { setLast(r); setS(r.state); return true }
    return false
  }
  // Upload a statement: errors are shown inside the upload box, not as a banner.
  const uploadStatement = async (filename, text) => {
    setError('')
    try {
      const r = await api.upload(filename, text)
      setS(r.state)
      return r
    } catch (e) {
      return { error: e.message.includes('fetch') || e.message.includes('Failed')
        ? 'Can’t reach the backend. Start it with: uvicorn backend.main:app --port 8000'
        : e.message }
    }
  }
  const update = (fn) => async (...args) => { const r = await run(() => fn(...args)); if (r) setS(r) }
  // User picks the category for the latest payment (low-confidence prompt).
  const pickCategory = async (category) => {
    const r = await run(() => api.correct(last.payment.id, category))
    if (r) {
      const { payment, evaluation, ...state } = r
      setS(state)
      setLast({ ...last, payment, evaluation })
    }
  }

  if (!s) {
    return <div className="loading">{error || 'Loading the planner…'}</div>
  }
  const d = new Date(s.today)

  return (
    <div className="app">
      <header className="topbar">
        <div className="topinner">
          <div className="brand">
            <span className="logo"><Icon name="logo" size={20} color="#06202E" strokeWidth={2.4} /></span>
            <span>Smart Money Planner</span>
          </div>
          <div className="topright">
            <span className="muted small">{MONTHS[d.getMonth()]} · Day {s.day} of {s.days_in_month}</span>
            <button type="button" className="secondary sm" onClick={update(api.demo)}>Load demo month</button>
            <button type="button" className="secondary sm" onClick={() => { setLast(null); update(api.reset)() }}>Reset</button>
          </div>
        </div>
      </header>

      <Hero />

      <main className="main">
        <div className="titlerow">
          <div>
            <h1>Your money this month</h1>
            <p className="muted">Every payment is checked the moment it happens, not at month end.</p>
          </div>
          <span className="status"><i />AI categoriser active</span>
        </div>
        {error && <p className="error banner" role="alert">{error}</p>}

        <SummaryCards s={s} onEdit={() => setEditing(true)} />

        <div className="columns">
          <div className="colmain">
            <AddPayment onAdd={addPayment} busy={busy}>
              <UploadStatement onUpload={uploadStatement} onCorrect={update(api.correct)}
                categories={s.categories} />
            </AddPayment>
            <Evaluation result={last} categories={s.categories} onPick={pickCategory} />
            <BudgetBars s={s} onEdit={() => setEditing(true)} />
            <ModelResults metrics={metrics} />
          </div>
          <aside className="colside">
            <SpendingDonut s={s} />
            <RecentPayments s={s} onCorrect={update(api.correct)} onDelete={update(api.remove)} />
            <AiExplain prediction={last?.prediction} />
          </aside>
        </div>
      </main>

      <footer className="footer">
        <div className="footinner">
          <span>Developed by <strong>Joyal Jomon</strong></span>
          <span className="dot" aria-hidden="true">·</span>
          <span>Ulster University</span>
          <span className="dot" aria-hidden="true">·</span>
          <span>COM737 Deep Learning and NLP</span>
        </div>
      </footer>

      {editing && (
        <BudgetSettings budgets={s.budget_settings} onClose={() => setEditing(false)}
          onSave={async (b) => { await update(api.setBudgets)(b); setEditing(false) }} />
      )}
    </div>
  )
}
