import { useState } from 'react'
import { money } from '../api.js'

export default function BudgetSettings({ budgets, onSave, onClose }) {
  const [values, setValues] = useState(() =>
    Object.fromEntries(Object.entries(budgets).map(([k, v]) => [k, String(v)])))
  const [error, setError] = useState('')

  const save = (e) => {
    e.preventDefault()
    const parsed = {}
    for (const [k, v] of Object.entries(values)) {
      const n = parseFloat(v)
      if (!(n >= 0)) return setError(`Enter a number of 0 or more for ${k}`)
      parsed[k] = n
    }
    onSave(parsed)
  }

  return (
    <div className="overlay" role="dialog" aria-modal="true" aria-labelledby="set-h">
      <form className="card pad modal" onSubmit={save}>
        <h2 id="set-h" className="mb6">Edit monthly budget</h2>
        <p className="muted small mb12">Set a budget for each category. Your monthly budget is the total.</p>
        <div className="budgetgrid">
          {Object.keys(values).map((k) => (
            <label key={k} className="field">{k} (£)
              <input inputMode="decimal" value={values[k]}
                onChange={(e) => { setValues({ ...values, [k]: e.target.value }); setError('') }} />
            </label>
          ))}
        </div>
        <div className="modaltotal">
          <span>Monthly budget (total)</span>
          <span>{money(Object.values(values).reduce((t, v) => t + (parseFloat(v) || 0), 0))}</span>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        <div className="modalbtns">
          <button type="button" className="secondary" onClick={onClose}>Cancel</button>
          <button type="submit" className="primary">Save budgets</button>
        </div>
      </form>
    </div>
  )
}
