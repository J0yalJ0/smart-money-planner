import { useState } from 'react'

const EXAMPLES = [
  ['DELIVEROO *ORDER 4471', '17.20'],
  ['TESCO STORES 2234 BELFAST', '23.40'],
  ['UBER *TRIP', '8.50'],
  ['NETFLIX.COM', '10.99'],
  ["SMITH'S CAFE DERRY", '6.80'],
]

export default function AddPayment({ onAdd, busy, children }) {
  const [desc, setDesc] = useState('')
  const [amount, setAmount] = useState('')
  const [error, setError] = useState('')

  const submit = async (e) => {
    e.preventDefault()
    const value = parseFloat(amount)
    if (!desc.trim()) return setError('Enter the payment description from your bank app')
    if (!(value > 0)) return setError('Enter an amount above zero')
    setError('')
    const ok = await onAdd(desc.trim(), value)
    if (ok) { setDesc(''); setAmount('') }
  }

  return (
    <section className="card pad" aria-labelledby="add-h">
      <h2 id="add-h">Add a payment</h2>
      <p className="muted">Paste the line from your bank app. The AI reads the text and picks the category.</p>
      <form className="addform" onSubmit={submit}>
        <label className="field grow3">Payment description
          <input value={desc} placeholder="DELIVEROO *ORDER 4471"
            onChange={(e) => { setDesc(e.target.value); setError('') }} />
        </label>
        <label className="field grow1">Amount (£)
          <input value={amount} inputMode="decimal" placeholder="17.20"
            onChange={(e) => { setAmount(e.target.value); setError('') }} />
        </label>
        <button className="primary" type="submit" disabled={busy}>
          {busy ? 'Checking…' : 'Add payment'}
        </button>
      </form>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="examples">
        <span className="muted small">Try:</span>
        {EXAMPLES.map(([d, a]) => (
          <button key={d} type="button" className="chipbtn" onClick={() => { setDesc(d); setAmount(a); setError('') }}>
            {d}
          </button>
        ))}
      </div>
      {children}
    </section>
  )
}
