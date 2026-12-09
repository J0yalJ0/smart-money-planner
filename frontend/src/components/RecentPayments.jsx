import Icon from './Icon.jsx'
import { CATEGORY_STYLE, money } from '../api.js'

export default function RecentPayments({ s, onCorrect, onDelete }) {
  return (
    <section className="card pad" aria-labelledby="rec-h">
      <h2 id="rec-h" className="mb8">Recent payments</h2>
      {s.recent.length === 0 && <p className="muted">No payments yet. Add one, or load the demo month.</p>}
      <ul className="paylist">
        {s.recent.map((p) => {
          const cs = CATEGORY_STYLE[p.category]
          return (
            <li key={p.id}>
              <div className="paymain">
                <div className="mono ellipsis" title={p.description}>{p.description}</div>
                <div className="paymeta">
                  <label className="sr-only" htmlFor={`cat-${p.id}`}>Category for {p.description}</label>
                  <select id={`cat-${p.id}`} className="catselect" value={p.category}
                    style={{ background: cs.bg, color: cs.ink }}
                    onChange={(e) => onCorrect(p.id, e.target.value)}>
                    {s.categories.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                  <span>{p.corrected ? 'corrected by you' : `AI ${Math.round(p.confidence * 100)}%`}</span>
                  {p.needs_check && !p.corrected && <span className="checktag">check</span>}
                </div>
              </div>
              <span className={`amt ${p.category === 'Income' ? 'pos' : ''}`}>
                {p.category === 'Income' ? '+' : ''}{money(p.amount)}
              </span>
              <button type="button" className="iconbtn" aria-label={`Delete ${p.description}`} onClick={() => onDelete(p.id)}>
                <Icon name="trash" size={16} />
              </button>
            </li>
          )
        })}
      </ul>
      {s.recent.length > 0 && <p className="muted small mt8">Wrong category? Pick the right one. Corrections are saved to retrain the model.</p>}
    </section>
  )
}
