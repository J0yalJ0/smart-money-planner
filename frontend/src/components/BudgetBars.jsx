import { STATUS_STYLE, money } from '../api.js'

export default function BudgetBars({ s, onEdit }) {
  return (
    <section className="card pad" aria-labelledby="bud-h">
      <div className="rowsplit mb16">
        <h2 id="bud-h">Budgets this month</h2>
        <div className="legend">
          <span><i className="tick" />Today ({s.month_pct}% of month)</span>
          <span><i className="dot" style={{ background: STATUS_STYLE['On track'].color }} />On track</span>
          <span><i className="dot" style={{ background: STATUS_STYLE.Warning.color }} />Warning</span>
          <span><i className="dot" style={{ background: STATUS_STYLE['Over budget'].color }} />Over</span>
          <button type="button" className="linkbtn" onClick={onEdit}>Edit budgets</button>
        </div>
      </div>
      <div className="stack14">
        {s.budgets.map((b) => {
          const color = STATUS_STYLE[b.status].color
          return (
            <div key={b.category}>
              <div className="rowsplit small mb6">
                <span className="strong">{b.category}</span>
                <span className="muted">{money(b.spent)} of {money(b.budget)}{b.used_pct >= 80 && ` · ${Math.round(b.used_pct)}%`}</span>
              </div>
              <div className="track" role="img" aria-label={`${b.category}: ${Math.round(b.used_pct)}% of budget used, ${b.status}`}>
                <div className="fill" style={{ width: `${Math.min(b.used_pct, 100)}%`, background: color }} />
                <div className="today" style={{ left: `${s.month_pct}%` }} />
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}
