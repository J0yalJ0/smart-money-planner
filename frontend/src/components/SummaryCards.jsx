import { money } from '../api.js'

export default function SummaryCards({ s, onEdit }) {
  return (
    <section className="cards4" aria-label="This month">
      <div className="card stat">
        <div className="label rowsplit">
          <span>Monthly budget</span>
          <button type="button" className="editbtn" onClick={onEdit} aria-label="Edit monthly budget">✎ Edit</button>
        </div>
        <div className="big">{money(s.total_budget)}</div>
        <div className="sub">Income this month {money(s.income)}</div>
      </div>
      <div className="card stat">
        <div className="label">Spent so far</div>
        <div className="big">{money(s.spent)}</div>
        <div className="sub">{s.spent_pct}% of budget · {s.month_pct}% of month</div>
      </div>
      <div className="card stat">
        <div className="label">Left to spend</div>
        <div className={`big ${s.left < 0 ? 'neg' : 'pos'}`}>{money(s.left)}</div>
        <div className="sub">{s.days_left} days to go</div>
      </div>
      <div className="card stat dark">
        <div className="label">Safe to spend today</div>
        <div className="big">{money(s.safe_today)}</div>
        <div className="sub">Updates after every payment</div>
      </div>
    </section>
  )
}
