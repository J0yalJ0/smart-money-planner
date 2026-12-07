import { CATEGORY_STYLE, money } from '../api.js'

export default function SpendingDonut({ s }) {
  const r = 60
  const C = 2 * Math.PI * r
  let offset = 0
  const label = s.split.map((x) => `${x.category} ${Math.round(x.share)}%`).join(', ')
  return (
    <section className="card pad" aria-labelledby="mix-h">
      <h2 id="mix-h" className="mb16">Where your money went</h2>
      {s.split.length === 0 ? (
        <p className="muted">No spending yet this month.</p>
      ) : (
        <div className="donutwrap">
          <svg width="150" height="150" viewBox="0 0 150 150" role="img" aria-label={`Spending split: ${label}`}>
            <g transform="rotate(-90 75 75)" fill="none" strokeWidth="22">
              {s.split.map((x) => {
                const len = (x.share / 100) * C
                const el = (
                  <circle key={x.category} cx="75" cy="75" r={r} stroke={CATEGORY_STYLE[x.category].color}
                    strokeDasharray={`${len} ${C - len}`} strokeDashoffset={-offset} />
                )
                offset += len
                return el
              })}
            </g>
            <text x="75" y="72" textAnchor="middle" className="donutbig">£{Math.round(s.spent)}</text>
            <text x="75" y="92" textAnchor="middle" className="donutsmall">spent</text>
          </svg>
          <ul className="legendlist">
            {s.split.map((x) => (
              <li key={x.category}>
                <span><i className="sq" style={{ background: CATEGORY_STYLE[x.category].color }} />{x.category}</span>
                <span title={money(x.amount)}>{Math.round(x.share)}%</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}
