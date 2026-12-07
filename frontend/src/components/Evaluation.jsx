import Icon from './Icon.jsx'
import { CATEGORY_STYLE, STATUS_STYLE, unsureReason, money } from '../api.js'

// Shown when the model is unsure: ask the user to choose the category.
function NotSure({ prediction, payment, categories, onPick }) {
  const w = STATUS_STYLE.Warning
  if (payment.corrected) {
    return (
      <div className="notsure" style={{ background: STATUS_STYLE['On track'].bg, borderColor: STATUS_STYLE['On track'].border, color: STATUS_STYLE['On track'].ink }}>
        <Icon name="bulb" size={20} />
        <span>Category set to <b>{payment.category}</b> by you. Saved to help retrain the model.</span>
      </div>
    )
  }
  const top = prediction.top.map((t) => t.category)
  const others = categories.filter((c) => !top.includes(c))
  return (
    <div className="notsure" role="alert" style={{ background: w.bg, borderColor: w.border, color: w.ink }}>
      <Icon name="bulb" size={20} />
      <div className="stack">
        <span>
          <b>Not sure about this one.</b>{' '}
          {unsureReason(prediction) === 'close'
            ? <>The AI can’t decide between {prediction.top[0].category} ({Math.round(prediction.top[0].prob * 100)}%)
                and {prediction.top[1].category} ({Math.round(prediction.top[1].prob * 100)}%).</>
            : <>The AI is only {Math.round(prediction.confidence * 100)}% confident, so it may be a shop it hasn’t seen before.</>}
          {' '}Which category is it?
        </span>
        <div className="notsurebtns">
          {prediction.top.map((t) => (
            <button key={t.category} type="button" className="secondary sm" onClick={() => onPick(t.category)}>
              {t.category} <span className="muted small">{Math.round(t.prob * 100)}%</span>
            </button>
          ))}
          <select className="secondary sm" aria-label="Other category" value=""
            onChange={(e) => e.target.value && onPick(e.target.value)}>
            <option value="">Other…</option>
            {others.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
      </div>
    </div>
  )
}

export default function Evaluation({ result, categories = [], onPick }) {
  if (!result) {
    return (
      <section className="card pad" aria-labelledby="eval-h">
        <h2 id="eval-h">Instant evaluation</h2>
        <p className="muted">Add a payment to see its category, budget status and a tip straight away.</p>
      </section>
    )
  }
  const { payment, prediction, evaluation: ev } = result
  const st = STATUS_STYLE[ev.status] || STATUS_STYLE['On track']
  const cs = CATEGORY_STYLE[payment.category]
  const isIncome = ev.status === 'Income'
  const unsure = unsureReason(prediction) !== null || payment.corrected

  return (
    <section className="card pad stack" aria-labelledby="eval-h" aria-live="polite">
      <div className="rowsplit">
        <h2 id="eval-h">Instant evaluation</h2>
        <span className="muted small">Just now · after your latest payment</span>
      </div>

      {unsure && <NotSure prediction={prediction} payment={payment} categories={categories} onPick={onPick} />}

      <div className="evalbox" style={{ background: st.bg, borderColor: st.border }}>
        <div className="evalicon" style={{ background: cs.bg }}>
          <Icon name={cs.icon} size={26} color={cs.color} />
        </div>
        <div className="evalmain">
          <div className="evaltitle">
            <span>{payment.category} · {money(payment.amount)} at {payment.description}</span>
            <span className="pill" style={{ background: st.color, color: '#0A0F1A' }}>{ev.status}</span>
          </div>
          <div className="small" style={{ color: st.ink }}>
            {payment.corrected
              ? <>Category chosen by you (AI guessed {prediction.category}, {Math.round(prediction.confidence * 100)}% confident)</>
              : <>AI category: {payment.category}, {Math.round(prediction.confidence * 100)}% confident</>}
            {prediction.keywords.length > 0 && <> · key words: {prediction.keywords.map((k) => `“${k}”`).join(', ')}</>}
          </div>
        </div>
        {!isIncome && (
          <div className="evalpct">
            <div className="pct" style={{ color: st.ink }}>{Math.round(ev.used_pct)}%</div>
            <div className="small" style={{ color: st.ink }}>of budget used</div>
          </div>
        )}
      </div>

      {!isIncome && (
        <div className="cards3">
          <div className="mini">
            <div className="muted small">Left in {payment.category}</div>
            <div className={`miniv ${ev.left < 0 ? 'neg' : ''}`}>{money(ev.left)}</div>
          </div>
          <div className="mini">
            <div className="muted small">Month-end forecast</div>
            <div className={`miniv ${ev.forecast_over > 0 ? 'neg' : ''}`}>
              {money(ev.forecast)}{ev.forecast_over > 0 && ` (+${money(ev.forecast_over)})`}
            </div>
          </div>
          <div className="mini">
            <div className="muted small">Days left</div>
            <div className="miniv">{ev.days_left}</div>
          </div>
        </div>
      )}

      <div className="tip">
        <Icon name="bulb" size={20} />
        <span>{ev.tip}</span>
      </div>
    </section>
  )
}
