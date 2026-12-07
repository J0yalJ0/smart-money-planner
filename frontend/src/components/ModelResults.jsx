// Model comparison table, read from results/metrics.json via the API.
const TESTS = [
  ['seen_merchants', 'Known shops'],
  ['synthetic_test', 'Unseen shops'],
  ['real_moneydata_uk', 'Real UK'],
  ['real_surge_us', 'Real US'],
  ['real_ryanward_au', 'Real AU'],
]

export default function ModelResults({ metrics }) {
  const models = Object.entries(metrics || {}).filter(([name]) => !name.startsWith('_'))
  if (models.length === 0) return null
  return (
    <section className="card pad" aria-labelledby="res-h">
      <h2 id="res-h" className="mb8">Model performance (macro F1)</h2>
      <div className="tablewrap">
        <table className="restable">
          <thead>
            <tr><th scope="col">Model</th>{TESTS.map(([, l]) => <th key={l} scope="col">{l}</th>)}</tr>
          </thead>
          <tbody>
            {models.map(([name, m]) => (
              <tr key={name} className={m.live ? 'hl' : undefined}>
                <th scope="row">{name}</th>
                {TESTS.map(([k]) => <td key={k}>{m[k] ? m[k].macro_f1.toFixed(3) : '–'}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small mt8">The app uses the highlighted model: the average of the ensemble trained on synthetic data and the one trained on real UK bank data (MoneyData). Known and unseen shops are synthetic test lines; Real UK, US and AU are real bank lines from shops never seen in training.</p>
    </section>
  )
}
