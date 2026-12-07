// Model comparison table, read from results/metrics.json via the API.
const TESTS = [
  ['seen_merchants', 'Known shops'],
  ['synthetic_test', 'Unseen shops'],
  ['real_surge_us', 'Real US'],
  ['real_ryanward_au', 'Real AU'],
]

export default function ModelResults({ metrics }) {
  const models = Object.entries(metrics || {})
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
              <tr key={name} className={name.startsWith('Ensemble') ? 'hl' : undefined}>
                <th scope="row">{name}</th>
                {TESTS.map(([k]) => <td key={k}>{m[k] ? m[k].macro_f1.toFixed(3) : '–'}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small mt8">The app uses the highlighted ensemble. Known shops = new statement lines from shops seen in training; unseen shops = shops never seen in training.</p>
    </section>
  )
}
