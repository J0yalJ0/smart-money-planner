export default function AiExplain({ prediction }) {
  return (
    <section className="card pad darkcard" aria-labelledby="how-h">
      <h2 id="how-h" className="mb12">How the AI decided</h2>
      {!prediction ? (
        <p className="dim small">Add a payment to see which words the BiLSTM model paid attention to.</p>
      ) : (
        <>
          <div className="tokens">
            {prediction.tokens.map((t, i) => {
              const a = t.weight
              const bg = a > 0.4 ? '#38BDF8' : a > 0.15 ? '#1E4A66' : '#1A2333'
              const fg = a > 0.4 ? '#06202E' : a > 0.15 ? '#FFFFFF' : '#9AA6B8'
              return (
                <span key={i} className="token" style={{ background: bg, color: fg, fontWeight: a > 0.4 ? 600 : 400 }}
                  title={`attention ${Math.round(a * 100)}%`}>
                  {t.word === '0' ? '#' : t.word}
                </span>
              )
            })}
          </div>
          <p className="dim small mt12">Brighter words mattered more to the BiLSTM model’s choice (attention weights). Numbers show as #.</p>
          <div className="probs">
            {prediction.top.map((t) => (
              <div key={t.category} className="probrow">
                <span className="probname">{t.category}</span>
                <span className="probtrack"><span style={{ width: `${Math.max(t.prob * 100, 1)}%` }} /></span>
                <span className="probv">{Math.round(t.prob * 100)}%</span>
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  )
}
