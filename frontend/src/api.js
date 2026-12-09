// Thin wrapper around the FastAPI backend (proxied at /api by Vite).

// Anonymous ID for this browser, so each visitor has their own private budget.
// Kept in localStorage; no personal data.
function clientId() {
  const KEY = 'smp-client-id'
  let id = null
  try { id = localStorage.getItem(KEY) } catch { /* storage blocked */ }
  if (!id) {
    id = (crypto.randomUUID ? crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`)
    try { localStorage.setItem(KEY, id) } catch { /* storage blocked */ }
  }
  return id
}
const CLIENT_ID = clientId()

async function call(path, options = {}) {
  const res = await fetch(`/api${path}`, {
    headers: { 'Content-Type': 'application/json', 'X-Client-Id': CLIENT_ID },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(typeof detail.detail === 'string' ? detail.detail : `Request failed (${res.status})`)
  }
  return res.json()
}

export const api = {
  state: () => call('/state'),
  classify: (description) => call('/classify', { method: 'POST', body: { description } }),
  upload: (filename, text) => call('/upload', { method: 'POST', body: { filename, text } }),
  addPayment: (description, amount) => call('/payments', { method: 'POST', body: { description, amount } }),
  correct: (id, category) => call(`/payments/${id}`, { method: 'PATCH', body: { category } }),
  remove: (id) => call(`/payments/${id}`, { method: 'DELETE' }),
  setBudgets: (budgets) => call('/budgets', { method: 'PUT', body: budgets }),
  demo: () => call('/demo', { method: 'POST' }),
  reset: () => call('/reset', { method: 'POST' }),
  metrics: () => call('/metrics'),
}

// The app asks the user to confirm the category when the model is unsure:
// - low:   top category below LOW_CONFIDENCE, or
// - close: the top two categories are less than CLOSE_CALL apart.
export const LOW_CONFIDENCE = 0.5
export const CLOSE_CALL = 0.3

export function unsureReason(prediction) {
  const [a, b] = prediction.top
  if (prediction.confidence < LOW_CONFIDENCE) return 'low'
  if (b && a.prob - b.prob < CLOSE_CALL) return 'close'
  return null
}

// Deep Ocean (dark) theme. Spending colours are a validated dark categorical
// palette, in fixed order (checked for colour-blind separation and 3:1 contrast
// on the #111827 card surface).
// color = the mark (donut, icon); bg = tinted chip; ink = chip text (text colour).
const cat = (color, icon) => ({ color, bg: `${color}33`, ink: '#E5E9F0', icon })
export const CATEGORY_STYLE = {
  Groceries: cat('#338CED', 'cart'),
  'Eating out': cat('#E76624', 'food'),
  Transport: cat('#00A888', 'bus'),
  Subscriptions: cat('#D28E05', 'play'),
  Bills: cat('#E24D8B', 'bolt'),
  Shopping: cat('#0AAC23', 'bag'),
  Health: cat('#9887EF', 'heart'),
  Income: cat('#94A3B8', 'in'),          // not in the spending chart: neutral chip
}

export const STATUS_STYLE = {
  'On track': { color: '#2FB27A', bg: '#0F2A22', ink: '#8FE0B9', border: '#1F4A38' },
  Warning: { color: '#E0913A', bg: '#2A1E10', ink: '#F4C58A', border: '#5A3D17' },
  'Over budget': { color: '#E5574B', bg: '#2E1513', ink: '#F7A49B', border: '#5E2621' },
  Income: { color: '#2FB27A', bg: '#0F2A22', ink: '#8FE0B9', border: '#1F4A38' },
}

export const money = (v) =>
  `£${Number(v).toLocaleString('en-GB', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
