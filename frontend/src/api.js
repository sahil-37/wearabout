const BASE = '/api/v1'

async function asJson(res) {
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || `HTTP ${res.status}`)
  }
  return res.json()
}

function upload(path, file, gender, topK) {
  const form = new FormData()
  form.append('file', file)
  form.append('gender', gender)
  form.append('top_k', String(topK))
  return fetch(`${BASE}/${path}`, { method: 'POST', body: form }).then(asJson)
}

export const getRecommendations = (file, gender = 'all', topK = 8) => upload('recommend', file, gender, topK)
export const findSimilar = (file, gender = 'all', topK = 12) => upload('find-similar', file, gender, topK)

export function sendFeedback({ requestId, detIdx, itemId, label }) {
  return fetch(`${BASE}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ request_id: requestId, det_idx: detIdx, item_id: itemId, label }),
  }).then(asJson)
}

export const healthCheck = () => fetch('/api/health').then(asJson)
