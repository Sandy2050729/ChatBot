async function handle(response) {
  if (!response.ok) {
    let detail
    try {
      const body = await response.json()
      detail = body.detail
    } catch {
      detail = null
    }
    throw new Error(detail || response.statusText)
  }
  return response.json()
}

export function sendChat(message, topK) {
  return fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, top_k: topK ?? null }),
  }).then(handle)
}

export function uploadPdfs(files) {
  const form = new FormData()
  ;[...files].forEach((file) => form.append('files', file))
  return fetch('/api/upload', { method: 'POST', body: form }).then(handle)
}

export function ingestSql(connectionString) {
  return fetch('/api/ingest/sql', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ connection_string: connectionString }),
  }).then(handle)
}

export function getStats() {
  return fetch('/api/stats').then(handle)
}

export function resetDocs() {
  return fetch('/api/documents', { method: 'DELETE' }).then(handle)
}
