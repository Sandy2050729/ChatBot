import { useRef, useState } from 'react'
import { ingestSql, resetDocs, uploadPdfs } from '../api'

export default function Sidebar({ stats, onKnowledgeBaseChange }) {
  const fileInputRef = useRef(null)
  const [dragOver, setDragOver] = useState(false)
  const [status, setStatus] = useState(null)
  const [connectionString, setConnectionString] = useState('')
  const [confirmReset, setConfirmReset] = useState(false)

  async function handleFiles(fileList) {
    const pdfs = [...fileList].filter((file) =>
      file.name.toLowerCase().endsWith('.pdf'),
    )
    if (pdfs.length === 0) {
      setStatus({ kind: 'err', text: 'Only PDF files are supported' })
      return
    }
    setStatus({ kind: 'busy', text: `Uploading ${pdfs.length} file(s)…` })
    try {
      const res = await uploadPdfs(pdfs)
      setStatus({
        kind: 'ok',
        text: `Added ${res.chunks_added} chunks from ${res.files.length} file(s)`,
      })
      onKnowledgeBaseChange()
    } catch (err) {
      setStatus({ kind: 'err', text: err.message })
    }
  }

  async function handleSqlSubmit(event) {
    event.preventDefault()
    const conn = connectionString.trim()
    if (!conn) return
    setStatus({ kind: 'busy', text: 'Ingesting database…' })
    try {
      const res = await ingestSql(conn)
      setStatus({
        kind: 'ok',
        text: `Ingested ${res.tables.length} table(s), ${res.chunks_added} chunks`,
      })
      onKnowledgeBaseChange()
    } catch (err) {
      setStatus({ kind: 'err', text: err.message })
    }
  }

  async function handleReset() {
    if (!confirmReset) {
      setConfirmReset(true)
      return
    }
    setConfirmReset(false)
    try {
      await resetDocs()
      setStatus({ kind: 'ok', text: 'Knowledge base reset' })
      onKnowledgeBaseChange()
    } catch (err) {
      setStatus({ kind: 'err', text: err.message })
    }
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-title">
        <span className="logo">📚</span>
        <div>
          <h2>Knowledge Base</h2>
          <p>{stats ? `${stats.document_count} chunks stored` : 'backend offline'}</p>
        </div>
      </div>

      <section className="panel">
        <h3>Upload PDFs</h3>
        <div
          className={`dropzone${dragOver ? ' drag-over' : ''}`}
          onDragOver={(event) => {
            event.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(event) => {
            event.preventDefault()
            setDragOver(false)
            handleFiles(event.dataTransfer.files)
          }}
          onClick={() => fileInputRef.current?.click()}
        >
          <p>Drop PDFs here or click to browse</p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf"
            multiple
            hidden
            onChange={(event) => {
              handleFiles(event.target.files)
              event.target.value = ''
            }}
          />
        </div>
      </section>

      <section className="panel">
        <h3>SQL Database</h3>
        <form onSubmit={handleSqlSubmit}>
          <input
            type="text"
            value={connectionString}
            onChange={(event) => setConnectionString(event.target.value)}
            placeholder="mysql+pymysql://user:pass@host:3306/db"
            aria-label="SQL connection string"
          />
          <button type="submit" disabled={!connectionString.trim()}>
            Ingest tables
          </button>
        </form>
      </section>

      {status && <div className={`status ${status.kind}`}>{status.text}</div>}

      <div className="sidebar-footer">
        {stats && (
          <div className="stats">
            <div>
              <span className="stat-label">Embeddings</span>
              <span className="stat-value">{stats.embedding_model}</span>
            </div>
            <div>
              <span className="stat-label">LLM</span>
              <span className="stat-value">{stats.llm_model}</span>
            </div>
          </div>
        )}
        <button className={`reset${confirmReset ? ' arm' : ''}`} onClick={handleReset}>
          {confirmReset ? 'Click again to confirm reset' : 'Reset knowledge base'}
        </button>
      </div>
    </aside>
  )
}
