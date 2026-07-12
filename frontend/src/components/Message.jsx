export default function Message({ message }) {
  const { role, content, sources, error } = message
  return (
    <div className={`message ${role}`}>
      <div className={`bubble${error ? ' error' : ''}`}>
        <p className="bubble-text">{content}</p>
        {sources?.length > 0 && (
          <details className="sources">
            <summary>Sources ({sources.length})</summary>
            {sources.map((source, index) => (
              <div className="source" key={index}>
                <div className="source-head">
                  <span className="source-name">
                    {source.metadata?.source || source.metadata?.table_name || 'unknown'}
                  </span>
                  <span className="source-score">
                    {Math.round(source.similarity * 100)}% match
                  </span>
                </div>
                <p className="source-text">
                  {source.content.length > 300
                    ? `${source.content.slice(0, 300)}…`
                    : source.content}
                </p>
              </div>
            ))}
          </details>
        )}
      </div>
    </div>
  )
}
