import { useCallback, useEffect, useState } from 'react'
import Chat from './components/Chat'
import Sidebar from './components/Sidebar'
import { getStats } from './api'

export default function App() {
  const [stats, setStats] = useState(null)

  const refreshStats = useCallback(() => {
    getStats()
      .then(setStats)
      .catch(() => setStats(null))
  }, [])

  useEffect(() => {
    refreshStats()
  }, [refreshStats])

  return (
    <div className="app">
      <Sidebar stats={stats} onKnowledgeBaseChange={refreshStats} />
      <Chat />
    </div>
  )
}
