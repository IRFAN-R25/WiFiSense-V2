import { useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { AuthProvider, useAuth } from './context/AuthContext'
import { AppShell, type PageId } from './components/AppShell'
import { LoginPage } from './pages/LoginPage'
import { OverviewPage } from './pages/OverviewPage'
import { LivePage } from './pages/LivePage'
import { AlertsPage } from './pages/AlertsPage'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { DatasetsPage } from './pages/DatasetsPage'
import { ModelsPage } from './pages/ModelsPage'
import { SettingsPage } from './pages/SettingsPage'
import { ArchitecturePage } from './pages/ArchitecturePage'

function DashboardRouter() {
  const { isAuthenticated } = useAuth()
  const [page, setPage] = useState<PageId>('overview')

  if (!isAuthenticated) {
    return <LoginPage />
  }

  const views: Record<PageId, React.ReactNode> = {
    overview: <OverviewPage onNavigate={setPage} />,
    live: <LivePage />,
    alerts: <AlertsPage />,
    analytics: <AnalyticsPage />,
    datasets: <DatasetsPage />,
    models: <ModelsPage />,
    settings: <SettingsPage />,
    architecture: <ArchitecturePage />,
  }

  return (
    <AppShell activePage={page} onNavigate={setPage}>
      <AnimatePresence mode="wait">
        <motion.div
          key={page}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.16, ease: 'easeOut' }}
        >
          {views[page]}
        </motion.div>
      </AnimatePresence>
    </AppShell>
  )
}

export function App() {
  return (
    <AuthProvider>
      <DashboardRouter />
    </AuthProvider>
  )
}

export default App
