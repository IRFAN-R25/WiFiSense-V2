import React, { useState } from 'react'
import {
  Activity,
  BarChart3,
  Bell,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  LayoutDashboard,
  LogOut,
  Menu,
  Network,
  Settings,
  Wifi,
  X,
} from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { DisclaimerBanner } from './Badges'

export type PageId =
  | 'overview'
  | 'live'
  | 'alerts'
  | 'analytics'
  | 'datasets'
  | 'models'
  | 'settings'
  | 'architecture'

const NAV_ITEMS: Array<{ id: PageId; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'live', label: 'CSI Signal Analysis', icon: Activity },
  { id: 'alerts', label: 'Alerts', icon: Bell },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'datasets', label: 'Dataset Management', icon: Database },
  { id: 'models', label: 'Model Management', icon: Cpu },
  { id: 'settings', label: 'Settings', icon: Settings },
  { id: 'architecture', label: 'Architecture', icon: Network },
]

export function AppShell({
  activePage,
  onNavigate,
  children,
}: {
  activePage: PageId
  onNavigate: (page: PageId) => void
  children: React.ReactNode
}) {
  const { user, logout, backendOnline } = useAuth()
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)

  const handleNav = (id: PageId) => {
    onNavigate(id)
    setMobileOpen(false)
  }

  return (
    <div className="flex min-h-screen bg-[#080F1C] text-slate-100">
      {/* Mobile Drawer Backdrop */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 backdrop-blur-sm lg:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex flex-col border-r border-[#1E2E47] bg-[#0B1424] transition-all duration-200 lg:static ${
          collapsed ? 'w-[76px]' : 'w-64'
        } ${mobileOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'}`}
      >
        {/* Brand */}
        <div className="flex h-16 items-center justify-between border-b border-[#1E2E47] px-4">
          <div className="flex items-center gap-2.5 overflow-hidden">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/15 text-cyan-300">
              <Wifi className="h-5 w-5" />
            </div>
            {!collapsed && (
              <div className="truncate">
                <div className="text-sm font-bold tracking-tight text-slate-100">
                  WiFiSense <span className="text-cyan-400">V2</span>
                </div>
                <div className="font-mono text-[10px] text-slate-500">RESEARCH PROTOTYPE</div>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            className="rounded-lg p-1 text-slate-400 hover:bg-white/5 hover:text-slate-200 lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-5 w-5" />
          </button>
          <button
            type="button"
            onClick={() => setCollapsed((v) => !v)}
            className="hidden rounded-lg p-1 text-slate-400 hover:bg-white/5 hover:text-slate-200 lg:flex"
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        </div>

        {/* Navigation */}
        <nav className="flex-1 space-y-1 overflow-y-auto p-3" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = activePage === item.id
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNav(item.id)}
                title={collapsed ? item.label : undefined}
                className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-sm font-medium transition ${
                  active
                    ? 'border border-cyan-400/30 bg-cyan-500/12 text-cyan-200'
                    : 'border border-transparent text-slate-400 hover:bg-white/5 hover:text-slate-200'
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-cyan-400' : ''}`} />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </button>
            )
          })}
        </nav>

        {/* User footer */}
        <div className="border-t border-[#1E2E47] p-3">
          {!collapsed && user && (
            <div className="mb-2.5 rounded-xl border border-[#1E2E47] bg-[#111C2E] px-3 py-2">
              <div className="truncate text-xs font-semibold text-slate-200">{user.username}</div>
              <div className="font-mono text-[10px] uppercase tracking-wider text-cyan-400">
                role: {user.role}
              </div>
            </div>
          )}
          <button
            type="button"
            onClick={logout}
            className="flex w-full items-center justify-center gap-2 rounded-xl border border-[#1E2E47] bg-[#111C2E] px-3 py-2 text-xs font-medium text-slate-300 transition hover:border-red-500/40 hover:bg-red-500/10 hover:text-red-200"
          >
            <LogOut className="h-3.5 w-3.5" />
            {!collapsed && 'Sign Out'}
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top bar */}
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-[#1E2E47] bg-[#080F1C]/85 px-4 backdrop-blur md:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-[#1E2E47] p-2 text-slate-300 hover:bg-white/5 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <h1 className="text-base font-semibold text-slate-100 md:text-lg">
              {NAV_ITEMS.find((n) => n.id === activePage)?.label ?? 'Overview'}
            </h1>
          </div>

          <div className="flex items-center gap-2.5">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] ${
                backendOnline === true
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  : 'border-red-500/40 bg-red-500/10 text-red-300'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  backendOnline === true ? 'bg-emerald-400' : 'bg-red-400'
                }`}
              />
              {backendOnline === true ? 'FastAPI Connected' : 'Backend Disconnected'}
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 space-y-6 p-4 md:p-6">
          <DisclaimerBanner />
          {children}
        </main>

        <footer className="border-t border-[#1E2E47] px-6 py-3 text-center text-[11px] text-slate-500">
          WiFiSense V2 Research Prototype · Local single-machine use only · Not a medical or
          emergency device · Detections require human check.
        </footer>
      </div>
    </div>
  )
}
