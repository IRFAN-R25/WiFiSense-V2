import React, { useCallback, useEffect, useState } from 'react'
import { DatabaseBackup, Loader2, Shield, Trash2, UserPlus } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { api } from '../lib/api'
import type { AuditLogRecord, SettingsResponse, UserRole } from '../types/api'

export function SettingsPage() {
  const { token, user } = useAuth()
  const isAdmin = user?.role === 'admin'

  const [cfg, setCfg] = useState<SettingsResponse | null>(null)
  const [logs, setLogs] = useState<AuditLogRecord[]>([])
  const [dupS, setDupS] = useState(30)
  const [peakRate, setPeakRate] = useState(55)
  const [coolS, setCoolS] = useState(15)
  const [retDays, setRetDays] = useState(30)

  const [newUser, setNewUser] = useState('')
  const [newPw, setNewPw] = useState('')
  const [newRole, setNewRole] = useState<UserRole>('viewer')

  const [loading, setLoading] = useState(true)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    if (!token) return
    setLoading(true)
    setError(null)
    try {
      const s = await api.settings(token)
      setCfg(s)
      setDupS(s.alerts.duplicate_suppression_seconds)
      setPeakRate(s.verification.stage1.min_peak_change_rate)
      setCoolS(s.verification.stage2.cooldown_seconds)
      setRetDays(s.retention_days)
      if (isAdmin) {
        const lg = await api.logs(token, 50)
        setLogs(lg.logs)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load settings.')
    } finally {
      setLoading(false)
    }
  }, [token, isAdmin])

  useEffect(() => {
    void load()
  }, [load])

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!token) return
    setError(null)
    setMessage(null)
    try {
      await api.updateSettings(token, {
        duplicate_suppression_seconds: dupS,
        min_peak_change_rate: peakRate,
        cooldown_seconds: coolS,
        retention_days: retDays,
      })
      setMessage('Settings updated and logged.')
      await load()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update settings.')
    }
  }

  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!token) return
    setError(null)
    setMessage(null)
    try {
      await api.createUser(token, newUser, newPw, newRole)
      setMessage(`Created user ${newUser} (${newRole}).`)
      setNewUser('')
      setNewPw('')
      await load()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create user.')
    }
  }

  const handleBackup = async () => {
    if (!token) return
    const res = await api.backupDatabase(token)
    setMessage(`SQLite backup written to ${res.backup_path}`)
  }

  const handlePurgeDryRun = async () => {
    if (!token) return
    const res = await api.purgeRetention(token, retDays, true)
    setMessage(`Retention purge dry-run: ${JSON.stringify(res)}`)
  }

  if (loading && !cfg) {
    return (
      <div className="flex h-48 items-center justify-center gap-2 text-sm text-slate-400">
        <Loader2 className="h-4 w-4 animate-spin text-cyan-400" /> Loading settings...
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {message && (
        <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          {message}
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-red-500/35 bg-red-500/10 px-4 py-2.5 text-xs text-red-200">
          {error}
        </div>
      )}

      {isAdmin ? (
        <>
          <form
            onSubmit={handleSaveSettings}
            className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5"
          >
            <h2 className="text-sm font-semibold text-slate-100">Detection &amp; Retention Thresholds</h2>
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Duplicate Suppression (s)</label>
                <input
                  type="number"
                  value={dupS}
                  onChange={(e) => setDupS(Number(e.target.value))}
                  className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Stage 1 Min Peak Rate</label>
                <input
                  type="number"
                  value={peakRate}
                  onChange={(e) => setPeakRate(Number(e.target.value))}
                  className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Stage 2 Cooldown (s)</label>
                <input
                  type="number"
                  value={coolS}
                  onChange={(e) => setCoolS(Number(e.target.value))}
                  className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Retention Days</label>
                <input
                  type="number"
                  value={retDays}
                  onChange={(e) => setRetDays(Number(e.target.value))}
                  className="w-full rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
                />
              </div>
            </div>
            <div className="mt-4 flex flex-wrap gap-2.5">
              <button
                type="submit"
                className="rounded-xl bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
              >
                Apply Settings
              </button>
              <button
                type="button"
                onClick={() => void handlePurgeDryRun()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs font-medium text-amber-200 hover:bg-amber-500/20"
              >
                <Trash2 className="h-3.5 w-3.5" /> Retention Dry-Run
              </button>
              <button
                type="button"
                onClick={() => void handleBackup()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-400/40 bg-indigo-500/15 px-4 py-2 text-xs font-medium text-indigo-200 hover:bg-indigo-500/25"
              >
                <DatabaseBackup className="h-3.5 w-3.5" /> Backup SQLite DB
              </button>
            </div>
          </form>

          {/* Users & RBAC */}
          <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
            <div className="mb-3 flex items-center gap-2">
              <Shield className="h-4 w-4 text-cyan-400" />
              <h3 className="text-sm font-semibold text-slate-100">User &amp; Role Management (Admin Only)</h3>
            </div>
            <form onSubmit={handleCreateUser} className="mb-4 flex flex-wrap items-center gap-2.5">
              <input
                type="text"
                placeholder="Username"
                value={newUser}
                onChange={(e) => setNewUser(e.target.value)}
                required
                className="rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 text-xs text-slate-100"
              />
              <input
                type="password"
                placeholder="Password (min 8 chars)"
                value={newPw}
                onChange={(e) => setNewPw(e.target.value)}
                required
                minLength={8}
                className="rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 text-xs text-slate-100"
              />
              <select
                value={newRole}
                onChange={(e) => setNewRole(e.target.value as UserRole)}
                className="rounded-xl border border-[#1E2E47] bg-[#0B1424] px-3 py-2 font-mono text-xs text-slate-100"
              >
                <option value="viewer">viewer</option>
                <option value="reviewer">reviewer</option>
                <option value="admin">admin</option>
              </select>
              <button
                type="submit"
                className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-500 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-400"
              >
                <UserPlus className="h-3.5 w-3.5" /> Create User
              </button>
            </form>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#1E2E47] font-mono text-[11px] text-slate-400">
                    <th className="py-2 pr-3">ID</th>
                    <th className="py-2 pr-3">Username</th>
                    <th className="py-2 pr-3">Role</th>
                    <th className="py-2">Created (UTC)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1E2E47]/60">
                  {(cfg?.users ?? []).map((u) => (
                    <tr key={u.id} className="font-mono text-[11px] text-slate-300">
                      <td className="py-2 pr-3">{u.id}</td>
                      <td className="py-2 pr-3 text-cyan-300">{u.username}</td>
                      <td className="py-2 pr-3 uppercase">{u.role}</td>
                      <td className="py-2">{u.created_at_utc}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Audit Logs */}
          <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
            <h3 className="mb-3 text-sm font-semibold text-slate-100">Audit Logs</h3>
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#1E2E47] font-mono text-[11px] text-slate-400">
                    <th className="py-2 pr-3">Time</th>
                    <th className="py-2 pr-3">Actor</th>
                    <th className="py-2 pr-3">Action</th>
                    <th className="py-2">Target</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1E2E47]/60">
                  {logs.map((l) => (
                    <tr key={l.id} className="font-mono text-[11px] text-slate-300">
                      <td className="py-1.5 pr-3">{l.timestamp_utc}</td>
                      <td className="py-1.5 pr-3 text-cyan-300">{l.actor}</td>
                      <td className="py-1.5 pr-3">{l.action}</td>
                      <td className="py-1.5 text-slate-400">{l.target ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : (
        <div className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-6 text-xs text-slate-300">
          Settings modification, retention purge, backups, user management, and audit logs require the{' '}
          <span className="font-mono text-cyan-300">admin</span> role.
        </div>
      )}
    </div>
  )
}
