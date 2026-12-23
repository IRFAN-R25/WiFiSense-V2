import { useCallback, useEffect, useState } from 'react'
import { AlertTriangle, CheckCircle2, Loader2, RotateCcw, ShieldCheck } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { api } from '../lib/api'
import type { ModelsResponse } from '../types/api'

export function ModelsPage() {
  const { token, user } = useAuth()
  const isAdmin = user?.role === 'admin'

  const [data, setData] = useState<ModelsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    if (!token) return
    setLoading(true)
    setError(null)
    try {
      setData(await api.models(token))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load models.')
    } finally {
      setLoading(false)
    }
  }, [token])

  useEffect(() => {
    void load()
  }, [load])

  const handleSwitch = async (version: string) => {
    if (!token) return
    setBusy(true)
    setError(null)
    setMessage(null)
    try {
      const res = await api.switchModel(token, version)
      setMessage(`Switched active model to ${res.active_version} (SHA-256 verified: ${String(res.sha256_verified)}).`)
      await load()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model switch failed.')
    } finally {
      setBusy(false)
    }
  }

  const handleRollback = async () => {
    if (!token) return
    setBusy(true)
    setError(null)
    setMessage(null)
    try {
      const res = await api.rollbackModel(token)
      setMessage(`Rolled back from ${res.rolled_back_from} to ${res.active_version}.`)
      await load()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Rollback failed.')
    } finally {
      setBusy(false)
    }
  }

  if (loading && !data) {
    return (
      <div className="flex h-48 items-center justify-center gap-2 text-sm text-slate-400">
        <Loader2 className="h-4 w-4 animate-spin text-cyan-400" /> Loading SHA-256 verified bundles...
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {data && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          {data.honesty_label}
        </div>
      )}

      {data?.active_version === 'none' && (
        <div className="flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          No SHA-256 verified model bundle is currently active. Running in <span className="font-mono">signal_only</span> fallback mode.
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
        <div>
          <div className="text-xs text-slate-400">Active Model Version</div>
          <div className="mt-1 font-mono text-lg font-bold text-cyan-300">
            {data?.active_version ?? 'none'}
          </div>
          <div className="mt-0.5 font-mono text-[11px] text-slate-500">
            Previous: {data?.previous_version ?? 'none'}
          </div>
        </div>
        {isAdmin && data?.previous_version && (
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleRollback()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-400/40 bg-indigo-500/15 px-4 py-2 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25 disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Rollback to {data.previous_version}
          </button>
        )}
      </div>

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

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {(data?.models ?? []).map((m) => {
          const active = Boolean(m.is_active)
          return (
            <div
              key={m.version}
              className={`rounded-2xl border p-5 transition ${
                active
                  ? 'border-cyan-400/60 bg-cyan-500/8'
                  : 'border-[#1E2E47] bg-[#111C2E]'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="truncate font-mono text-sm font-bold text-slate-100">
                    {m.version}
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-400">
                    Algorithm: <span className="text-indigo-300">{m.model_name}</span> · Sources: {m.source_types_json}
                  </div>
                </div>
                {active && (
                  <span className="inline-flex shrink-0 items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                    <CheckCircle2 className="h-3 w-3" /> Active
                  </span>
                )}
              </div>

              <div className="mt-3 flex items-center gap-1.5 font-mono text-[10px] text-slate-500">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                SHA-256: {m.manifest_sha256.slice(0, 24)}...
              </div>

              {isAdmin && !active && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleSwitch(m.version)}
                  className="mt-4 w-full rounded-xl border border-cyan-400/40 bg-cyan-500/15 px-3 py-2 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
                >
                  Verify SHA-256 &amp; Activate
                </button>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
