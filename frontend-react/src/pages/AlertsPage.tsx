import { useCallback, useEffect, useState } from 'react'
import { Check, Loader2, RefreshCw } from 'lucide-react'
import { useAuth } from '../context/AuthContext'
import { api } from '../lib/api'
import { ReviewStatusBadge, RuleBadge, SourceBadge } from '../components/Badges'
import type { AlertRecord, AlertsResponse } from '../types/api'

export function AlertsPage() {
  const { token, user } = useAuth()
  const canReview = user?.role === 'admin' || user?.role === 'reviewer'

  const [data, setData] = useState<AlertsResponse | null>(null)
  const [filter, setFilter] = useState<string>('all')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [notesMap, setNotesMap] = useState<Record<string, string>>({})
  const [statusMap, setStatusMap] = useState<Record<string, AlertRecord['review_status']>>({})

  const load = useCallback(async () => {
    if (!token) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.alerts(token)
      setData(res)
      const sm: Record<string, AlertRecord['review_status']> = {}
      res.alerts.forEach((a) => {
        sm[a.alert_id] = a.review_status
      })
      setStatusMap(sm)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load alerts.')
    } finally {
      setLoading(false)
    }
  }, [token])

  useEffect(() => {
    void load()
  }, [load])

  const handleAck = async (alertId: string) => {
    if (!token) return
    await api.acknowledgeAlert(token, alertId)
    await load()
  }

  const handleReview = async (alertId: string) => {
    if (!token) return
    const next = statusMap[alertId] ?? 'not_reviewed'
    await api.reviewAlert(token, alertId, next, notesMap[alertId])
    await load()
  }

  const alerts = (data?.alerts ?? []).filter((a) => {
    if (filter === 'all') return true
    if (filter === 'unreviewed') return a.review_status === 'not_reviewed'
    if (filter === 'real') return !a.is_replay && a.source_type === 'REAL'
    if (filter === 'replay') return Boolean(a.is_replay) || a.source_type !== 'REAL'
    return true
  })

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {data && <RuleBadge rule={data.stage1_rule} />}
          {['all', 'unreviewed', 'real', 'replay'].map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setFilter(f)}
              className={`rounded-full border px-3 py-1 text-xs font-medium capitalize transition ${
                filter === f
                  ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                  : 'border-[#1E2E47] bg-[#111C2E] text-slate-400 hover:text-slate-200'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => void load()}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#1E2E47] bg-[#111C2E] px-3 py-1.5 text-xs text-slate-300 hover:border-cyan-400/40"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {data && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-[#1E2E47] bg-[#111C2E] p-3.5">
            <span className="text-[11px] text-slate-400">Total Alerts</span>
            <div className="mt-1 font-mono text-xl font-bold text-slate-50">{data.stats.total_alerts}</div>
          </div>
          <div className="rounded-xl border border-[#1E2E47] bg-[#111C2E] p-3.5">
            <span className="text-[11px] text-slate-400">REAL Alerts</span>
            <div className="mt-1 font-mono text-xl font-bold text-emerald-300">{data.stats.real_alerts}</div>
          </div>
          <div className="rounded-xl border border-[#1E2E47] bg-[#111C2E] p-3.5">
            <span className="text-[11px] text-slate-400">Replay Alerts</span>
            <div className="mt-1 font-mono text-xl font-bold text-cyan-300">{data.stats.replay_alerts}</div>
          </div>
          <div className="rounded-xl border border-[#1E2E47] bg-[#111C2E] p-3.5">
            <span className="text-[11px] text-slate-400">REAL False Alarms</span>
            <div className="mt-1 font-mono text-xl font-bold text-amber-300">{data.stats.real_false_alarms}</div>
          </div>
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-red-500/35 bg-red-500/10 p-4 text-xs text-red-200">{error}</div>
      )}

      {loading && !data ? (
        <div className="flex h-40 items-center justify-center gap-2 text-sm text-slate-400">
          <Loader2 className="h-4 w-4 animate-spin text-cyan-400" /> Loading alerts...
        </div>
      ) : alerts.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-[#1E2E47] bg-[#111C2E] p-8 text-center text-sm text-slate-400">
          No alerts match this filter.
        </div>
      ) : (
        <div className="space-y-3">
          {alerts.map((al) => (
            <div key={al.alert_id} className="rounded-2xl border border-[#1E2E47] bg-[#111C2E] p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <SourceBadge sourceType={al.source_type} isReplay={al.is_replay} />
                  <ReviewStatusBadge status={al.review_status} />
                  <span className="font-mono text-[11px] text-slate-400">{al.alert_id}</span>
                </div>
                <span className="font-mono text-[11px] text-slate-400">{al.created_at_utc}</span>
              </div>

              <h3 className="mt-2.5 text-sm font-semibold text-red-200">{al.alert_text}</h3>
              <p className="mt-1 font-mono text-[11px] text-slate-400">
                Model: {al.model_version} · Rule: {al.stage1_rule} · Confidence: {al.confidence_score} ({al.confidence_category}) · Quality: {al.signal_quality} · External: {al.external_notification_status}
              </p>

              {canReview ? (
                <div className="mt-4 flex flex-wrap items-center gap-2.5 border-t border-[#1E2E47] pt-3.5">
                  {!al.acknowledged ? (
                    <button
                      type="button"
                      onClick={() => void handleAck(al.alert_id)}
                      className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25"
                    >
                      <Check className="h-3.5 w-3.5" /> Acknowledge
                    </button>
                  ) : (
                    <span className="font-mono text-[11px] text-emerald-400">
                      Ack by {al.acknowledged_by ?? 'operator'}
                    </span>
                  )}
                  <select
                    value={statusMap[al.alert_id] ?? al.review_status}
                    onChange={(e) =>
                      setStatusMap((prev) => ({
                        ...prev,
                        [al.alert_id]: e.target.value as AlertRecord['review_status'],
                      }))
                    }
                    className="rounded-lg border border-[#1E2E47] bg-[#0B1424] px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    <option value="not_reviewed">not_reviewed</option>
                    <option value="confirmed">confirmed</option>
                    <option value="false_alarm">false_alarm</option>
                    <option value="uncertain">uncertain</option>
                  </select>
                  <input
                    type="text"
                    placeholder="Review notes"
                    value={notesMap[al.alert_id] ?? ''}
                    onChange={(e) => setNotesMap((prev) => ({ ...prev, [al.alert_id]: e.target.value }))}
                    className="min-w-[180px] flex-1 rounded-lg border border-[#1E2E47] bg-[#0B1424] px-3 py-1.5 text-xs text-slate-200"
                  />
                  <button
                    type="button"
                    onClick={() => void handleReview(al.alert_id)}
                    className="rounded-lg bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
                  >
                    Save Review
                  </button>
                </div>
              ) : (
                <p className="mt-3 text-[11px] text-slate-500">
                  Viewer role is read-only; review actions require reviewer or admin permissions.
                </p>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
